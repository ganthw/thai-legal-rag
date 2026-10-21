"""
Minimal local dev server for the CBR-Chatbot webui.

- Serves the static frontend (index.html).
- Proxies a couple of small JSON endpoints to a local Ollama instance so the
  browser never has to talk to Ollama directly (sidesteps CORS entirely,
  since everything is same-origin through this server).
- /api/generate_naive wires up "Naive RAG": plain dense search over
  rag_pipeline's chunk index (bge-m3-nitibench, chunking module only), reusing
  the retriever + prompts already built in the sibling rag_pipeline/ project
  instead of re-implementing retrieval from scratch.
- /api/generate_advanced wires up "Advanced RAG"
  (chunking + hybrid sparse/dense fusion + cross-encoder reranking, top_k=10),
  reusing rag_pipeline's pipeline.retrieve() so the retrieval logic is identical
  to what was already evaluated there.
- /api/generate_modular wires up "Modular RAG": LLM query *decomposition*
  (not rag_pipeline's query_rewrite paraphrasing module) -- splits the question into
  sub-issues, runs hybrid+rerank independently per sub-issue, then keeps
  only the global top-3 highest-reranked passages across all sub-issues for
  generation. Shares its chunk/sparse/reranker models with Advanced RAG via
  RetrievalModels so they only load once.
- The three RAG endpoints accept optional `filters` in the POST body:
  {"top_k": 1-10, "year_from": int, "year_to": int} -- how many cases go to
  the LLM (default: each card's own) and a Buddhist-era range of decision
  years, applied inside retrieval (see rag_pipeline/src/retrieval/year_filter.py).
- GET /api/health (public) reports db / index / llm status: 200 when all
  three are fine, else 503. It never loads the retrieval models itself.
- GET /api/case/<docid> returns one judgment's full record (headnote, law,
  long_text) from judgments_json/ for the case viewer behind the sources list.
- Accounts (db.py, SQLite at data/app.db): /api/auth/{register,login,logout,me}
  with an HttpOnly session cookie. Every other /api/* route except
  /api/models and /api/health needs a login. Each account has its own comparison history
  (/api/history) and chats (/api/chats).
- The chat page (chat.py): POST /api/chats/<id>/messages streams NDJSON
  events user_message -> route -> retrieval? -> token... -> done, where an
  LLM router first decides whether the message needs a case search at all.

Run with:

    python server.py

Then open http://127.0.0.1:8000/ in a browser. Requires `ollama serve`
to be running (or the Ollama desktop app) on the default port 11434.

Environment variables (all optional; also read from a .env file at the repo
root -- see .env.example -- with real environment variables taking precedence):
    RAG_HOST       bind address            (default 127.0.0.1)
    RAG_PORT        port                    (default 8000)
    OLLAMA_HOST     Ollama server           (default http://127.0.0.1:11434)
    OLLAMA_NUM_CTX  context window, tokens  (default 16384)
    RAG_DB_PATH     SQLite file             (default data/app.db)
    RAG_RETRIEVAL_DEVICE  cpu | cuda        (default cpu; read by rag_pipeline/config.py)
    RAG_MODEL_ENDPOINT, RUNPOD_API_KEY      query encoder + reranker on a RunPod
                    Serverless endpoint (rag_pipeline/worker/) instead of in-process;
                    it's woken up in the background on login / page load / POST /api/warmup
    RAG_LLM_BACKEND ollama | runpod         (default ollama; runpod = generate on that same
                    worker's vLLM, which needs LLM_MODEL set on the endpoint)
    RAG_LLM_MODEL   model name shown in the UI for the runpod backend
                    (default typhoon-ai/typhoon2.5-qwen3-4b; the worker decides the real one)
    RAG_REGISTRATION_CLOSED  1 = no sign-up on the page (greyed out); create accounts with manage_users.py
    RAG_SECURE_COOKIE  1 = session cookie gets Secure (serve over HTTPS)
    RAG_TRUST_PROXY    1 = client IP from X-Forwarded-For (only behind a reverse proxy)
    RAG_AUTH_RATE_LIMIT  login/register attempts per IP per window   (default 0 = off)
    RAG_LLM_RATE_LIMIT   LLM requests per user per window            (default 0 = off)
    RAG_RATE_WINDOW      rate-limit window, seconds                  (default 600)

Every LLM call is logged to the llm_usage table (user, feature, tokens).
"""

import json
import os
import re
import sqlite3
import sys
import threading
import time
import traceback
import urllib.request
import urllib.error
from http.cookies import SimpleCookie
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def load_env_file(path, environ=os.environ):
    """KEY=value lines from `path` into `environ`; variables already set in the
    real environment win. Blank lines and # comments are skipped, and values
    may be wrapped in quotes. A missing file is fine (all settings optional)."""
    try:
        lines = Path(path).read_text(encoding="utf-8").splitlines()
    except FileNotFoundError:
        return
    for line in lines:
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = (part.strip() for part in line.split("=", 1))
        if len(value) >= 2 and value[0] == value[-1] and value[0] in "\"'":
            value = value[1:-1]
        environ.setdefault(key, value)


# Before any import below reads os.environ (rag_pipeline/config.py does).
# RAG_ENV_FILE points elsewhere (the tests use os.devnull so a developer's .env never leaks in).
load_env_file(os.environ.get("RAG_ENV_FILE") or ROOT.parent / ".env")

# Reuse rag_pipeline's retrieval + prompt code (sibling project) instead of
# duplicating the naive-RAG dense retriever here. config.py lives at the
# rag_pipeline root; retrieval/ and generation/ packages live under src/.
RAG_PIPELINE_ROOT = ROOT.parent / "rag_pipeline"
sys.path.insert(0, str(RAG_PIPELINE_ROOT))
sys.path.insert(0, str(RAG_PIPELINE_ROOT / "src"))

from config import ollama_base_url  # noqa: E402  (rag_pipeline/config.py)

# Deployment settings come from the environment (defaults = local dev).
HOST = os.environ.get("RAG_HOST", "127.0.0.1")
PORT = int(os.environ.get("RAG_PORT", "8000"))
OLLAMA_HOST = ollama_base_url(os.environ.get("OLLAMA_HOST"))
# Ollama's own default context is 4K on GPUs under 24GB and it silently drops
# the start of longer prompts; 10 chunks + chat history run ~9K tokens.
NUM_CTX = int(os.environ.get("OLLAMA_NUM_CTX", "16384"))
LLM_BACKEND = os.environ.get("RAG_LLM_BACKEND", "ollama").strip().lower()
REMOTE_LLM_MODEL = os.environ.get("RAG_LLM_MODEL", "typhoon-ai/typhoon2.5-qwen3-4b").strip()
if LLM_BACKEND not in ("ollama", "runpod"):
    raise SystemExit(f"RAG_LLM_BACKEND must be ollama or runpod, not {LLM_BACKEND!r}")


def env_flag(name):
    return os.environ.get(name, "").strip().lower() in ("1", "true", "yes", "on")


# Public deploy behind an HTTPS reverse proxy (Caddy). All off by default, so
# local dev over plain http://127.0.0.1 works unchanged.
REGISTRATION_CLOSED = env_flag("RAG_REGISTRATION_CLOSED")  # accounts only via manage_users.py
SECURE_COOKIE = env_flag("RAG_SECURE_COOKIE")    # session cookie only sent over HTTPS
TRUST_PROXY = env_flag("RAG_TRUST_PROXY")        # client IP from X-Forwarded-For (set by the proxy)
RATE_WINDOW_SEC = int(os.environ.get("RAG_RATE_WINDOW", "600"))
AUTH_RATE_LIMIT = int(os.environ.get("RAG_AUTH_RATE_LIMIT", "0"))  # login/register tries per IP per window
LLM_RATE_LIMIT = int(os.environ.get("RAG_LLM_RATE_LIMIT", "0"))    # LLM requests per user per window

import chat as chat_mod  # noqa: E402  (needs rag_pipeline/src on sys.path)
import db  # noqa: E402
from retrieval.remote_models import RemoteModelError  # noqa: E402

SESSION_COOKIE = "rag_session"
MAX_BODY_BYTES = 20 * 1024 * 1024  # a History import carries whole past runs
# Served next to index.html (path -> (file, content type)); nothing else on disk is reachable.
STATIC_FILES = {
    "/chat.js": ("chat.js", "text/javascript; charset=utf-8"),
    "/i18n.js": ("i18n.js", "text/javascript; charset=utf-8"),
}
HISTORY_ITEM_RE = re.compile(r"/api/history/(\d+)")
CHAT_RE = re.compile(r"/api/chats/(\d+)")
CHAT_MESSAGES_RE = re.compile(r"/api/chats/(\d+)/messages")

_store = None
_store_lock = threading.Lock()


def get_store():
    """The account/history/chat database, opened on first use (tests swap in their own)."""
    global _store
    if _store is None:
        with _store_lock:
            if _store is None:
                _store = db.Store()
    return _store

# think=False + a num_predict cap mirrors rag_pipeline's ollama_client.generate()
# defaults -- without them typhoon (a Qwen3-based thinking model) sometimes
# burns a long time on hidden reasoning or, rarely, runs away repeating
# itself until it exhausts the context window.
# Every call uses the same num_ctx: Ollama reloads the model when it changes.
GEN_OPTIONS = {"temperature": 0.2, "num_predict": 768, "num_ctx": NUM_CTX}
JSON_OPTIONS = {"temperature": 0.2, "num_predict": 300, "num_ctx": NUM_CTX}
GEN_EXTRA = {"think": False, "keep_alive": "30m"}


def ollama_request(path, payload=None, timeout=120):
    """Call the local Ollama API and return the parsed JSON body."""
    url = OLLAMA_HOST + path
    data = json.dumps(payload).encode("utf-8") if payload is not None else None
    req = urllib.request.Request(
        url, data=data, headers={"Content-Type": "application/json"},
        method="POST" if payload is not None else "GET",
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def parse_json_reply(text):
    """The model's reply as JSON, also when it wrapped it in ```json fences
    (models do that fairly often despite the format constraint). Raises
    json.JSONDecodeError when it isn't JSON either way."""
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        stripped = text.strip()
        for fence in ("```json", "```"):
            if stripped.startswith(fence):
                stripped = stripped[len(fence):]
        return json.loads(stripped.strip().rstrip("`").strip())


def generate_json_with_retries(call, model, retries):
    """call() -> reply text; retry until the reply parses as JSON."""
    last_err = None
    for _ in range(retries + 1):
        try:
            return parse_json_reply(call())
        except json.JSONDecodeError as e:
            last_err = e
    raise RuntimeError(f"Failed to get valid JSON from {model} after {retries + 1} attempts: {last_err}")


def _add_usage(usage, prompt_tokens, completion_tokens):
    if usage is not None:
        usage["prompt_tokens"] = usage.get("prompt_tokens", 0) + (prompt_tokens or 0)
        usage["completion_tokens"] = usage.get("completion_tokens", 0) + (completion_tokens or 0)


def ollama_generate_json(model, prompt, retries=2, timeout=120, usage=None):
    """Like rag_pipeline's ollama_client.generate_json: ask for format=json,
    retry + strip stray code fences on malformed output. `usage` (a dict),
    if given, collects the token counts of every attempt."""
    def call():
        result = ollama_request(
            "/api/generate",
            {"model": model, "prompt": prompt, "stream": False, "format": "json",
             "options": JSON_OPTIONS, **GEN_EXTRA},
            timeout=timeout,
        )
        _add_usage(usage, result.get("prompt_eval_count", 0), result.get("eval_count", 0))
        return result.get("response", "")
    return generate_json_with_retries(call, model, retries)


def _gen_stats(result, model, response, elapsed):
    """Shape of a finished generation, shared by the one-shot and streaming paths."""
    eval_count = result.get("eval_count", 0)
    eval_duration_ns = result.get("eval_duration", 0)
    tokens_per_sec = eval_count / (eval_duration_ns / 1e9) if eval_duration_ns else None
    return {
        "response": response,
        "model": model,
        "elapsed_sec": round(elapsed, 2),
        "tokens_per_sec": round(tokens_per_sec, 1) if tokens_per_sec else None,
        "eval_count": eval_count,
        "prompt_eval_count": result.get("prompt_eval_count", 0),
    }


def ollama_generate(model, prompt, timeout=300):
    t0 = time.time()
    result = ollama_request(
        "/api/generate",
        {"model": model, "prompt": prompt, "stream": False, "options": GEN_OPTIONS, **GEN_EXTRA},
        timeout=timeout,
    )
    return _gen_stats(result, model, result.get("response", ""), time.time() - t0)


def ollama_open_stream(model, prompt, timeout=300):
    """Start a streaming generation. Connecting happens here (not lazily in
    iter_ollama_stream) so a down Ollama still surfaces as URLError/HTTPError
    before the handler has committed to a 200 streaming response."""
    req = urllib.request.Request(
        OLLAMA_HOST + "/api/generate",
        data=json.dumps({"model": model, "prompt": prompt, "stream": True,
                         "options": GEN_OPTIONS, **GEN_EXTRA}).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    return urllib.request.urlopen(req, timeout=timeout), time.time()


def iter_ollama_stream(resp, model, t0):
    """Ollama's NDJSON stream -> ("token", text) ... then ("done", stats).
    Closing `resp` early (client went away) makes Ollama stop generating."""
    parts = []
    for line in resp:
        line = line.strip()
        if not line:
            continue
        obj = json.loads(line.decode("utf-8"))
        if obj.get("error"):
            raise RuntimeError(f"Ollama error: {obj['error']}")
        piece = obj.get("response", "")
        if piece:
            parts.append(piece)
            yield "token", piece
        if obj.get("done"):
            yield "done", _gen_stats(obj, model, "".join(parts), time.time() - t0)
            return
    raise RuntimeError("Ollama stream ended before generation finished")


# ---- LLM backend: local Ollama, or the vLLM on the RunPod worker ----
# Both give the same result shapes (_gen_stats keys, ("token", text) ...
# ("done", stats) streams), so the handlers don't care which one runs.

_remote_llm = None
_remote_llm_lock = threading.Lock()


def get_remote_llm():
    global _remote_llm
    if _remote_llm is None:
        with _remote_llm_lock:
            if _remote_llm is None:
                import config as cfg  # rag_pipeline/config.py
                from retrieval.remote_models import RemoteLLM, RunPodClient
                if not cfg.MODEL_ENDPOINT:
                    raise RemoteModelError("RAG_LLM_BACKEND=runpod needs RAG_MODEL_ENDPOINT + RUNPOD_API_KEY")
                _remote_llm = RemoteLLM(RunPodClient(cfg.MODEL_ENDPOINT, cfg.RUNPOD_API_KEY,
                                                     timeout=cfg.MODEL_ENDPOINT_TIMEOUT))
    return _remote_llm


# Who the current request is for (ThreadingHTTPServer: one thread per
# request), so usage rows get a user without threading it through every call.
_request_ctx = threading.local()


def record_usage(source, model, prompt_tokens, completion_tokens, elapsed_sec=None):
    user_id = getattr(_request_ctx, "user_id", None)
    try:
        try:
            get_store().record_llm_usage(user_id, source, model, prompt_tokens, completion_tokens, elapsed_sec)
        except sqlite3.IntegrityError:  # the account was deleted meanwhile: keep the tokens, not the user
            get_store().record_llm_usage(None, source, model, prompt_tokens, completion_tokens, elapsed_sec)
    except Exception as e:  # noqa: BLE001 -- stats must never break a reply
        print(f"[server] could not record usage: {e}")


def llm_generate_json(model, prompt, source):
    usage = {}
    t0 = time.time()
    if LLM_BACKEND == "runpod":
        model = REMOTE_LLM_MODEL
        llm = get_remote_llm()

        def call():
            gen = llm.generate(prompt, max_tokens=JSON_OPTIONS["num_predict"],
                               temperature=JSON_OPTIONS["temperature"], json_mode=True)
            _add_usage(usage, gen["prompt_eval_count"], gen["eval_count"])
            return gen["response"]
    try:
        if LLM_BACKEND == "runpod":
            return generate_json_with_retries(call, model, retries=2)
        return ollama_generate_json(model, prompt, usage=usage)
    finally:
        record_usage(source, model, usage.get("prompt_tokens", 0), usage.get("completion_tokens", 0),
                     round(time.time() - t0, 2))


def llm_generate(model, prompt, source):
    if LLM_BACKEND == "runpod":
        gen = get_remote_llm().generate(prompt, max_tokens=GEN_OPTIONS["num_predict"],
                                        temperature=GEN_OPTIONS["temperature"])
    else:
        gen = ollama_generate(model, prompt)
    record_usage(source, gen.get("model") or model, gen.get("prompt_eval_count", 0), gen.get("eval_count", 0),
                 gen.get("elapsed_sec"))
    return gen


def llm_open_stream(model, prompt):
    """(stream, t0). A down backend raises here, before any response is sent."""
    if LLM_BACKEND == "runpod":
        stream = get_remote_llm().open_stream(prompt, max_tokens=GEN_OPTIONS["num_predict"],
                                              temperature=GEN_OPTIONS["temperature"])
        return stream, stream.t0
    return ollama_open_stream(model, prompt)


def iter_llm_stream(stream, model, t0, source):
    """("token", text) ... ("done", stats); the done stats are logged as usage."""
    items = stream if LLM_BACKEND == "runpod" else iter_ollama_stream(stream, model, t0)
    for kind, payload in items:
        if kind == "done":
            record_usage(source, payload.get("model") or model, payload.get("prompt_eval_count", 0),
                         payload.get("eval_count", 0), payload.get("elapsed_sec"))
        yield kind, payload


def llm_models():
    """[{"name", "size"}] of the chat models the UI can pick from."""
    if LLM_BACKEND == "runpod":
        return [{"name": REMOTE_LLM_MODEL, "size": 0}]  # one model; never wakes the GPU to say so
    return [{"name": m["name"], "size": m.get("size", 0)}
            for m in ollama_request("/api/tags").get("models", []) if "embed" not in m["name"].lower()]


def llm_unreachable_message(e):
    if LLM_BACKEND == "runpod":
        return f"Cannot reach the LLM endpoint -- {e}"
    return f"Cannot reach Ollama at {OLLAMA_HOST} -- is `ollama serve` running? ({e})"


# Filters from the webui (POST body `filters`). top_k is capped at Advanced
# RAG's own 10: chunks average ~800 Thai chars, so many more would crowd the
# small generation models' context window.
MAX_FILTER_TOP_K = 10
FILTER_YEAR_MIN, FILTER_YEAR_MAX = 2400, 2700  # sanity bounds, B.E.; the corpus spans 2463-2569


def parse_filters(raw):
    """Validated {"top_k", "year_from", "year_to"} (each int or None), or
    raise ValueError with a message for the 400 response."""
    if raw is None:
        raw = {}
    if not isinstance(raw, dict):
        raise ValueError("filters must be an object")

    def as_int(key, lo, hi):
        v = raw.get(key)
        if v is None or v == "":
            return None
        if isinstance(v, bool) or not isinstance(v, (int, str)):
            raise ValueError(f"filters.{key} must be an integer")
        try:
            v = int(v)
        except ValueError:
            raise ValueError(f"filters.{key} must be an integer") from None
        if not lo <= v <= hi:
            raise ValueError(f"filters.{key} must be between {lo} and {hi}")
        return v

    f = {"top_k": as_int("top_k", 1, MAX_FILTER_TOP_K),
         "year_from": as_int("year_from", FILTER_YEAR_MIN, FILTER_YEAR_MAX),
         "year_to": as_int("year_to", FILTER_YEAR_MIN, FILTER_YEAR_MAX)}
    if f["year_from"] is not None and f["year_to"] is not None and f["year_from"] > f["year_to"]:
        raise ValueError("filters.year_from must not be after filters.year_to")
    return f


def year_range_of(filters):
    """(from, to) for rag_pipeline's year_range, or None when no year filter is set."""
    if filters["year_from"] is None and filters["year_to"] is None:
        return None
    return (filters["year_from"], filters["year_to"])


NO_FILTERS = {"top_k": None, "year_from": None, "year_to": None}


def display_sources(passages):
    """The sources list shown to the user. Deduped by case_number for display
    only -- the corpus has some duplicate-content docs under distinct docids,
    which otherwise shows the same case_number more than once. Generation
    still sees the full, undeduped ranked list, matching rag_pipeline's own
    methodology. docid opens the case viewer (/api/case/<docid>); text is the
    chunk that matched, shown there as "why this case was retrieved"."""
    seen = set()
    out = []
    for p in passages:
        if p["case_number"] in seen:
            continue
        seen.add(p["case_number"])
        out.append({"case_number": p["case_number"], "year": p["year"], "score": round(p["score"], 4),
                    "docid": p.get("docid"), "text": p.get("text", "")})
    return out


class RetrievalModels:
    """Shared, lazily-loaded chunk-dense + sparse + reranker models. Naive,
    Advanced and Modular RAG all search the same chunk index, and the latter
    two also need the sparse lexical index + the cross-encoder reranker -- loading them once
    here instead of once per class saves ~1GB+ of duplicate memory and a
    second ~45-60s load. The chunk index loads on its own first, so the
    Naive card doesn't wait on sparse/reranker it never uses."""

    def __init__(self):
        self._lock = threading.Lock()
        self.chunk_dense = None
        self.sparse = None
        self.reranker = None
        self.winner = None
        self._load_error = None
        self.remote_encoder = None
        self._last_warmup = 0.0
        self._remote_client = self._make_remote_client()

    @staticmethod
    def _make_remote_client():
        """RunPodClient when RAG_MODEL_ENDPOINT is set: the query encoder and the
        reranker then run on that GPU endpoint and only the index loads here."""
        import config as rag_pipeline_config  # rag_pipeline/config.py
        if not rag_pipeline_config.MODEL_ENDPOINT:
            return None
        from retrieval.remote_models import RunPodClient
        return RunPodClient(rag_pipeline_config.MODEL_ENDPOINT, rag_pipeline_config.RUNPOD_API_KEY,
                            timeout=rag_pipeline_config.MODEL_ENDPOINT_TIMEOUT)

    @property
    def remote(self):
        return self._remote_client is not None

    def warmup_async(self, min_interval=60):
        """Wake the GPU endpoint in the background (a cold start takes a while),
        so it's ready by the time the user has typed a question. No-op for local
        models; at most one ping per min_interval seconds."""
        if not self.remote or time.time() - self._last_warmup < min_interval:
            return
        self._last_warmup = time.time()

        def ping():
            try:
                self._remote_client.run({"op": "warmup"})
            except Exception as e:  # noqa: BLE001 -- best effort; the real request reports errors
                print(f"[retrieval-models] warmup failed: {e}")

        threading.Thread(target=ping, daemon=True).start()

    def ensure_chunk_dense(self):
        if self.chunk_dense is not None or self._load_error is not None:
            return
        with self._lock:
            if self.chunk_dense is not None or self._load_error is not None:
                return
            try:
                import config as rag_pipeline_config  # rag_pipeline/config.py
                from retrieval.chunk_dense import ChunkDenseRetriever

                model_key = rag_pipeline_config.DENSE_MODEL_KEY
                print(f"[retrieval-models] loading chunk dense retriever '{model_key}'...")
                t0 = time.time()
                # embeddings are needed by hybrid fusion's per-doc lookup (Advanced/Modular)
                if self.remote:
                    from retrieval.remote_models import RemoteEncoder
                    self.remote_encoder = RemoteEncoder(self._remote_client)
                    print(f"[retrieval-models] query encoder + reranker: {rag_pipeline_config.MODEL_ENDPOINT}")
                self.chunk_dense = ChunkDenseRetriever(model_key, device=rag_pipeline_config.RETRIEVAL_DEVICE,
                                                       load_embeddings=True, remote_encoder=self.remote_encoder)
                self.winner = model_key
                print(f"[retrieval-models] chunk index ready in {time.time() - t0:.1f}s")
            except Exception as e:  # noqa: BLE001 -- surfaced to callers, not swallowed
                traceback.print_exc()
                self._load_error = str(e)

    def ensure_loaded(self):
        self.ensure_chunk_dense()
        if self.sparse is not None or self._load_error is not None:
            return
        with self._lock:
            if self.sparse is not None or self._load_error is not None:
                return
            try:
                import config as rag_pipeline_config  # rag_pipeline/config.py
                from retrieval.sparse import SparseRetriever

                t0 = time.time()
                # bge-m3-nitibench's sparse head replaced BM25 (2026-10-08): it reuses
                # the chunk encoder's backbone, so only the doc matrix is new to load.
                print("[retrieval-models] loading sparse lexical index...")
                sparse = SparseRetriever(rag_pipeline_config.DENSE_MODEL_KEY, chunk_dense=self.chunk_dense,
                                         remote_encoder=self.remote_encoder)
                if self.remote:
                    from retrieval.remote_models import RemoteReranker
                    self.reranker = RemoteReranker(self._remote_client)
                else:
                    from retrieval.rerank import Reranker
                    print(f"[retrieval-models] loading reranker ({rag_pipeline_config.RERANKER_MODEL})...")
                    self.reranker = Reranker(device=rag_pipeline_config.RETRIEVAL_DEVICE)
                self.sparse = sparse
                print(f"[retrieval-models] sparse + reranker ready in {time.time() - t0:.1f}s")
            except Exception as e:  # noqa: BLE001 -- surfaced to callers, not swallowed
                traceback.print_exc()
                self._load_error = str(e)

    def raise_if_failed(self):
        if self._load_error:
            raise RuntimeError(f"Retrieval models failed to load: {self._load_error}")


retrieval_models = RetrievalModels()


class NaiveRag:
    """Naive RAG: plain dense search over the chunk index (headnote + body
    chunks), one best chunk per case, no sparse/rerank/rewrite -- the
    chunking-only path of pipeline.retrieve(). Shares its chunk index with
    Advanced/Modular RAG via RetrievalModels."""

    def __init__(self):
        self._format_context_block = None
        self._prompt_template = None

    DEFAULT_TOP_K = 5

    def retrieve_and_build_prompt(self, question, gen_model, filters=NO_FILTERS):
        retrieval_models.ensure_chunk_dense()
        if retrieval_models._load_error:
            raise RuntimeError(f"Naive RAG retriever failed to load: {retrieval_models._load_error}")
        from retrieval.chunk_dense import chunk_search_doc_level
        from generation.prompts import GENERATION_SYSTEM_PROMPT, format_context_block

        passages = chunk_search_doc_level(retrieval_models.chunk_dense, question,
                                          k=filters["top_k"] or self.DEFAULT_TOP_K, year_range=year_range_of(filters))
        context_block = format_context_block(passages)
        prompt = GENERATION_SYSTEM_PROMPT.format(context_block=context_block, question=question)
        return prompt, passages, {}


naive_rag = NaiveRag()


class AdvancedRag:
    """Advanced RAG modules: chunking + hybrid (sparse + dense chunk
    fusion via RRF) + cross-encoder reranking through pipeline.retrieve(),
    with top_k=10 instead of the default 5. A rerank pass itself runs ~30-50s on CPU since
    bge-reranker-v2-m3 scores every pooled candidate per query."""

    def __init__(self):
        self._cfg = None
        self._ctx = None
        self._format_context_block = None
        self._prompt_template = None

    def _ensure_pipeline(self):
        retrieval_models.ensure_loaded()
        retrieval_models.raise_if_failed()
        if self._cfg is not None:
            return
        from rag_modules import ModuleConfig
        from pipeline import RetrievalContext
        from generation.prompts import GENERATION_SYSTEM_PROMPT, format_context_block
        self._cfg = ModuleConfig(name="advanced_rag", chunking=True, hybrid=True, lexical="sparse",
                                  rerank=True, top_k=10)
        self._ctx = RetrievalContext(sparse=retrieval_models.sparse, chunk_dense=retrieval_models.chunk_dense,
                                      reranker=retrieval_models.reranker)
        self._format_context_block = format_context_block
        self._prompt_template = GENERATION_SYSTEM_PROMPT

    def retrieve_and_build_prompt(self, question, gen_model, filters=NO_FILTERS):
        self._ensure_pipeline()
        from dataclasses import replace
        from pipeline import retrieve, generate_passages
        cfg = replace(self._cfg, top_k=filters["top_k"]) if filters["top_k"] else self._cfg
        candidates = retrieve(question, cfg, self._ctx, year_range=year_range_of(filters))
        passages = generate_passages(candidates, cfg)
        context_block = self._format_context_block(passages)
        prompt = self._prompt_template.format(context_block=context_block, question=question)
        return prompt, passages, {}


advanced_rag = AdvancedRag()


DECOMPOSE_PROMPT = """คุณเป็นผู้เชี่ยวชาญด้านการค้นคว้าคำพิพากษาศาลฎีกาไทย
อ่านคำถามนี้แล้วแยกออกเป็นประเด็นย่อยที่ต้องค้นหาทีละประเด็น (อย่างน้อย 1 ไม่เกิน 4 ประเด็น)
เพื่อให้แต่ละประเด็นค้นคืนเอกสารได้ตรงประเด็นมากกว่าการค้นด้วยคำถามเดิมทั้งก้อนเดียว
ห้ามเติมข้อเท็จจริงใหม่ที่ไม่มีในคำถามเดิม ถ้าคำถามมีประเด็นเดียวอยู่แล้วให้ตอบประเด็นเดียวพอ

คำถามเดิม: {question}

ตอบเป็น JSON เท่านั้นในรูปแบบ:
{{"sub_queries": ["...", "...", ...]}}"""

MAX_SUB_QUERIES = 4
# Half of Advanced RAG's pool (40) -- a rerank pass runs once per sub-query
# here (up to MAX_SUB_QUERIES times), so a lighter pool per sub-query keeps
# total worst-case latency from multiplying too far past Advanced RAG's own.
MODULAR_RERANK_POOL = 20
MODULAR_FINAL_K = 3  # "รวมกันเฉพาะอันที่ได้คะแนนสูงๆ 3 อันดับแรก" -- global top-3 across all sub-issues


class ModularRag:
    """'Modular RAG' card: LLM *decomposes* the question into sub-issues
    (distinct facets to search for, not the query_rewrite paraphrasing module),
    each sub-issue runs through the same hybrid+rerank retrieval as
    AdvancedRag independently, then only the global top-3 highest-reranked
    passages across every sub-issue are kept for generation -- per spec."""

    def __init__(self):
        self._cfg = None
        self._ctx = None
        self._format_context_block = None
        self._prompt_template = None

    def _ensure_pipeline(self):
        retrieval_models.ensure_loaded()
        retrieval_models.raise_if_failed()
        if self._cfg is not None:
            return
        from rag_modules import ModuleConfig
        from pipeline import RetrievalContext
        from generation.prompts import GENERATION_SYSTEM_PROMPT, format_context_block
        self._cfg = ModuleConfig(name="modular_rag", chunking=True, hybrid=True, lexical="sparse", rerank=True,
                                  rerank_pool_size=MODULAR_RERANK_POOL, top_k=MODULAR_FINAL_K)
        self._ctx = RetrievalContext(sparse=retrieval_models.sparse, chunk_dense=retrieval_models.chunk_dense,
                                      reranker=retrieval_models.reranker)
        self._format_context_block = format_context_block
        self._prompt_template = GENERATION_SYSTEM_PROMPT

    def _decompose(self, question, gen_model):
        try:
            result = llm_generate_json(gen_model, DECOMPOSE_PROMPT.format(question=question), "decompose")
            sub_queries = [q for q in result.get("sub_queries", []) if q and q.strip()]
            return sub_queries[:MAX_SUB_QUERIES] or [question]
        except Exception as e:  # noqa: BLE001 -- fall back rather than fail the whole request
            print(f"[modular-rag] decompose failed, falling back to original question: {e}")
            return [question]

    def retrieve_and_build_prompt(self, question, gen_model, filters=NO_FILTERS):
        self._ensure_pipeline()
        from retrieval.hybrid_fusion import hybrid_retrieve
        from retrieval.rerank import rerank_candidates

        sub_queries = self._decompose(question, gen_model)

        pooled = {}
        for sq in sub_queries:
            candidates = hybrid_retrieve(sq, self._ctx, pool_size=self._cfg.rerank_pool_size,
                                         lexical=self._cfg.lexical, year_range=year_range_of(filters))
            candidates = rerank_candidates(sq, candidates, self._ctx.reranker)
            for c in candidates:
                if c["docid"] not in pooled or c["score"] > pooled[c["docid"]]["score"]:
                    pooled[c["docid"]] = c

        passages = sorted(pooled.values(), key=lambda c: -c["score"])[:filters["top_k"] or MODULAR_FINAL_K]
        context_block = self._format_context_block(passages)
        prompt = self._prompt_template.format(context_block=context_block, question=question)
        return prompt, passages, {"sub_queries": sub_queries}


modular_rag = ModularRag()


class CaseStore:
    """docid -> full judgments_json record, for the case viewer on the sources
    list. Reuses rag_pipeline's docid_index (built from index.csv, ~4MB) --
    loaded lazily on the first lookup and kept in memory; the record itself is
    read from its own JSON file per request."""

    def __init__(self):
        self._lock = threading.Lock()
        self._index = None

    def get(self, docid):
        from common.io_utils import build_docid_index, load_full_judgment
        if self._index is None:
            with self._lock:
                if self._index is None:
                    self._index = build_docid_index()
        record = load_full_judgment(docid, self._index)
        if record is None:
            return None
        sections = record.get("sections") or {}
        return {
            "docid": str(record.get("docid", docid)),
            "case_number": record.get("case_number", ""),
            "year": record.get("year"),
            "title": sections.get("title", ""),
            "law": sections.get("law", ""),
            "short_text": sections.get("short_text", ""),
            "long_text": sections.get("long_text", ""),
            "judge": sections.get("judge", ""),
            "source": sections.get("source", ""),
        }


case_store = CaseStore()


def index_files():
    """Index/data files retrieval and the case viewer need -> exists?"""
    import config as cfg  # rag_pipeline/config.py
    model_dir = f"{cfg.CHUNK_INDEX_TAG}_{cfg.DENSE_MODEL_KEY}"
    return {
        "chunks": os.path.isfile(cfg.CHUNKS_PATH),
        "docid_index": os.path.isfile(cfg.DOCID_INDEX_PATH),
        "chunk_embeddings": os.path.isdir(os.path.join(cfg.CHUNK_EMB_ROOT, model_dir)),
        "doc_sparse": os.path.isfile(os.path.join(cfg.CHUNK_EMB_ROOT, f"doc_sparse_{cfg.DENSE_MODEL_KEY}",
                                                  "doc_sparse.npz")),
        "judgments_index": os.path.isfile(cfg.JUDGMENTS_INDEX_CSV),
    }


def health_report():
    """(ok, report) for /api/health: database, retrieval index, LLM. Cheap --
    it never loads the retrieval models (that takes ~1 min); `loaded` says
    whether a request has loaded them yet."""
    import config as cfg  # rag_pipeline/config.py
    report = {}

    try:
        get_store().ping()
        report["db"] = {"ok": True}
    except Exception as e:  # noqa: BLE001 -- reported, not raised
        report["db"] = {"ok": False, "error": str(e)}

    files = index_files()
    rm = retrieval_models
    index = {"ok": all(files.values()) and rm._load_error is None, "files": files,
             "loaded": {"chunk_dense": rm.chunk_dense is not None, "sparse": rm.sparse is not None,
                        "reranker": rm.reranker is not None},
             "device": cfg.RETRIEVAL_DEVICE, "model_endpoint": cfg.MODEL_ENDPOINT or None}
    if rm._load_error:
        index["error"] = rm._load_error
    report["index"] = index

    if LLM_BACKEND == "runpod":
        try:
            # RunPod answers /health itself (worker + job counts) without waking a worker.
            report["llm"] = {"ok": True, "backend": "runpod", "model": REMOTE_LLM_MODEL,
                             "endpoint": get_remote_llm().client.health()}
        except Exception as e:  # noqa: BLE001 -- reported, not raised
            report["llm"] = {"ok": False, "backend": "runpod", "error": str(e)}
    else:
        try:
            # The model is picked per request in the UI, so any chat model will do.
            names = [m["name"] for m in ollama_request("/api/tags", timeout=5).get("models", [])
                     if "embed" not in m["name"].lower()]
            report["llm"] = {"ok": bool(names), "host": OLLAMA_HOST, "models": names, "num_ctx": NUM_CTX}
            if not names:
                report["llm"]["error"] = "no chat model pulled"
        except Exception as e:  # noqa: BLE001 -- reported, not raised
            report["llm"] = {"ok": False, "host": OLLAMA_HOST, "error": str(e)}

    ok = all(part["ok"] for part in report.values())
    return ok, report


class RateLimiter:
    """At most `limit` hits per key in any `window` seconds (sliding window).
    limit <= 0 disables it."""

    def __init__(self, limit, window):
        self.limit, self.window = limit, window
        self._hits = {}
        self._lock = threading.Lock()

    def allow(self, key, now=None):
        """True and count the hit, or False and the seconds until a slot frees up."""
        if self.limit <= 0:
            return True, 0
        now = time.monotonic() if now is None else now
        with self._lock:
            hits = [t for t in self._hits.get(key, ()) if now - t < self.window]
            if len(hits) >= self.limit:
                self._hits[key] = hits
                return False, int(self.window - (now - hits[0])) + 1
            hits.append(now)
            self._hits[key] = hits
            return True, 0


auth_limiter = RateLimiter(AUTH_RATE_LIMIT, RATE_WINDOW_SEC)
llm_limiter = RateLimiter(LLM_RATE_LIMIT, RATE_WINDOW_SEC)
LLM_PATHS = {"/api/generate", "/api/generate_naive", "/api/generate_advanced", "/api/generate_modular"}


class Handler(BaseHTTPRequestHandler):
    # Quiet the default per-request stderr logging noise a bit.
    def log_message(self, fmt, *args):
        print("[server]", self._client_ip(), fmt % args)

    def _send_json(self, obj, status=200, headers=None):
        body = json.dumps(obj).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        for k, v in (headers or {}).items():
            self.send_header(k, v)
        self.end_headers()
        self.wfile.write(body)

    def _send_file(self, rel_path, content_type):
        fp = ROOT / rel_path
        if not fp.exists():
            self.send_error(404, "Not found")
            return
        body = fp.read_bytes()
        self.send_response(200)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-cache")
        self.end_headers()
        self.wfile.write(body)

    def _read_json_body(self):
        """Parsed JSON body. Raises json.JSONDecodeError (callers answer 400),
        or ValueError("too large") past MAX_BODY_BYTES."""
        length = int(self.headers.get("Content-Length", 0))
        if length > MAX_BODY_BYTES:
            raise ValueError("request body too large")
        return json.loads(self.rfile.read(length) or b"{}")

    def _read_object_body(self):
        """JSON object body, or None after a 400/413 was sent."""
        try:
            body = self._read_json_body()
        except json.JSONDecodeError:
            self._send_json({"error": "Invalid JSON body"}, status=400)
            return None
        except ValueError as e:
            self._send_json({"error": str(e)}, status=413)
            return None
        if not isinstance(body, dict):
            self._send_json({"error": "JSON body must be an object"}, status=400)
            return None
        return body

    # ---- sessions ----
    def _session_token(self):
        cookie = SimpleCookie()
        try:
            cookie.load(self.headers.get("Cookie", ""))
        except Exception:  # noqa: BLE001 -- a malformed Cookie header just means "not logged in"
            return None
        morsel = cookie.get(SESSION_COOKIE)
        return morsel.value if morsel else None

    def _current_user(self):
        return get_store().user_for_session(self._session_token())

    def _require_user(self):
        """The logged-in user, or None after a 401 was sent."""
        user = self._current_user()
        if user is None:
            self._send_json({"error": "กรุณาเข้าสู่ระบบ", "login_required": True}, status=401)
        return user

    @staticmethod
    def _session_cookie(token, max_age):
        secure = "; Secure" if SECURE_COOKIE else ""
        return {"Set-Cookie": f"{SESSION_COOKIE}={token}; Path=/; HttpOnly; SameSite=Lax; Max-Age={max_age}{secure}"}

    def _client_ip(self):
        """The caller's IP. Behind the proxy every connection comes from
        127.0.0.1, so trust the proxy's X-Forwarded-For (its last entry is
        the address the proxy itself saw)."""
        forwarded = self.headers.get("X-Forwarded-For", "") if TRUST_PROXY else ""
        if forwarded.strip():
            return forwarded.split(",")[-1].strip()
        return self.client_address[0]

    def _over_limit(self, limiter, key):
        """True after a 429 was sent."""
        ok, retry_after = limiter.allow(key)
        if not ok:
            self._send_json({"error": f"ส่งคำขอถี่เกินไป กรุณารออีก {retry_after} วินาที"}, status=429,
                            headers={"Retry-After": str(retry_after)})
        return not ok

    # ---- GET ----
    def do_GET(self):
        path = self.path.split("?", 1)[0]
        if path in ("/", "/index.html"):
            self._send_file("index.html", "text/html; charset=utf-8")
        elif path in STATIC_FILES:
            self._send_file(*STATIC_FILES[path])
        elif path == "/api/health":
            # Public, for uptime checks: 200 when db + index + LLM are all fine, else 503.
            ok, report = health_report()
            self._send_json({"ok": ok, **report}, status=200 if ok else 503)
        elif path == "/api/models":
            # Public: the status lights poll it before anyone has logged in.
            try:
                self._send_json({"models": llm_models()})
            except (urllib.error.URLError, ConnectionRefusedError) as e:
                self._send_json(
                    {"error": f"Cannot reach Ollama at {OLLAMA_HOST}: {e}"},
                    status=502,
                )
        elif path == "/api/auth/config":
            # Public: the login screen greys out sign-up when it's closed.
            self._send_json({"registration_open": not REGISTRATION_CLOSED})
        elif path == "/api/auth/me":
            user = self._require_user()
            if user:
                retrieval_models.warmup_async()  # page opened with a live session
                self._send_json({"user": user})
        elif not path.startswith("/api/"):
            self.send_error(404, "Not found")
        else:
            user = self._require_user()
            if user is None:
                return
            m = CHAT_RE.fullmatch(path)
            if path == "/api/ps":
                if LLM_BACKEND == "runpod":
                    self._send_json({"models": []})  # Ollama-only view; nothing loads locally
                    return
                try:
                    self._send_json(ollama_request("/api/ps"))
                except (urllib.error.URLError, ConnectionRefusedError) as e:
                    self._send_json({"error": str(e)}, status=502)
            elif path.startswith("/api/case/"):
                self._handle_case(path[len("/api/case/"):])
            elif path == "/api/history":
                self._send_json({"runs": get_store().list_compare_runs(user["id"])})
            elif path == "/api/chats":
                self._send_json({"chats": get_store().list_chats(user["id"])})
            elif m:
                chat = get_store().get_chat(user["id"], int(m.group(1)))
                if chat is None:
                    self._send_json({"error": "chat not found"}, status=404)
                else:
                    self._send_json({"chat": chat})
            else:
                self.send_error(404, "Not found")

    def _handle_case(self, docid):
        # docids are numeric; anything else never reaches the filesystem lookup
        if not docid.isdigit():
            self._send_json({"error": "invalid docid"}, status=400)
            return
        try:
            case = case_store.get(docid)
        except Exception as e:  # noqa: BLE001 -- e.g. judgments_json/ file missing
            traceback.print_exc()
            self._send_json({"error": f"Failed to load case {docid}: {e}"}, status=500)
            return
        if case is None:
            self._send_json({"error": f"case {docid} not found"}, status=404)
            return
        self._send_json(case)

    # ---- POST ----
    def do_POST(self):
        path = self.path.split("?", 1)[0]
        _request_ctx.user_id = None
        if path in ("/api/auth/register", "/api/auth/login"):
            if self._over_limit(auth_limiter, self._client_ip()):
                return
            if path.endswith("register") and REGISTRATION_CLOSED:
                self._send_json({"error": "ปิดรับสมัครสมาชิกชั่วคราว กรุณาติดต่อผู้ดูแลระบบ"}, status=403)
                return
            self._handle_auth(register=path.endswith("register"))
            return
        if path == "/api/auth/logout":
            token = self._session_token()
            if token:
                get_store().delete_session(token)
            self._send_json({"ok": True}, headers=self._session_cookie("", 0))
            return
        if not path.startswith("/api/"):
            self.send_error(404, "Not found")
            return
        user = self._require_user()
        if user is None:
            return
        _request_ctx.user_id = user["id"]
        m = CHAT_MESSAGES_RE.fullmatch(path)
        if (path in LLM_PATHS or m) and self._over_limit(llm_limiter, user["id"]):
            return
        if path == "/api/warmup":
            # The page pings this every few minutes while someone is actively
            # using it, so the GPU worker stays warm between their questions.
            retrieval_models.warmup_async()
            self._send_json({"ok": True})
        elif path == "/api/generate":
            self._handle_generate_nonrag()
        elif path == "/api/generate_naive":
            self._handle_generate_rag(naive_rag, "Naive RAG")
        elif path == "/api/generate_advanced":
            self._handle_generate_rag(advanced_rag, "Advanced RAG")
        elif path == "/api/generate_modular":
            self._handle_generate_rag(modular_rag, "Modular RAG")
        elif path == "/api/history":
            self._handle_history_add(user)
        elif path == "/api/history/import":
            self._handle_history_import(user)
        elif path == "/api/chats":
            self._handle_chat_create(user)
        elif m:
            self._handle_chat_message(user, int(m.group(1)))
        else:
            self.send_error(404, "Not found")

    # ---- PATCH / DELETE ----
    def do_PATCH(self):
        path = self.path.split("?", 1)[0]
        m = CHAT_RE.fullmatch(path)
        if not m:
            self.send_error(404, "Not found")
            return
        user = self._require_user()
        if user is None:
            return
        body = self._read_object_body()
        if body is None:
            return
        title = body.get("title")
        if title is not None and (not isinstance(title, str) or not title.strip()):
            self._send_json({"error": "title must be a non-empty string"}, status=400)
            return
        settings = body.get("settings")
        if settings is not None and not isinstance(settings, dict):
            self._send_json({"error": "settings must be an object"}, status=400)
            return
        if not get_store().update_chat(user["id"], int(m.group(1)), title=title.strip() if title else None,
                                       settings=settings):
            self._send_json({"error": "chat not found"}, status=404)
            return
        self._send_json({"ok": True})

    def do_DELETE(self):
        path = self.path.split("?", 1)[0]
        hm, cm = HISTORY_ITEM_RE.fullmatch(path), CHAT_RE.fullmatch(path)
        if path != "/api/history" and not hm and not cm:
            self.send_error(404, "Not found")
            return
        user = self._require_user()
        if user is None:
            return
        store = get_store()
        if path == "/api/history":
            store.clear_compare_runs(user["id"])
            ok = True
        elif hm:
            ok = store.delete_compare_run(user["id"], int(hm.group(1)))
        else:
            ok = store.delete_chat(user["id"], int(cm.group(1)))
        if ok:
            self._send_json({"ok": True})
        else:
            self._send_json({"error": "not found"}, status=404)

    # ---- accounts ----
    def _handle_auth(self, register):
        body = self._read_object_body()
        if body is None:
            return
        store = get_store()
        if register:
            try:
                user = store.create_user(body.get("username"), body.get("password"))
            except ValueError as e:
                self._send_json({"error": str(e)}, status=400)
                return
        else:
            user = store.verify_user(body.get("username"), body.get("password"))
            if user is None:
                self._send_json({"error": "ชื่อผู้ใช้หรือรหัสผ่านไม่ถูกต้อง"}, status=401)
                return
        token = store.create_session(user["id"])
        retrieval_models.warmup_async()
        self._send_json({"user": user}, headers=self._session_cookie(token, db.SESSION_TTL_SEC))

    # ---- comparison history ----
    @staticmethod
    def _parse_run(raw):
        """A comparison run from the webui, or ValueError. `ts` is optional
        (seconds); imported runs keep their original time."""
        if not isinstance(raw, dict):
            raise ValueError("run must be an object")
        model, prompt, results = raw.get("model"), raw.get("prompt"), raw.get("results")
        if not isinstance(model, str) or not isinstance(prompt, str) or not prompt.strip():
            raise ValueError("run needs model and prompt")
        if not isinstance(results, dict):
            raise ValueError("run.results must be an object")
        filters = raw.get("filters")
        if filters is not None and not isinstance(filters, dict):
            raise ValueError("run.filters must be an object")
        ts = raw.get("ts")
        if ts is not None and (isinstance(ts, bool) or not isinstance(ts, (int, float))):
            raise ValueError("run.ts must be a number")
        return {"model": model, "prompt": prompt, "results": results, "filters": filters}, ts

    def _handle_history_add(self, user):
        body = self._read_object_body()
        if body is None:
            return
        try:
            run, ts = self._parse_run(body)
        except ValueError as e:
            self._send_json({"error": str(e)}, status=400)
            return
        self._send_json({"id": get_store().add_compare_run(user["id"], run, ts=ts)})

    def _handle_history_import(self, user):
        """Moves runs saved in the browser (before accounts existed) into this
        account. All-or-nothing: one bad entry rejects the batch."""
        body = self._read_object_body()
        if body is None:
            return
        raw_runs = body.get("runs")
        if not isinstance(raw_runs, list):
            self._send_json({"error": "runs must be a list"}, status=400)
            return
        try:
            parsed = [self._parse_run(r) for r in raw_runs]
        except ValueError as e:
            self._send_json({"error": str(e)}, status=400)
            return
        store = get_store()
        for run, ts in parsed:
            store.add_compare_run(user["id"], run, ts=ts)
        self._send_json({"imported": len(parsed)})

    # ---- chats ----
    def _handle_chat_create(self, user):
        body = self._read_object_body()
        if body is None:
            return
        settings = body.get("settings")
        if settings is not None and not isinstance(settings, dict):
            self._send_json({"error": "settings must be an object"}, status=400)
            return
        self._send_json({"chat": get_store().create_chat(user["id"], chat_mod.NEW_CHAT_TITLE, settings)})

    def _handle_chat_message(self, user, chat_id):
        store = get_store()
        chat = store.get_chat(user["id"], chat_id)
        if chat is None:
            self._send_json({"error": "chat not found"}, status=404)
            return
        body = self._read_object_body()
        if body is None:
            return
        content = body.get("content").strip() if isinstance(body.get("content"), str) else ""
        model = body.get("model").strip() if isinstance(body.get("model"), str) else ""
        if not content or not model:
            self._send_json({"error": "model and content are required"}, status=400)
            return
        try:
            filters = parse_filters(body.get("filters"))
            modules = chat_mod.parse_modules(body.get("modules"))
        except ValueError as e:
            self._send_json({"error": str(e)}, status=400)
            return

        history = chat["messages"]
        title = None
        if not history and chat["title"] == chat_mod.NEW_CHAT_TITLE:
            title = chat_mod.title_from(content)
        store.update_chat(user["id"], chat_id, title=title,
                          settings={"model": model, "modules": modules, "filters": filters})
        user_msg = store.add_message(chat_id, "user", content)
        self._stream_chat_reply(chat_id, content, model, modules, filters, history, user_msg, title)

    def _stream_chat_reply(self, chat_id, content, model, modules, filters, history, user_msg, title):
        """NDJSON: user_message, route, retrieval (when it searched), token...,
        then done with the saved assistant message -- or error. Whatever
        happens, the (possibly partial) reply is saved so the chat stays whole."""
        self.send_response(200)
        self.send_header("Content-Type", "application/x-ndjson; charset=utf-8")
        self.send_header("Cache-Control", "no-cache")
        self.end_headers()

        meta = {"model": model, "modules": modules, "filters": filters}
        parts = []
        disconnected = False
        t0 = time.time()
        try:
            self._send_event({"type": "user_message", "message": user_msg, "title": title})

            decision = chat_mod.route(content, history, model,
                                      lambda m, p: llm_generate_json(m, p, "chat_router"),
                                      enabled=modules["router"])
            meta["route"] = decision
            meta["route_elapsed_sec"] = round(time.time() - t0, 2)
            self._send_event({"type": "route", **decision, "elapsed_sec": meta["route_elapsed_sec"]})

            if decision["need_retrieval"]:
                t1 = time.time()
                queries = [decision["query"]]
                if modules["decompose"]:
                    queries = modular_rag._decompose(decision["query"], model)
                    meta["sub_queries"] = queries
                found = chat_mod.retrieve(queries, modules, filters["top_k"] or chat_mod.DEFAULT_TOP_K,
                                          year_range_of(filters), retrieval_models)
                passages = [chat_mod.passage_record(p) for p in found]
                meta["passages"] = passages
                meta["retrieved"] = display_sources(passages)
                meta["retrieval_elapsed_sec"] = round(time.time() - t1, 2)
                self._send_event({"type": "retrieval", "retrieved": meta["retrieved"],
                                  "sub_queries": meta.get("sub_queries"),
                                  "retrieval_elapsed_sec": meta["retrieval_elapsed_sec"]})
                prompt = chat_mod.build_prompt(content, history, passages, searched=True)
            else:
                passages = chat_mod.latest_passages(history)
                if passages:
                    meta["reused_sources"] = display_sources(passages)
                prompt = chat_mod.build_prompt(content, history, passages, searched=False)

            resp, t_gen = llm_open_stream(model, prompt)
            with resp:
                for kind, payload in iter_llm_stream(resp, model, t_gen, "chat"):
                    if kind == "token":
                        parts.append(payload)
                        self._send_event({"type": "token", "text": payload})
                    else:
                        meta.update({k: payload[k] for k in ("elapsed_sec", "tokens_per_sec", "eval_count")})
        except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError):
            print("[server] chat client disconnected; reply saved as stopped")
            meta["stopped"] = True
            meta["error"] = "หยุดการสร้างคำตอบแล้ว"
            disconnected = True
        except urllib.error.HTTPError as e:
            meta["error"] = f"Ollama returned {e.code}: {e.read().decode('utf-8', 'ignore')}"
        except (urllib.error.URLError, ConnectionRefusedError, RemoteModelError) as e:
            meta["error"] = llm_unreachable_message(e)
        except Exception as e:  # noqa: BLE001 -- headers are already sent, report in-band
            traceback.print_exc()
            meta["error"] = str(e)

        meta["total_elapsed_sec"] = round(time.time() - t0, 2)
        saved = get_store().add_message(chat_id, "assistant", "".join(parts), meta)
        if disconnected:
            return
        try:
            if meta.get("error"):
                self._send_event({"type": "error", "error": meta["error"], "message": saved})
            else:
                self._send_event({"type": "done", "message": saved})
        except OSError:
            pass

    def _read_generate_body(self):
        """(model, prompt, stream, filters) from the POST body, or None after a 400 was sent."""
        body = self._read_object_body()
        if body is None:
            return None
        model = body.get("model").strip() if isinstance(body.get("model"), str) else ""
        prompt = body.get("prompt").strip() if isinstance(body.get("prompt"), str) else ""
        if not model or not prompt:
            self._send_json({"error": "model and prompt are required"}, status=400)
            return None
        try:
            filters = parse_filters(body.get("filters"))
        except ValueError as e:
            self._send_json({"error": str(e)}, status=400)
            return None
        return model, prompt, bool(body.get("stream")), filters

    def _handle_generate_nonrag(self):
        parsed = self._read_generate_body()
        if parsed is None:
            return
        model, prompt, stream, _filters = parsed  # filters only steer retrieval
        self._generate(model, prompt, stream, {}, source="compare_nonrag")

    def _handle_generate_rag(self, rag, label):
        parsed = self._read_generate_body()
        if parsed is None:
            return
        model, question, stream, filters = parsed

        try:
            t0 = time.time()
            prompt, passages, extra = rag.retrieve_and_build_prompt(question, model, filters)
            retrieval_elapsed = time.time() - t0
        except Exception as e:  # noqa: BLE001
            self._send_json({"error": str(e)}, status=502)
            return

        meta = {"retrieval_elapsed_sec": round(retrieval_elapsed, 2), "retrieved": display_sources(passages), "label": label,
                "filters": filters}
        meta.update(extra)
        self._generate(model, prompt, stream, meta, source="compare_" + label.split()[0].lower())

    def _generate(self, model, prompt, stream, meta, source):
        """Generate and respond: one JSON object, or (stream=True) NDJSON
        events -- meta, token..., done -- where `done` has the same shape as
        the one-shot response. Failing to reach Ollama is still a plain 502
        JSON error in both modes, since it happens before streaming starts."""
        try:
            if stream:
                resp, t0 = llm_open_stream(model, prompt)
            else:
                gen = llm_generate(model, prompt, source)
        except urllib.error.HTTPError as e:
            self._send_json(
                {"error": f"Ollama returned {e.code}: {e.read().decode('utf-8', 'ignore')}"},
                status=502,
            )
            return
        except (urllib.error.URLError, ConnectionRefusedError, RemoteModelError) as e:
            self._send_json({"error": llm_unreachable_message(e)}, status=502)
            return

        if not stream:
            gen.update(meta)
            self._send_json(gen)
            return
        self._stream_generation(resp, model, t0, meta, source)

    def _send_event(self, obj):
        self.wfile.write(json.dumps(obj, ensure_ascii=False).encode("utf-8") + b"\n")
        self.wfile.flush()

    def _stream_generation(self, resp, model, t0, meta, source):
        # HTTP/1.0 response with no Content-Length: the body ends when the
        # connection closes, so no chunked encoding is needed.
        self.send_response(200)
        self.send_header("Content-Type", "application/x-ndjson; charset=utf-8")
        self.send_header("Cache-Control", "no-cache")
        self.end_headers()
        try:
            with resp:
                self._send_event({"type": "meta", **meta})
                for kind, payload in iter_llm_stream(resp, model, t0, source):
                    if kind == "token":
                        self._send_event({"type": "token", "text": payload})
                    else:
                        payload.update(meta)
                        self._send_event({"type": "done", **payload})
        except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError):
            # Browser hit Stop / closed the tab; leaving `with resp` closed the
            # Ollama connection, which cancels the generation there too.
            print("[server] client disconnected mid-stream; generation cancelled")
        except Exception as e:  # noqa: BLE001 -- headers are already sent, report in-band
            traceback.print_exc()
            try:
                self._send_event({"type": "error", "error": str(e)})
            except OSError:
                pass


def main():
    if retrieval_models.remote:
        # Index-only loading (no models) -- do it now so the first search doesn't wait.
        threading.Thread(target=retrieval_models.ensure_loaded, daemon=True).start()
    server = ThreadingHTTPServer((HOST, PORT), Handler)
    print(f"Serving {ROOT / 'index.html'} at http://{HOST}:{PORT}/")
    if LLM_BACKEND == "runpod":
        print(f"LLM: {REMOTE_LLM_MODEL} on the RunPod worker (RAG_LLM_BACKEND=runpod)")
    else:
        print(f"Proxying Ollama at {OLLAMA_HOST}, num_ctx={NUM_CTX} (make sure `ollama serve` is running)")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()

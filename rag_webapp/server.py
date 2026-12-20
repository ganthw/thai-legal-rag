"""
Web server for the CBR-Chatbot webui (FastAPI, run by uvicorn).

- Serves the static frontend (index.html).
- Proxies a couple of small JSON endpoints to a local Ollama instance so the
  browser never has to talk to Ollama directly (sidesteps CORS entirely,
  since everything is same-origin through this server).
- /api/generate_naive wires up "Naive RAG": plain dense search over
  rag_pipeline's chunk index (bge-m3-nitibench, chunking module only), reusing
  the retriever + prompts already built in the sibling rag_pipeline/ project
  instead of re-implementing retrieval from scratch.
- /api/generate_advanced wires up "Advanced RAG"
  (chunking + hybrid sparse/dense fusion + cross-encoder reranking, top 5 cases).
- /api/generate_modular wires up "Advanced RAG + Decomposition" (called
  "Modular RAG" up to v2.2.1): LLM query *decomposition*
  (not rag_pipeline's query_rewrite paraphrasing module) -- splits the question into
  sub-issues, runs hybrid+rerank independently per sub-issue, then keeps
  only the global top-5 highest-reranked passages across all sub-issues for
  generation. All three RAG cards hand the LLM the same number of cases
  (CARD_TOP_K) so the comparison isolates the retrieval method.
  Advanced and Modular search the way the chat does (find_cases): the case
  numbers and มาตรา in the question, repeated records dropped, each case's
  headnote next to its matched chunk. Naive stays plain dense search. All
  share their chunk/sparse/reranker models via RetrievalModels.
- The three RAG endpoints accept optional `filters` in the POST body:
  {"top_k": 1-10, "year_from": int, "year_to": int} -- how many cases go to
  the LLM (default: CARD_TOP_K for every card) and a Buddhist-era range of decision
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

import contextvars
import csv
import io
import json
import mimetypes
import os
import queue
import sqlite3
import sys
import threading
import time
import traceback
import urllib.request
import urllib.error
from pathlib import Path

import anyio
from fastapi import Depends, FastAPI, File, Form, Query, Request, UploadFile
from fastapi.responses import FileResponse, JSONResponse, Response, StreamingResponse
from starlette.concurrency import run_in_threadpool
from starlette.exceptions import HTTPException as StarletteHTTPException
from starlette.staticfiles import StaticFiles

ROOT = Path(__file__).resolve().parent


def read_version(path=ROOT.parent / "VERSION"):
    """The release this code is, from the VERSION file deploy/deploy.sh writes
    at the repo root of each release (first word, e.g. "v2.0.1"); "dev" when
    there is none (a git checkout)."""
    try:
        words = Path(path).read_text(encoding="utf-8").split()
    except OSError:
        return "dev"
    return words[0] if words else "dev"


APP_VERSION = read_version()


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

import cases as cases_mod  # noqa: E402
import chat as chat_mod  # noqa: E402  (needs rag_pipeline/src on sys.path)
import db  # noqa: E402
from retrieval.remote_models import RemoteModelError  # noqa: E402

SESSION_COOKIE = "rag_session"
MAX_BODY_BYTES = 20 * 1024 * 1024  # a History import carries whole past runs
# The page's scripts, built CSS and vendored libraries (under /static/); with
# index.html, nothing else on disk is reachable. frontend/ builds app.css + vendor/.
STATIC_DIR = ROOT / "static"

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
# itself until it exhausts the context window. 2048 is the RunPod worker's own
# cap (768 until v2.2.0 cut about half of the cards' answers off mid-sentence);
# an answer that still reaches it is marked `cut_off`.
# Every call uses the same num_ctx: Ollama reloads the model when it changes.
GEN_OPTIONS = {"temperature": 0.2, "num_predict": 2048, "num_ctx": NUM_CTX}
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


def ollama_generate_json(model, prompt, retries=2, timeout=120, usage=None, max_tokens=None):
    """Like rag_pipeline's ollama_client.generate_json: ask for format=json,
    retry + strip stray code fences on malformed output. `usage` (a dict),
    if given, collects the token counts of every attempt."""
    options = {**JSON_OPTIONS, "num_predict": max_tokens} if max_tokens else JSON_OPTIONS

    def call():
        result = ollama_request(
            "/api/generate",
            {"model": model, "prompt": prompt, "stream": False, "format": "json",
             "options": options, **GEN_EXTRA},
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


def ollama_open_stream(model, prompt, timeout=300, max_tokens=None):
    """Start a streaming generation. Connecting happens here (not lazily in
    iter_ollama_stream) so a down Ollama still surfaces as URLError/HTTPError
    before the handler has committed to a 200 streaming response."""
    options = {**GEN_OPTIONS, "num_predict": max_tokens} if max_tokens else GEN_OPTIONS
    req = urllib.request.Request(
        OLLAMA_HOST + "/api/generate",
        data=json.dumps({"model": model, "prompt": prompt, "stream": True,
                         "options": options, **GEN_EXTRA}).encode("utf-8"),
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


# Who the current request is for, so usage rows get a user without threading
# it through every call. Each LLM route sets it; streamed replies set it again
# for every step, since those run on whichever pool thread is free.
_current_user_id = contextvars.ContextVar("current_user_id", default=None)


def record_usage(source, model, prompt_tokens, completion_tokens, elapsed_sec=None):
    user_id = _current_user_id.get()
    try:
        try:
            get_store().record_llm_usage(user_id, source, model, prompt_tokens, completion_tokens, elapsed_sec)
        except sqlite3.IntegrityError:  # the account was deleted meanwhile: keep the tokens, not the user
            get_store().record_llm_usage(None, source, model, prompt_tokens, completion_tokens, elapsed_sec)
    except Exception as e:  # noqa: BLE001 -- stats must never break a reply
        print(f"[server] could not record usage: {e}")


def llm_generate_json(model, prompt, source, max_tokens=None):
    """The reply as parsed JSON; max_tokens defaults to JSON_OPTIONS' short budget."""
    usage = {}
    t0 = time.time()
    if LLM_BACKEND == "runpod":
        model = REMOTE_LLM_MODEL
        llm = get_remote_llm()

        def call():
            gen = llm.generate(prompt, max_tokens=max_tokens or JSON_OPTIONS["num_predict"],
                               temperature=JSON_OPTIONS["temperature"], json_mode=True)
            _add_usage(usage, gen["prompt_eval_count"], gen["eval_count"])
            return gen["response"]
    try:
        if LLM_BACKEND == "runpod":
            return generate_json_with_retries(call, model, retries=2)
        return ollama_generate_json(model, prompt, usage=usage, max_tokens=max_tokens,
                                    timeout=300 if max_tokens else 120)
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


def mark_cut_off(stats):
    """stats (a finished answer's) with `cut_off`: it ran out of room, so its end is missing."""
    stats["cut_off"] = (stats.get("eval_count") or 0) >= GEN_OPTIONS["num_predict"]
    return stats


def llm_open_stream(model, prompt, max_tokens=None):
    """(stream, t0). A down backend raises here, before any response is sent."""
    if LLM_BACKEND == "runpod":
        stream = get_remote_llm().open_stream(prompt, max_tokens=max_tokens or GEN_OPTIONS["num_predict"],
                                              temperature=GEN_OPTIONS["temperature"])
        return stream, stream.t0
    return ollama_open_stream(model, prompt, max_tokens=max_tokens)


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


# Filters from the webui (POST body `filters`). top_k is capped at 10: chunks average ~800 Thai chars, so many more would crowd the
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

# How many cases every RAG card (Naive, Advanced, Advanced + Decomposition)
# hands the LLM when the user picks no top-k: one number for all three, so a
# rating difference comes from the retrieval method and not from how many
# cases the model got to read (up to v2.2.2 it was 5 / 10 / 3). 5 = the chat's
# default too, and few enough for the 4B model with a headnote per case.
CARD_TOP_K = 5


def display_sources(passages):
    """The sources list shown to the user: one row per passage the LLM was
    given, in the same order. `n` is the [n] the passage has in the prompt, so
    the page can tell which case an answer's [n] is -- never drop or reorder
    rows here (results saved up to v2.1.0 have no `n`: rows of a repeated case
    number were hidden, so their position doesn't give the number). docid
    opens the case viewer (/api/case/<docid>); text is the chunk that matched,
    shown there as "why this case was retrieved"."""
    return [{"n": n, "case_number": p["case_number"], "year": p["year"], "score": round(p["score"], 4),
             "docid": p.get("docid"), "text": p.get("text", "")} for n, p in enumerate(passages, 1)]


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
        self.law_index = None  # statute citation -> cases citing it (retrieval/law_citations.py)
        self.case_index = None  # case number -> docids (retrieval/case_numbers.py)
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
                from retrieval.case_numbers import CaseNumberIndex
                self.case_index = CaseNumberIndex(self.chunk_dense.meta, self.chunk_dense.docid_to_rows)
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
                from retrieval.law_citations import LawIndex
                self.law_index = LawIndex(self.chunk_dense.meta, self.chunk_dense.docid_to_rows)
                self.sparse = sparse
                print(f"[retrieval-models] sparse + reranker + law index ready in {time.time() - t0:.1f}s")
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

    DEFAULT_TOP_K = CARD_TOP_K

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


# Which retrieval the comparison cards ran, stamped on each card's result as
# `pipeline` (and so on the saved run and its research rating). Bump when a
# card's retrieval or prompt changes, so answers from before and after can be
# told apart. (none) = up to v2.1.0; 2 = Advanced/Modular search like the chat
# (case numbers, มาตรา, repeats dropped, headnotes in the context); 3 = answers up
# to 2048 tokens (was 768), no made-up มาตรา in Modular's sub-issues, more repeats caught;
# 4 = every card hands the LLM CARD_TOP_K (5) cases by default (was Naive 5 / Advanced 10 / Adv+D 3);
# 5 = sub-issues take turns (chat.take_turns, not raw scores across them), the reranker reads each chunk
# with its case number + area of law, answers name a case's year and don't present old law as current.
CARD_PIPELINE_VERSION = "5"
HYBRID_RERANK = {"hybrid": True, "rerank": True}  # the chat's retrieval modules the two cards below use


def find_cases(queries, modules, top_k, filters, citations=(), numbers=(), named_query=None):
    """(passages, missing_cases): the cases the chat and the Advanced/Modular
    cards hand the LLM. chat.retrieve() over `queries` (citations = the
    (code, มาตรา) the user named, added to each rerank pool), then the cases
    the user named by number (case_numbers.parse_case_numbers) ahead of
    everything, their chunk the one best matching `named_query`; repeated
    records dropped (chat.drop_repeats); each passage with its case's headnote
    (with_headnote). missing_cases: named numbers the corpus doesn't have."""
    found = chat_mod.retrieve(queries, modules, top_k + chat_mod.REPEAT_SLACK, year_range_of(filters),
                              retrieval_models, citations=citations)
    missing = []
    if numbers:
        named, missing = chat_mod.named_cases(numbers, named_query or queries[0], retrieval_models)
        named_ids = {c["docid"] for c in named}
        found = named + [c for c in found if c["docid"] not in named_ids]
    found = chat_mod.drop_repeats(found, case_store.get, top_k)
    return [with_headnote(chat_mod.passage_record(p)) for p in found], missing


def card_prompt(question, queries, modules, top_k, filters):
    """(prompt, passages, extra meta) for the Advanced/Modular cards: the
    question's มาตรา and case numbers used as in the chat (one message, no
    history), the cases' headnotes in the context block. `queries` are what
    gets searched (the question, or its sub-issues)."""
    from generation.prompts import GENERATION_WITH_HEADNOTE_PROMPT, format_context_block
    from retrieval.case_numbers import parse_case_numbers
    from retrieval.law_citations import parse_citations

    extra = {}
    citations = parse_citations(question)
    if citations:
        extra["citations"] = citations
        searched = chat_mod.mention_citations(queries, citations)
        if searched != queries:
            extra["search_queries"] = queries = searched
    passages, missing = find_cases(queries, modules, top_k, filters, citations=citations,
                                   numbers=parse_case_numbers(question), named_query=question)
    if missing:
        extra["missing_cases"] = missing
    prompt = GENERATION_WITH_HEADNOTE_PROMPT.format(context_block=format_context_block(passages),
                                                    notes=chat_mod.missing_cases_note(missing), question=question)
    return prompt, passages, extra


class AdvancedRag:
    """Advanced RAG: hybrid (sparse + dense chunk fusion via RRF) +
    cross-encoder reranking, top CARD_TOP_K -- the chat's retrieval with router and
    decomposition off, so it gets the chat's case numbers / มาตรา / repeat
    dropping / headnotes too (card_prompt). bge-reranker-v2-m3 scores every
    pooled candidate per query: ~1 s on the RunPod GPU, ~30-50 s locally on CPU."""

    DEFAULT_TOP_K = CARD_TOP_K

    def retrieve_and_build_prompt(self, question, gen_model, filters=NO_FILTERS):
        return card_prompt(question, [question], HYBRID_RERANK, filters["top_k"] or self.DEFAULT_TOP_K, filters)


advanced_rag = AdvancedRag()


DECOMPOSE_PROMPT = """คุณเป็นผู้เชี่ยวชาญด้านการค้นคว้าคำพิพากษาศาลฎีกาไทย
อ่านคำถามนี้แล้วแยกออกเป็นประเด็นย่อยที่ต้องค้นหาทีละประเด็น (อย่างน้อย 1 ไม่เกิน 4 ประเด็น)
เพื่อให้แต่ละประเด็นค้นคืนเอกสารได้ตรงประเด็นมากกว่าการค้นด้วยคำถามเดิมทั้งก้อนเดียว
ห้ามเติมข้อเท็จจริงใหม่ที่ไม่มีในคำถามเดิม ถ้าคำถามมีประเด็นเดียวอยู่แล้วให้ตอบประเด็นเดียวพอ
ถ้าคำถามระบุเลขมาตรา ชื่อกฎหมาย หรือตัวเลขอื่น ให้คงไว้ตามที่เขียนในประเด็นย่อยที่เกี่ยวข้อง ห้ามตัดทิ้งหรือแก้

คำถามเดิม: {question}

ตอบเป็น JSON เท่านั้นในรูปแบบ:
{{"sub_queries": ["...", "...", ...]}}"""

MAX_SUB_QUERIES = 4
MODULAR_FINAL_K = CARD_TOP_K  # global top-k across all sub-issues (3 up to v2.2.2)


class ModularRag:
    """'Advanced RAG + Decomposition' card (was 'Modular RAG'): LLM *decomposes* the question into sub-issues
    (distinct facets to search for, not the query_rewrite paraphrasing module),
    each sub-issue runs through the same hybrid+rerank retrieval as
    AdvancedRag independently (a lighter rerank pool each when there are
    several: chat.MULTI_QUERY_RERANK_POOL), then only the global top-5
    highest-reranked passages across every sub-issue are kept for generation
    -- the chat with the router off, case numbers / มาตรา / repeat dropping /
    headnotes included (card_prompt)."""

    def _decompose(self, question, gen_model):
        try:
            result = llm_generate_json(gen_model, DECOMPOSE_PROMPT.format(question=question), "decompose")
            from retrieval.law_citations import drop_unasked_sections
            sub_queries = [drop_unasked_sections(q, question) for q in result.get("sub_queries", []) if q and q.strip()]
            sub_queries = list(dict.fromkeys(q for q in sub_queries if q))  # alike once the made-up numbers are gone
            return sub_queries[:MAX_SUB_QUERIES] or [question]
        except Exception as e:  # noqa: BLE001 -- fall back rather than fail the whole request
            print(f"[modular-rag] decompose failed, falling back to original question: {e}")
            return [question]

    def retrieve_and_build_prompt(self, question, gen_model, filters=NO_FILTERS):
        sub_queries = self._decompose(question, gen_model)
        prompt, passages, extra = card_prompt(question, sub_queries, HYBRID_RERANK,
                                              filters["top_k"] or MODULAR_FINAL_K, filters)
        return prompt, passages, {"sub_queries": sub_queries, **extra}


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


def with_headnote(record):
    """A passage record plus its case's headnote as `short_text`, so the LLM
    sees what the whole case decided next to the chunk that matched (a chunk
    from deep in the judgment rarely says). "" when the case can't be read."""
    try:
        full = case_store.get(record["docid"]) if record.get("docid") else None
    except Exception as e:  # noqa: BLE001 -- the matched chunk alone still works
        print(f"[server] no headnote for {record.get('docid')}: {e}")
        full = None
    record["short_text"] = (full or {}).get("short_text", "")
    return record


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
        store = get_store()
        store.ping()
        report["db"] = {"ok": True, "schema": store.schema_version}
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
    report["version"] = APP_VERSION  # not a check, so it stays out of `ok`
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

# ---- HTTP layer (FastAPI) ----
# Routes are plain `def`s, so FastAPI runs each one on its worker thread pool
# and the blocking Ollama / RunPod / retrieval calls never stall the event loop.

class ApiError(Exception):
    """Answered as JSON {"error": ..., **extra} with this status -- the shape
    the page reads every failure from."""

    def __init__(self, status, error, headers=None, **extra):
        super().__init__(error)
        self.status = status
        self.headers = headers
        self.body = {"error": error, **extra}


# No /docs or /openapi.json: nothing the page needs, and less to probe on a public server.
app = FastAPI(docs_url=None, redoc_url=None, openapi_url=None)


@app.exception_handler(ApiError)
async def _api_error(request, exc):
    return JSONResponse(exc.body, status_code=exc.status, headers=exc.headers)


@app.exception_handler(StarletteHTTPException)
async def _http_error(request, exc):  # unknown path or method
    return JSONResponse({"error": "Not found" if exc.status_code == 404 else str(exc.detail)},
                        status_code=exc.status_code, headers=getattr(exc, "headers", None))


def client_ip(request):
    """The caller's IP. Behind the proxy every connection comes from
    127.0.0.1, so trust the proxy's X-Forwarded-For (its last entry is
    the address the proxy itself saw)."""
    forwarded = request.headers.get("x-forwarded-for", "") if TRUST_PROXY else ""
    if forwarded.strip():
        return forwarded.split(",")[-1].strip()
    return request.client.host if request.client else ""


class AccessLog:
    """One `[server] <ip> "GET /path HTTP/1.1" 200 -` line per request, the
    same format the old http.server printed (the journal is read that way).
    Plain ASGI rather than @app.middleware, which would buffer streamed replies."""

    def __init__(self, app):
        self.app = app

    async def __call__(self, scope, receive, send):
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return

        async def send_and_log(message):
            if message["type"] == "http.response.start":
                query = scope.get("query_string", b"").decode("latin-1")
                target = scope["path"] + ("?" + query if query else "")
                print("[server]", client_ip(Request(scope)),
                      f'"{scope["method"]} {target} HTTP/{scope["http_version"]}" {message["status"]} -')
            await send(message)

        await self.app(scope, receive, send_and_log)


app.add_middleware(AccessLog)


async def json_object(request: Request):
    """The JSON object body: 400 when it isn't one, 413 past MAX_BODY_BYTES.
    An empty body counts as {}."""
    length = request.headers.get("content-length", "")
    if length.isdigit() and int(length) > MAX_BODY_BYTES:
        raise ApiError(413, "request body too large")
    raw = bytearray()
    async for chunk in request.stream():
        raw += chunk
        if len(raw) > MAX_BODY_BYTES:
            raise ApiError(413, "request body too large")
    try:
        body = json.loads(raw or b"{}")
    except ValueError:  # JSONDecodeError, or bytes that aren't text at all
        raise ApiError(400, "Invalid JSON body") from None
    if not isinstance(body, dict):
        raise ApiError(400, "JSON body must be an object")
    return body


# ---- sessions + limits ----
def require_user(request: Request):
    """The logged-in user (from the session cookie), or a 401 -- the page
    answers it by showing the login screen."""
    user = get_store().user_for_session(request.cookies.get(SESSION_COOKIE))
    if user is None:
        raise ApiError(401, "กรุณาเข้าสู่ระบบ", login_required=True)
    return user


def session_cookie(token, max_age):
    secure = "; Secure" if SECURE_COOKIE else ""
    return {"Set-Cookie": f"{SESSION_COOKIE}={token}; Path=/; HttpOnly; SameSite=Lax; Max-Age={max_age}{secure}"}


def check_limit(limiter, key):
    ok, retry_after = limiter.allow(key)
    if not ok:
        raise ApiError(429, f"ส่งคำขอถี่เกินไป กรุณารออีก {retry_after} วินาที",
                       headers={"Retry-After": str(retry_after)})


def auth_quota(request: Request):
    check_limit(auth_limiter, client_ip(request))


def require_admin(user=Depends(require_user)):
    """require_user, for an account flagged admin (manage_users.py admin <name>)."""
    if not get_store().account_flags(user["id"])["is_admin"]:
        raise ApiError(403, "เฉพาะผู้ดูแลระบบ")
    return user


def llm_quota(user=Depends(require_user)):
    """require_user, plus the per-user cap on LLM requests."""
    check_limit(llm_limiter, user["id"])
    return user


def registration_open():
    if REGISTRATION_CLOSED:
        raise ApiError(403, "ปิดรับสมัครสมาชิกชั่วคราว กรุณาติดต่อผู้ดูแลระบบ")


# ---- NDJSON streaming ----
_STREAM_END = object()


def _next_event(events, user_id):
    token = _current_user_id.set(user_id)
    try:
        return next(events, _STREAM_END)
    finally:
        _current_user_id.reset(token)


def _close_events(events, user_id):
    token = _current_user_id.set(user_id)
    try:
        events.close()
    finally:
        _current_user_id.reset(token)


async def _ndjson_lines(events, user_id):
    """Steps the blocking event generator on the thread pool, one line per
    event. The finally closes it however the response ends -- also when the
    browser goes away mid-stream -- so its own cleanup (closing the LLM
    stream, which cancels the generation; saving a partial chat reply) runs."""
    try:
        while (event := await run_in_threadpool(_next_event, events, user_id)) is not _STREAM_END:
            yield json.dumps(event, ensure_ascii=False).encode("utf-8") + b"\n"
    finally:
        with anyio.CancelScope(shield=True):
            await run_in_threadpool(_close_events, events, user_id)


class NDJSONResponse(StreamingResponse):
    """Closes its body as soon as the response ends, not whenever it's
    garbage-collected: a send to a client that left raises out of the
    stream without closing the iterator itself."""

    media_type = "application/x-ndjson; charset=utf-8"

    async def __call__(self, scope, receive, send):
        try:
            await super().__call__(scope, receive, send)
        finally:
            with anyio.CancelScope(shield=True):
                await self.body_iterator.aclose()


def ndjson_response(events, user_id):
    return NDJSONResponse(_ndjson_lines(events, user_id), headers={"Cache-Control": "no-cache"})


# ---- static files + public routes ----
def static_file(name, media_type):
    path = ROOT / name
    if not path.exists():
        raise ApiError(404, "Not found")
    return FileResponse(path, media_type=media_type, headers={"Cache-Control": "no-cache"})


@app.get("/")
@app.get("/index.html")
def index_page():
    return static_file("index.html", "text/html; charset=utf-8")


class NoCacheStaticFiles(StaticFiles):
    """Always revalidated (ETag), so a deploy shows up without a hard refresh."""

    def file_response(self, *args, **kwargs):
        response = super().file_response(*args, **kwargs)
        response.headers["Cache-Control"] = "no-cache"
        return response


# Windows can map .js to text/plain in its registry; browsers refuse such scripts.
mimetypes.add_type("text/javascript", ".js")
app.mount("/static", NoCacheStaticFiles(directory=STATIC_DIR), name="static")


@app.get("/api/health")
def health():
    # Public, for uptime checks: 200 when db + index + LLM are all fine, else 503.
    ok, report = health_report()
    return JSONResponse({"ok": ok, **report}, status_code=200 if ok else 503)


@app.get("/api/models")
def models():
    # Public: the status lights poll it before anyone has logged in.
    try:
        return {"models": llm_models()}
    except (urllib.error.URLError, ConnectionRefusedError) as e:
        raise ApiError(502, f"Cannot reach Ollama at {OLLAMA_HOST}: {e}") from None


@app.get("/api/auth/config")
def auth_config():
    # Public: the login screen greys out sign-up when it's closed; the footer
    # shows the version (cheaper than /api/health, which asks RunPod).
    return {"registration_open": not REGISTRATION_CLOSED, "version": APP_VERSION}


# ---- accounts ----
def start_session(user):
    token = get_store().create_session(user["id"])
    retrieval_models.warmup_async()
    return JSONResponse({"user": user_payload(user)}, headers=session_cookie(token, db.SESSION_TTL_SEC))


def user_payload(user):
    """What the page learns about the account: id, username, whether it is
    an admin (the report link) and whether it agreed to the research notice."""
    flags = get_store().account_flags(user["id"])
    return dict(user, is_admin=flags["is_admin"], research_notice_version=RESEARCH_CONSENT_VERSION,
                research_consent=flags["research_consent_version"] == RESEARCH_CONSENT_VERSION)


@app.post("/api/auth/register", dependencies=[Depends(auth_quota), Depends(registration_open)])
def register(body=Depends(json_object)):
    try:
        user = get_store().create_user(body.get("username"), body.get("password"))
    except ValueError as e:
        raise ApiError(400, str(e)) from None
    return start_session(user)


@app.post("/api/auth/login", dependencies=[Depends(auth_quota)])
def login(body=Depends(json_object)):
    user = get_store().verify_user(body.get("username"), body.get("password"))
    if user is None:
        raise ApiError(401, "ชื่อผู้ใช้หรือรหัสผ่านไม่ถูกต้อง")
    return start_session(user)


@app.post("/api/auth/logout")
def logout(request: Request):
    token = request.cookies.get(SESSION_COOKIE)
    if token:
        get_store().delete_session(token)
    return JSONResponse({"ok": True}, headers=session_cookie("", 0))


@app.get("/api/auth/me")
def me(user=Depends(require_user)):
    retrieval_models.warmup_async()  # page opened with a live session
    return {"user": user_payload(user)}


@app.post("/api/warmup")
def warmup(_user=Depends(require_user)):
    # The page pings this every few minutes while someone is actively
    # using it, so the GPU worker stays warm between their questions.
    retrieval_models.warmup_async()
    return {"ok": True}


@app.get("/api/ps")
def ollama_ps(_user=Depends(require_user)):
    if LLM_BACKEND == "runpod":
        return {"models": []}  # Ollama-only view; nothing loads locally
    try:
        return ollama_request("/api/ps")
    except (urllib.error.URLError, ConnectionRefusedError) as e:
        raise ApiError(502, str(e)) from None


@app.get("/api/case/{docid:path}")
def case(docid: str, _user=Depends(require_user)):
    # docids are numeric; anything else never reaches the filesystem lookup
    if not docid.isdigit():
        raise ApiError(400, "invalid docid")
    try:
        found = case_store.get(docid)
    except Exception as e:  # noqa: BLE001 -- e.g. judgments_json/ file missing
        traceback.print_exc()
        raise ApiError(500, f"Failed to load case {docid}: {e}") from None
    if found is None:
        raise ApiError(404, f"case {docid} not found")
    return found


# ---- comparison history ----
def parse_run(raw):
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


@app.get("/api/history")
def history_list(user=Depends(require_user)):
    return {"runs": get_store().list_compare_runs(user["id"])}


@app.post("/api/history")
def history_add(user=Depends(require_user), body=Depends(json_object)):
    try:
        run, ts = parse_run(body)
    except ValueError as e:
        raise ApiError(400, str(e)) from None
    return {"id": get_store().add_compare_run(user["id"], run, ts=ts)}


@app.post("/api/history/import")
def history_import(user=Depends(require_user), body=Depends(json_object)):
    """Moves runs saved in the browser (before accounts existed) into this
    account. All-or-nothing: one bad entry rejects the batch."""
    raw_runs = body.get("runs")
    if not isinstance(raw_runs, list):
        raise ApiError(400, "runs must be a list")
    try:
        parsed = [parse_run(r) for r in raw_runs]
    except ValueError as e:
        raise ApiError(400, str(e)) from None
    store = get_store()
    for run, ts in parsed:
        store.add_compare_run(user["id"], run, ts=ts)
    return {"imported": len(parsed)}


@app.delete("/api/history")
def history_clear(user=Depends(require_user)):
    get_store().clear_compare_runs(user["id"])
    return {"ok": True}


@app.delete("/api/history/{run_id:int}")
def history_delete(run_id: int, user=Depends(require_user)):
    if not get_store().delete_compare_run(user["id"], run_id):
        raise ApiError(404, "not found")
    return {"ok": True}


# ---- research ratings: a 0-5 score per card of a comparison run ----
# Bump a version when its text changes: accounts are asked to agree again.
# The notice and the rubric are shown by the page (static/js/i18n.js
# research.*); the version is stored with each consent and each rating.
RESEARCH_CONSENT_VERSION = "1"
RATING_RUBRIC_VERSION = "1"


@app.post("/api/research/consent")
def research_consent(user=Depends(require_user), body=Depends(json_object)):
    if body.get("version") != RESEARCH_CONSENT_VERSION:
        raise ApiError(409, "ข้อความแจ้งการเก็บข้อมูลเปลี่ยนแล้ว กรุณาโหลดหน้าใหม่")
    get_store().record_research_consent(user["id"], RESEARCH_CONSENT_VERSION)
    return {"user": user_payload(user)}


@app.post("/api/history/{run_id:int}/rating")
def history_rate(run_id: int, user=Depends(require_user), body=Depends(json_object)):
    """Saves the scores of all four cards at once; a run is rated once and
    the rating can't be changed (it keeps its own copy of the run)."""
    if get_store().account_flags(user["id"])["research_consent_version"] != RESEARCH_CONSENT_VERSION:
        raise ApiError(403, "ต้องยินยอมให้เก็บข้อมูลเพื่อการวิจัยก่อนให้คะแนน", consent_required=True)
    try:
        rating = get_store().add_rating(user["id"], run_id, body.get("scores"), RATING_RUBRIC_VERSION)
    except LookupError:
        raise ApiError(404, "not found") from None
    except db.AlreadyRated as e:
        raise ApiError(409, str(e)) from None
    except ValueError as e:
        raise ApiError(400, str(e)) from None
    return {"rating": rating}


# ---- admin: the research report (admin.html) ----
@app.get("/admin")
def admin_page():
    return static_file("admin.html", "text/html; charset=utf-8")


def _rating_filters(date_from, date_to, model):
    """?from=YYYY-MM-DD&to=YYYY-MM-DD (to inclusive, server's local days) & model."""
    def day(value, name, end=False):
        if not value:
            return None
        try:
            t = time.mktime(time.strptime(value, "%Y-%m-%d"))
        except ValueError:
            raise ApiError(400, f"{name} must be YYYY-MM-DD") from None
        return t + 86400 if end else t
    return {"since": day(date_from, "from"), "until": day(date_to, "to", end=True), "model": model or None}


@app.get("/api/admin/ratings")
def admin_ratings(_admin=Depends(require_admin), date_from: str = Query("", alias="from"),
                  date_to: str = Query("", alias="to"), model: str = ""):
    import research_stats
    store = get_store()
    ratings = store.list_ratings(**_rating_filters(date_from, date_to, model))
    return {"keys": list(db.RATING_KEYS), "rubric_version": RATING_RUBRIC_VERSION,
            "summary": research_stats.summarize(ratings, db.RATING_KEYS),
            "models": sorted({r["model"] for r in store.list_ratings()}),
            "raters": sorted({r["username"] or "-" for r in ratings}),
            "ratings": ratings}


@app.get("/api/admin/ratings/{rating_id:int}")
def admin_rating(rating_id: int, _admin=Depends(require_admin)):
    rating = get_store().get_rating(rating_id)
    if rating is None:
        raise ApiError(404, "not found")
    return {"rating": rating}


@app.get("/api/admin/export")
def admin_export(_admin=Depends(require_admin), fmt: str = Query("csv", alias="format"),
                 date_from: str = Query("", alias="from"), date_to: str = Query("", alias="to"), model: str = ""):
    """csv: one row per rated run (scores, question, rater, time) with a BOM
    so Excel reads the Thai; json: everything, including the saved answers."""
    filters = _rating_filters(date_from, date_to, model)
    stamp = time.strftime("%Y%m%d-%H%M%S")
    if fmt == "json":
        ratings = get_store().list_ratings(with_results=True, **filters)
        return JSONResponse({"keys": list(db.RATING_KEYS), "ratings": ratings},
                            headers={"Content-Disposition": f'attachment; filename="ratings-{stamp}.json"'})
    if fmt != "csv":
        raise ApiError(400, "format must be csv or json")
    buf = io.StringIO()
    out = csv.writer(buf)
    out.writerow(["rating_id", "rated_at", "rater", "model", "rubric_version", "question", "year_from", "year_to",
                  "top_k", *(f"score_{k}" for k in db.RATING_KEYS)])
    for r in get_store().list_ratings(**filters):
        f = r["filters"] or {}
        out.writerow([r["id"], time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(r["created_at"])),
                      r["username"] or "", r["model"], r["rubric_version"], r["prompt"], f.get("year_from") or "",
                      f.get("year_to") or "", f.get("top_k") or "", *(r["scores"][k] for k in db.RATING_KEYS)])
    return Response("﻿" + buf.getvalue(), media_type="text/csv; charset=utf-8",
                    headers={"Content-Disposition": f'attachment; filename="ratings-{stamp}.csv"'})


@app.get("/api/admin/usage")
def admin_usage(_admin=Depends(require_admin), days: str = "30"):
    # parsed by hand: a FastAPI validation error wouldn't have the {"error"} shape
    if not days.isdigit() or not 1 <= int(days) <= 3650:
        raise ApiError(400, "days must be 1-3650")
    return {"days": int(days), "usage": get_store().usage_summary(since=time.time() - int(days) * 86400)}


# ---- chats ----
@app.get("/api/chats")
def chats_list(user=Depends(require_user)):
    return {"chats": get_store().list_chats(user["id"])}


@app.post("/api/chats")
def chat_create(user=Depends(require_user), body=Depends(json_object)):
    settings = body.get("settings")
    if settings is not None and not isinstance(settings, dict):
        raise ApiError(400, "settings must be an object")
    return {"chat": get_store().create_chat(user["id"], chat_mod.NEW_CHAT_TITLE, settings)}


@app.get("/api/chats/{chat_id:int}")
def chat_get(chat_id: int, user=Depends(require_user)):
    found = get_store().get_chat(user["id"], chat_id)
    if found is None:
        raise ApiError(404, "chat not found")
    return {"chat": found}


@app.patch("/api/chats/{chat_id:int}")
def chat_update(chat_id: int, user=Depends(require_user), body=Depends(json_object)):
    title = body.get("title")
    if title is not None and (not isinstance(title, str) or not title.strip()):
        raise ApiError(400, "title must be a non-empty string")
    settings = body.get("settings")
    if settings is not None and not isinstance(settings, dict):
        raise ApiError(400, "settings must be an object")
    if not get_store().update_chat(user["id"], chat_id, title=title.strip() if title else None, settings=settings):
        raise ApiError(404, "chat not found")
    return {"ok": True}


@app.delete("/api/chats/{chat_id:int}")
def chat_delete(chat_id: int, user=Depends(require_user)):
    if not get_store().delete_chat(user["id"], chat_id):
        raise ApiError(404, "not found")
    return {"ok": True}


@app.post("/api/chats/{chat_id:int}/messages")
def chat_message(chat_id: int, user=Depends(llm_quota), body=Depends(json_object)):
    _current_user_id.set(user["id"])
    store = get_store()
    chat = store.get_chat(user["id"], chat_id)
    if chat is None:
        raise ApiError(404, "chat not found")
    content = body.get("content").strip() if isinstance(body.get("content"), str) else ""
    model = body.get("model").strip() if isinstance(body.get("model"), str) else ""
    if not content or not model:
        raise ApiError(400, "model and content are required")
    try:
        filters = parse_filters(body.get("filters"))
        modules = chat_mod.parse_modules(body.get("modules"))
    except ValueError as e:
        raise ApiError(400, str(e)) from None

    history = chat["messages"]
    title = None
    if not history and chat["title"] == chat_mod.NEW_CHAT_TITLE:
        title = chat_mod.title_from(content)
    store.update_chat(user["id"], chat_id, title=title,
                      settings={"model": model, "modules": modules, "filters": filters})
    user_msg = store.add_message(chat_id, "user", content)
    return ndjson_response(chat_reply_events(chat_id, content, model, modules, filters, history, user_msg, title),
                           user["id"])


def chat_reply_events(chat_id, content, model, modules, filters, history, user_msg, title):
    """NDJSON events: user_message, route, retrieval (when it searched),
    token..., then done with the saved assistant message -- or error.
    Whatever happens, the (possibly partial) reply is saved so the chat
    stays whole; a browser that leaves mid-reply closes this generator,
    which saves what was written so far as stopped."""
    meta = {"model": model, "modules": modules, "filters": filters}
    parts = []
    t0 = time.time()
    try:
        yield {"type": "user_message", "message": user_msg, "title": title}

        decision = chat_mod.route(content, history, model,
                                  lambda m, p: llm_generate_json(m, p, "chat_router"),
                                  enabled=modules["router"])
        from retrieval.case_numbers import parse_case_numbers
        numbers = parse_case_numbers(content)
        decision = chat_mod.search_named_cases(decision, content, numbers, history)
        meta["route"] = decision
        meta["route_elapsed_sec"] = round(time.time() - t0, 2)
        yield {"type": "route", **decision, "elapsed_sec": meta["route_elapsed_sec"]}

        if decision["need_retrieval"]:
            t1 = time.time()
            queries = [decision["query"]]
            if modules["decompose"]:
                queries = modular_rag._decompose(decision["query"], model)
                meta["sub_queries"] = queries
            citations = chat_mod.cited_sections(content, history)
            if citations:
                meta["citations"] = citations
                from retrieval.law_citations import parse_citations
                searched = chat_mod.mention_citations(queries, parse_citations(content))
                if searched != queries:
                    meta["search_queries"] = queries = searched
            passages, missing = find_cases(queries, modules, filters["top_k"] or chat_mod.DEFAULT_TOP_K, filters,
                                           citations=citations, numbers=numbers)
            if missing:
                meta["missing_cases"] = missing
            meta["passages"] = passages
            meta["retrieved"] = display_sources(passages)
            meta["retrieval_elapsed_sec"] = round(time.time() - t1, 2)
            yield {"type": "retrieval", "retrieved": meta["retrieved"], "sub_queries": meta.get("sub_queries"),
                   "retrieval_elapsed_sec": meta["retrieval_elapsed_sec"]}
            prompt = chat_mod.build_prompt(content, history, passages, searched=True,
                                           missing_cases=meta.get("missing_cases"))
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
                    yield {"type": "token", "text": payload}
                else:
                    meta.update({k: payload[k] for k in ("elapsed_sec", "tokens_per_sec", "eval_count")})
                    meta["cut_off"] = mark_cut_off(payload)["cut_off"]
    except GeneratorExit:
        print("[server] chat client disconnected; reply saved as stopped")
        meta.update(stopped=True, error="หยุดการสร้างคำตอบแล้ว", total_elapsed_sec=round(time.time() - t0, 2))
        get_store().add_message(chat_id, "assistant", "".join(parts), meta)
        raise
    except urllib.error.HTTPError as e:
        meta["error"] = f"Ollama returned {e.code}: {e.read().decode('utf-8', 'ignore')}"
    except (urllib.error.URLError, ConnectionRefusedError, RemoteModelError) as e:
        meta["error"] = llm_unreachable_message(e)
    except Exception as e:  # noqa: BLE001 -- the 200 is already sent, report in-band
        traceback.print_exc()
        meta["error"] = str(e)

    meta["total_elapsed_sec"] = round(time.time() - t0, 2)
    saved = get_store().add_message(chat_id, "assistant", "".join(parts), meta)
    if meta.get("error"):
        yield {"type": "error", "error": meta["error"], "message": saved}
    else:
        yield {"type": "done", "message": saved}


# ---- case files: uploaded documents (cases.py) ----
# Uploads wait here only until their text is out; the job deletes them.
UPLOAD_DIR = ROOT / "data" / "uploads"
NEW_CASE_TITLE = "สำนวนใหม่"
MAX_DOCS_PER_CASE = 50
CASE_SEARCH_POOL = 30  # fused candidates the reranker sees
CASE_SEARCH_K = 8

_ocr = None
_document_jobs = None
_case_lock = threading.Lock()


def get_ocr():
    """RemoteOCR on the OCR endpoint (RAG_OCR_ENDPOINT), or None when there is none."""
    global _ocr
    import config as cfg  # rag_pipeline/config.py
    if not cfg.OCR_ENDPOINT:
        return None
    if _ocr is None:
        from retrieval.remote_models import RemoteOCR, RunPodClient
        _ocr = RemoteOCR(RunPodClient(cfg.OCR_ENDPOINT, cfg.RUNPOD_API_KEY, timeout=cfg.OCR_ENDPOINT_TIMEOUT),
                         cfg.OCR_MODEL)
    return _ocr


def encode_passages(texts, on_done=None):
    """[(dense (dim,) float32, sparse dict)] with the judgments' encoder --
    on the GPU endpoint when there is one, else the local models."""
    retrieval_models.ensure_loaded()
    retrieval_models.raise_if_failed()
    if retrieval_models.remote:
        return retrieval_models.remote_encoder.encode_many(texts, on_done=on_done)
    from retrieval.sparse import QUERY_MAX_TOKENS  # the length the endpoint encodes at too
    out = []
    for i in range(0, len(texts), 16):
        sparse, dense = retrieval_models.sparse.encoder.encode(texts[i:i + 16], QUERY_MAX_TOKENS)
        out.extend(zip(dense, sparse))
        if on_done:
            on_done(len(out))
    return out


def document_jobs():
    global _document_jobs
    if _document_jobs is None:
        with _case_lock:
            if _document_jobs is None:
                _document_jobs = cases_mod.DocumentJobs(get_store, encode_passages, get_ocr)
    return _document_jobs


def search_case(user_id, case_id, query, k=CASE_SEARCH_K):
    """The case's best chunks for a query: hybrid (dense + sparse, RRF), then
    the cross-encoder reranks the pool -- the same models as the judgments.
    [{document_id, filename, page, text, score}], best first."""
    from retrieval.case_files import search_chunks
    chunks = get_store().case_chunks(user_id, case_id)
    if not chunks:
        return []
    (dense, sparse), = encode_passages([query])
    pool = [c for c, _ in search_chunks(chunks, dense, sparse, k=CASE_SEARCH_POOL)]
    scores = retrieval_models.reranker.score(query, [c["text"] for c in pool])
    ranked = sorted(zip(pool, scores), key=lambda x: -float(x[1]))[:k]
    return [{"document_id": c["document_id"], "filename": c["filename"], "page": c["page"], "seq": c["seq"],
             "text": c["text"], "score": round(float(s), 4)} for c, s in ranked]


def own_case(user, case_id):
    found = get_store().get_case(user["id"], case_id)
    if found is None:
        raise ApiError(404, "case not found")
    return found


def upload_size_ok(request: Request):
    """Rejects an oversized upload by its Content-Length before the body is read."""
    length = request.headers.get("content-length", "")
    if length.isdigit() and int(length) > cases_mod.MAX_UPLOAD_BYTES + 64 * 1024:
        raise ApiError(413, f"ไฟล์ใหญ่เกิน {cases_mod.MAX_UPLOAD_BYTES // (1024 * 1024)} MB")


@app.get("/api/cases")
def cases_list(user=Depends(require_user)):
    return {"cases": get_store().list_cases(user["id"]), "ocr": get_ocr() is not None,
            "max_upload_mb": cases_mod.MAX_UPLOAD_BYTES // (1024 * 1024)}


@app.post("/api/cases")
def case_create(user=Depends(require_user), body=Depends(json_object)):
    title = body.get("title")
    if title is not None and (not isinstance(title, str) or not title.strip()):
        raise ApiError(400, "title must be a non-empty string")
    return {"case": get_store().create_case(user["id"], title.strip() if title else NEW_CASE_TITLE)}


@app.get("/api/cases/{case_id:int}")
def case_get(case_id: int, user=Depends(require_user)):
    return {"case": own_case(user, case_id), "analysis": get_store().get_case_analysis(user["id"], case_id)}


@app.patch("/api/cases/{case_id:int}")
def case_rename(case_id: int, user=Depends(require_user), body=Depends(json_object)):
    title = body.get("title")
    if not isinstance(title, str) or not title.strip():
        raise ApiError(400, "title must be a non-empty string")
    if not get_store().rename_case(user["id"], case_id, title.strip()):
        raise ApiError(404, "case not found")
    return {"ok": True}


@app.delete("/api/cases/{case_id:int}")
def case_delete(case_id: int, user=Depends(require_user)):
    if not get_store().delete_case(user["id"], case_id):
        raise ApiError(404, "not found")
    return {"ok": True}


@app.post("/api/cases/{case_id:int}/documents", dependencies=[Depends(upload_size_ok)])
def case_upload(case_id: int, user=Depends(llm_quota), file: UploadFile = File(...), force_ocr: bool = Form(False)):
    found = own_case(user, case_id)
    if len(found["documents"]) >= MAX_DOCS_PER_CASE:
        raise ApiError(400, f"สำนวนหนึ่งมีเอกสารได้ไม่เกิน {MAX_DOCS_PER_CASE} ไฟล์")
    name = Path(file.filename or "").name.strip()[:200] or "document"
    head = file.file.read(8)
    try:
        kind = cases_mod.detect_kind(name, head)
    except ValueError as e:
        raise ApiError(400, str(e)) from None
    UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
    tmp = UPLOAD_DIR / f"upload-{os.urandom(8).hex()}"  # never a user-chosen name or path
    size = len(head)
    try:
        with open(tmp, "wb") as out:
            out.write(head)
            while chunk := file.file.read(1024 * 1024):
                size += len(chunk)
                if size > cases_mod.MAX_UPLOAD_BYTES:
                    raise ApiError(413, f"ไฟล์ใหญ่เกิน {cases_mod.MAX_UPLOAD_BYTES // (1024 * 1024)} MB")
                out.write(chunk)
        if size == 0:
            raise ApiError(400, "ไฟล์ว่างเปล่า")
        doc = get_store().add_document(case_id, name, kind, size)
    except BaseException:
        tmp.unlink(missing_ok=True)
        raise
    document_jobs().submit(doc["id"], case_id, str(tmp), kind, force_ocr=force_ocr)
    return {"document": doc}


@app.delete("/api/cases/{case_id:int}/documents/{doc_id:int}")
def case_document_delete(case_id: int, doc_id: int, user=Depends(require_user)):
    if not get_store().delete_document(user["id"], case_id, doc_id):
        raise ApiError(404, "not found")
    return {"ok": True}


@app.post("/api/cases/{case_id:int}/search")
def case_search(case_id: int, user=Depends(llm_quota), body=Depends(json_object)):
    own_case(user, case_id)
    query = body.get("query").strip() if isinstance(body.get("query"), str) else ""
    if not query:
        raise ApiError(400, "query is required")
    try:
        return {"results": search_case(user["id"], case_id, query)}
    except (RemoteModelError, RuntimeError) as e:
        raise ApiError(502, str(e)) from None


# ---- a case file compared with Supreme Court precedents (rag_pipeline generation/case_analysis.py) ----
CASE_ANALYSIS_TOP_K = 5
CASE_ANALYSIS_MODULES = {"router": False, "decompose": False, "hybrid": True, "rerank": True}  # Advanced RAG's search


@app.post("/api/cases/{case_id:int}/analyze")
def case_analyze(case_id: int, user=Depends(llm_quota), body=Depends(json_object)):
    _current_user_id.set(user["id"])
    found = own_case(user, case_id)
    model = body.get("model").strip() if isinstance(body.get("model"), str) else ""
    if not model:
        raise ApiError(400, "model is required")
    try:
        filters = parse_filters(body.get("filters"))
    except ValueError as e:
        raise ApiError(400, str(e)) from None
    if any(d["status"] not in db.DOC_DONE_STATES for d in found["documents"]):
        raise ApiError(409, "ยังอ่านเอกสารในสำนวนไม่เสร็จ รอให้ทุกไฟล์พร้อมก่อน")
    chunks = get_store().case_texts(user["id"], case_id)
    if not chunks:
        raise ApiError(400, "สำนวนนี้ยังไม่มีเอกสารที่อ่านข้อความได้")
    return ndjson_response(case_analysis_events(user["id"], case_id, chunks, model, filters), user["id"])


def precedent_record(p):
    """A pooled search result as the analysis keeps it: the chat's passage
    fields, the search query that found it, and the case's headnote."""
    record = with_headnote(chat_mod.passage_record(p))
    record["query"] = p.get("query", "")
    return record


def _summarize_in_background(texts, llm_json):
    """Runs the map-reduce summary on its own thread so its progress can be
    streamed: yields ("progress", done, total) ... then ("summary", dict),
    or raises what the summary raised."""
    from generation.case_analysis import summarize
    events = queue.Queue()

    def work():
        try:
            events.put(("summary", summarize(texts, llm_json, on_progress=lambda d, n: events.put(("progress", d, n)))))
        except BaseException as e:  # noqa: BLE001 -- handed to the stream
            events.put(("error", e))

    threading.Thread(target=contextvars.copy_context().run, args=(work,), daemon=True).start()
    while True:
        item = events.get()
        if item[0] == "error":
            raise item[1]
        yield item
        if item[0] == "summary":
            return


def case_analysis_events(user_id, case_id, chunks, model, filters):
    """NDJSON events: stage (summarize, with the map calls' progress), summary,
    stage (search), retrieval, stage (compare), token..., then done with the
    saved analysis -- or error. Once there is a summary the analysis is saved
    however it ends (also stopped mid-way, like a chat reply), replacing the
    case's previous one; failing before that leaves the previous one alone."""
    from generation import case_analysis as ca
    texts, truncated = ca.batches(chunks)
    meta = {"model": model, "filters": filters, "documents": sorted({c["document_id"] for c in chunks}),
            "truncated": truncated, "parts": len(texts)}

    def llm_json(prompt, max_tokens, source):  # map calls run on pool threads: carry the user along
        token = _current_user_id.set(user_id)
        try:
            return llm_generate_json(model, prompt, source, max_tokens=max_tokens)
        finally:
            _current_user_id.reset(token)

    parts = []
    t0 = time.time()
    try:
        yield {"type": "stage", "stage": "summarize", "done": 0, "total": len(texts), "truncated": truncated}
        for item in _summarize_in_background(texts, llm_json):
            if item[0] == "progress":
                yield {"type": "stage", "stage": "summarize", "done": item[1], "total": item[2], "truncated": truncated}
            else:
                meta["summary"] = item[1]
        meta["summary_elapsed_sec"] = round(time.time() - t0, 2)
        yield {"type": "summary", "summary": meta["summary"], "elapsed_sec": meta["summary_elapsed_sec"]}

        yield {"type": "stage", "stage": "search"}
        t1 = time.time()
        meta["queries"] = ca.search_queries(meta["summary"])
        top_k = filters["top_k"] or CASE_ANALYSIS_TOP_K
        found = ca.interleave([chat_mod.retrieve([q], CASE_ANALYSIS_MODULES, top_k, year_range_of(filters),
                                                 retrieval_models) for q in meta["queries"]], top_k)
        passages = [precedent_record(p) for p in found]
        query_of = {p["docid"]: p["query"] for p in passages}
        meta["retrieved"] = [dict(r, query=query_of.get(r["docid"], "")) for r in display_sources(passages)]
        meta["retrieval_elapsed_sec"] = round(time.time() - t1, 2)
        yield {"type": "retrieval", "queries": meta["queries"], "retrieved": meta["retrieved"],
               "retrieval_elapsed_sec": meta["retrieval_elapsed_sec"]}

        if passages:
            yield {"type": "stage", "stage": "compare"}
            precedents_prompt, outlook_prompt = ca.build_compare_prompts(meta["summary"], passages)
            meta.update(elapsed_sec=0.0, eval_count=0, cut_off=False)
            for step, source in ((0, "case_compare"), (1, "case_outlook")):
                if step == 1:
                    comparison = "".join(parts)
                    parts.append("\n\n")
                    yield {"type": "token", "text": "\n\n"}
                    prompt = outlook_prompt(comparison)
                else:
                    prompt = precedents_prompt
                resp, t_gen = llm_open_stream(model, prompt, max_tokens=ca.COMPARE_MAX_TOKENS)
                with resp:
                    for kind, payload in iter_llm_stream(resp, model, t_gen, source):
                        if kind == "token":
                            parts.append(payload)
                            yield {"type": "token", "text": payload}
                        else:
                            meta["elapsed_sec"] = round(meta["elapsed_sec"] + (payload.get("elapsed_sec") or 0), 2)
                            meta["eval_count"] += payload.get("eval_count") or 0
                            meta["tokens_per_sec"] = payload.get("tokens_per_sec")
                            # ran out of room mid-answer
                            meta["cut_off"] |= (payload.get("eval_count") or 0) >= ca.COMPARE_MAX_TOKENS
        else:
            parts.append("ไม่พบคำพิพากษาศาลฎีกาที่ใกล้เคียงกับสำนวนนี้"
                         + (" ในช่วงปีที่เลือก" if year_range_of(filters) else ""))
    except GeneratorExit:
        if "summary" in meta:
            meta.update(stopped=True, error="หยุดการวิเคราะห์แล้ว", total_elapsed_sec=round(time.time() - t0, 2))
            get_store().save_case_analysis(case_id, "".join(parts), meta)
        print("[server] case analysis client disconnected")
        raise
    except urllib.error.HTTPError as e:
        meta["error"] = f"Ollama returned {e.code}: {e.read().decode('utf-8', 'ignore')}"
    except (urllib.error.URLError, ConnectionRefusedError, RemoteModelError) as e:
        meta["error"] = llm_unreachable_message(e)
    except Exception as e:  # noqa: BLE001 -- the 200 is already sent, report in-band
        traceback.print_exc()
        meta["error"] = str(e)

    meta["total_elapsed_sec"] = round(time.time() - t0, 2)
    if "summary" not in meta:
        yield {"type": "error", "error": meta["error"], "analysis": None}
        return
    get_store().save_case_analysis(case_id, "".join(parts), meta)
    saved = get_store().get_case_analysis(user_id, case_id)
    if meta.get("error"):
        yield {"type": "error", "error": meta["error"], "analysis": saved}
    else:
        yield {"type": "done", "analysis": saved}


# ---- the four comparison cards ----
def generate_args(body):
    """(model, prompt, stream, filters) from a card's POST body, or a 400."""
    model = body.get("model").strip() if isinstance(body.get("model"), str) else ""
    prompt = body.get("prompt").strip() if isinstance(body.get("prompt"), str) else ""
    if not model or not prompt:
        raise ApiError(400, "model and prompt are required")
    try:
        filters = parse_filters(body.get("filters"))
    except ValueError as e:
        raise ApiError(400, str(e)) from None
    return model, prompt, bool(body.get("stream")), filters


@app.post("/api/generate")
def generate_nonrag(user=Depends(llm_quota), body=Depends(json_object)):
    _current_user_id.set(user["id"])
    model, prompt, stream, _filters = generate_args(body)  # filters only steer retrieval
    return generate(model, prompt, stream, {"pipeline": CARD_PIPELINE_VERSION}, "compare_nonrag", user["id"])


@app.post("/api/generate_naive")
def generate_naive(user=Depends(llm_quota), body=Depends(json_object)):
    return generate_rag(naive_rag, "Naive RAG", "compare_naive", user, body)


@app.post("/api/generate_advanced")
def generate_advanced(user=Depends(llm_quota), body=Depends(json_object)):
    return generate_rag(advanced_rag, "Advanced RAG", "compare_advanced", user, body)


@app.post("/api/generate_modular")
def generate_modular(user=Depends(llm_quota), body=Depends(json_object)):
    # shown as "Advanced RAG + Decomposition" since v2.2.2 (it was called Modular RAG);
    # the key, endpoint and llm_usage source keep the old name
    return generate_rag(modular_rag, "Advanced RAG + Decomposition", "compare_modular", user, body)


def generate_rag(rag, label, source, user, body):
    _current_user_id.set(user["id"])
    model, question, stream, filters = generate_args(body)
    try:
        t0 = time.time()
        prompt, passages, extra = rag.retrieve_and_build_prompt(question, model, filters)
        retrieval_elapsed = time.time() - t0
    except Exception as e:  # noqa: BLE001
        raise ApiError(502, str(e)) from None

    meta = {"retrieval_elapsed_sec": round(retrieval_elapsed, 2), "retrieved": display_sources(passages), "label": label,
            "filters": filters, "pipeline": CARD_PIPELINE_VERSION}
    meta.update(extra)
    return generate(model, prompt, stream, meta, source, user["id"])


def generate(model, prompt, stream, meta, source, user_id):
    """One JSON object, or (stream=True) NDJSON events -- meta, token...,
    done -- where `done` has the same shape as the one-shot response.
    Failing to reach the LLM is still a plain 502 JSON error in both modes,
    since it happens before streaming starts."""
    try:
        if stream:
            resp, t0 = llm_open_stream(model, prompt)
        else:
            gen = llm_generate(model, prompt, source)
    except urllib.error.HTTPError as e:
        raise ApiError(502, f"Ollama returned {e.code}: {e.read().decode('utf-8', 'ignore')}") from None
    except (urllib.error.URLError, ConnectionRefusedError, RemoteModelError) as e:
        raise ApiError(502, llm_unreachable_message(e)) from None

    if not stream:
        mark_cut_off(gen).update(meta)
        return gen
    return ndjson_response(generation_events(resp, model, t0, meta, source), user_id)


def generation_events(resp, model, t0, meta, source):
    """Closing this generator (the browser hit Stop / closed the tab) leaves
    `with resp`, which closes the LLM connection and cancels the generation."""
    try:
        with resp:
            yield {"type": "meta", **meta}
            for kind, payload in iter_llm_stream(resp, model, t0, source):
                if kind == "token":
                    yield {"type": "token", "text": payload}
                else:
                    mark_cut_off(payload).update(meta)
                    yield {"type": "done", **payload}
    except GeneratorExit:
        print("[server] client disconnected mid-stream; generation cancelled")
        raise
    except Exception as e:  # noqa: BLE001 -- the 200 is already sent, report in-band
        traceback.print_exc()
        yield {"type": "error", "error": str(e)}


def main():
    import uvicorn

    if retrieval_models.remote:
        # Index-only loading (no models) -- do it now so the first search doesn't wait.
        threading.Thread(target=retrieval_models.ensure_loaded, daemon=True).start()
    # Uploads a restart interrupted can't resume: their temporary files go, their rows say so.
    interrupted = get_store().fail_unfinished_documents(cases_mod.INTERRUPTED)
    for leftover in UPLOAD_DIR.glob("upload-*") if UPLOAD_DIR.is_dir() else ():
        leftover.unlink(missing_ok=True)
    if interrupted:
        print(f"[cases] {interrupted} upload(s) interrupted by the restart marked as failed")
    print(f"Serving {ROOT / 'index.html'} at http://{HOST}:{PORT}/")
    if LLM_BACKEND == "runpod":
        print(f"LLM: {REMOTE_LLM_MODEL} on the RunPod worker (RAG_LLM_BACKEND=runpod)")
    else:
        print(f"Proxying Ollama at {OLLAMA_HOST}, num_ctx={NUM_CTX} (make sure `ollama serve` is running)")
    # AccessLog replaces uvicorn's own log; client_ip() handles X-Forwarded-For (RAG_TRUST_PROXY).
    uvicorn.run(app, host=HOST, port=PORT, access_log=False, proxy_headers=False, server_header=False)


if __name__ == "__main__":
    main()

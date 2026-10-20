"""
RunPod Serverless worker: the query encoder (bge-m3-nitibench, dense + sparse
heads), the cross-encoder reranker and (when LLM_MODEL is set, see llm.py) the
generation LLM on one GPU, for a webapp whose index stays on a CPU server
(rag_pipeline/src/retrieval/remote_models.py is the client; set
RAG_MODEL_ENDPOINT there). One worker for all of it = one cold start.

Ops (job["input"]); every op streams its output as a list of pieces:
    {"op": "warmup"}                                  -> [{"ok": true, "llm": model id | null}]
    {"op": "encode", "query": str}                    -> [{"dense": [1024 floats], "sparse": {token_id: weight}}]
    {"op": "rerank", "query": str, "texts": [str]}    -> [{"scores": [float, ...]}]
    {"op": "generate", "prompt": str, "max_tokens"?, "temperature"?, "json"?, "stream"?}
        -> [{"text": piece}, ..., {"done": true, "prompt_tokens", "completion_tokens", "elapsed_sec", ...}]
           (read live from /stream/<job id>; with stream=false the text comes as one piece)
Bad input comes back as [{"error": "..."}].

The models are the same classes the in-process path uses (SentenceTransformer
+ SparseEncoder sharing its backbone + CrossEncoder), so remote and local
retrieval give the same results.

Run on RunPod:  python -u handler.py      (see Dockerfile)
Test locally:   python handler.py --rp_serve_api --rp_api_port 8100
                (the runpod SDK's local /runsync + /status server)
"""
import asyncio
import os
import sys
import threading

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, ".."))         # rag_pipeline root, for config
sys.path.insert(0, os.path.join(HERE, "..", "src"))  # for retrieval.*
import config  # noqa: E402

sys.path.insert(0, config.EMBEDDING_INDEX_SRC)
from models_config import get_model_config  # noqa: E402
from retrieval.sparse import QUERY_MAX_TOKENS, SparseEncoder  # noqa: E402
from llm import LLM, parse_generate_input  # noqa: E402

MAX_QUERY_CHARS = 4000
MAX_RERANK_TEXTS = 200
# Jobs one worker runs at once: vLLM batches concurrent generations, and the
# encode/rerank calls of other users slot in between.
MAX_CONCURRENT_JOBS = int(os.environ.get("WORKER_MAX_CONCURRENCY", "8"))

_llm = LLM(os.environ["LLM_MODEL"]) if os.environ.get("LLM_MODEL") else None


class Models:
    def __init__(self):
        import torch
        from sentence_transformers import CrossEncoder, SentenceTransformer

        device = os.environ.get("WORKER_DEVICE") or ("cuda" if torch.cuda.is_available() else "cpu")
        hf_name = get_model_config(config.DENSE_MODEL_KEY)["hf_name"]
        print(f"[worker] loading {hf_name} + {config.RERANKER_MODEL} on {device}", flush=True)
        self.dense = SentenceTransformer(hf_name, device=device)
        self.sparse = SparseEncoder(hf_name, device, tokenizer=self.dense.tokenizer,
                                    backbone=self.dense[0].auto_model)
        self.reranker = CrossEncoder(config.RERANKER_MODEL, device=device)

    def encode(self, query):
        dense = self.dense.encode([query], normalize_embeddings=True, convert_to_numpy=True)[0]
        sparse = self.sparse.encode([query], QUERY_MAX_TOKENS)[0][0]
        return {"dense": [float(x) for x in dense], "sparse": {str(t): w for t, w in sparse.items()}}

    def rerank(self, query, texts):
        return {"scores": [float(s) for s in self.reranker.predict([[query, t] for t in texts])]}


_models = None
_models_lock = threading.Lock()


def get_models():
    global _models
    if _models is None:
        with _models_lock:
            if _models is None:
                _models = Models()
    return _models


def _query(inp):
    q = inp.get("query")
    if not isinstance(q, str) or not q.strip():
        raise ValueError("query must be a non-empty string")
    if len(q) > MAX_QUERY_CHARS:
        raise ValueError(f"query longer than {MAX_QUERY_CHARS} characters")
    return q


def handle(job, models=None):
    inp = job.get("input") or {}
    op = inp.get("op")
    try:
        if op == "warmup":
            (models or get_models())
            return {"ok": True}
        if op == "encode":
            return (models or get_models()).encode(_query(inp))
        if op == "rerank":
            query, texts = _query(inp), inp.get("texts")
            if not isinstance(texts, list) or not all(isinstance(t, str) for t in texts):
                raise ValueError("texts must be a list of strings")
            if len(texts) > MAX_RERANK_TEXTS:
                raise ValueError(f"at most {MAX_RERANK_TEXTS} texts per rerank")
            return (models or get_models()).rerank(query, texts)
        raise ValueError(f"unknown op {op!r}")
    except ValueError as e:
        return {"error": str(e)}


async def job_handler(job):
    """The runpod entry point (an async generator, so generate can stream).
    encode/rerank run in a thread to keep the event loop free for vLLM."""
    inp = job.get("input") or {}
    op = inp.get("op")
    if op == "generate":
        if _llm is None:
            yield {"error": "this worker has no LLM (LLM_MODEL is not set)"}
            return
        try:
            opts = parse_generate_input(inp)
        except ValueError as e:
            yield {"error": str(e)}
            return
        try:
            async for piece in _llm.generate(opts):
                yield piece
        except Exception as e:  # noqa: BLE001 -- e.g. model not cached, CUDA OOM: report, keep serving
            yield {"error": f"generation failed: {e}"}
        return
    out = await asyncio.to_thread(handle, job)
    if op == "warmup" and "error" not in out:
        try:
            if _llm is not None:
                await _llm.ensure_loaded()
            out = {**out, "llm": _llm.model_id if _llm else None}
        except Exception as e:  # noqa: BLE001
            out = {"error": f"LLM failed to load: {e}"}
    yield out


if __name__ == "__main__":
    import runpod

    get_models()  # load before taking jobs; the LLM loads on the first job (see LLM.ensure_loaded)
    runpod.serverless.start({"handler": job_handler, "return_aggregate_stream": True,
                             "concurrency_modifier": lambda current: MAX_CONCURRENT_JOBS})

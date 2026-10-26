"""
Central config: paths into the sibling embedding_index/ and judgments_json/
directories (read-only reuse), Ollama model names, and chunking parameters.
"""
import os

ROOT = os.path.dirname(os.path.abspath(__file__))
DATASET_ROOT = os.path.dirname(ROOT)

# Raw dataset (replaced 2026-10: used to be flat <n>-<year>.json files). Layout is
# <year>/<n>-<year>[-<docid>].json plus index.csv (docid,year,case_number,file)
# and judgments.jsonl (every record, one per line).
JUDGMENTS_JSON_DIR = os.path.join(DATASET_ROOT, "judgments_json")
JUDGMENTS_JSONL = os.path.join(JUDGMENTS_JSON_DIR, "judgments.jsonl")
JUDGMENTS_INDEX_CSV = os.path.join(JUDGMENTS_JSON_DIR, "index.csv")

EMBEDDING_INDEX_DIR = os.path.join(DATASET_ROOT, "embedding_index")
EMBEDDING_INDEX_SRC = os.path.join(EMBEDDING_INDEX_DIR, "src")
CORPUS_PATH = os.path.join(EMBEDDING_INDEX_DIR, "data", "corpus.jsonl")

DATA_DIR = os.path.join(ROOT, "data")
# Structure-aware chunks (common/judgment_chunker.py). They replaced the crfcut
# greedy-packed chunks in 2026-10.
CHUNK_INDEX_TAG = "judgment_chunks"
CHUNKS_PATH = os.path.join(DATA_DIR, f"{CHUNK_INDEX_TAG}.jsonl")
DOCID_INDEX_PATH = os.path.join(DATA_DIR, "docid_index.json")

CHUNK_EMB_ROOT = os.path.join(ROOT, "embeddings")



def ollama_base_url(value):
    """OLLAMA_HOST as a base URL. Accepts Ollama's own forms ("host:port",
    "0.0.0.0", full URL); 0.0.0.0 is a bind address, so connect to localhost."""
    url = (value or "127.0.0.1:11434").strip().rstrip("/")
    if "://" in url:  # full URL (e.g. behind a proxy): keep its port as given
        scheme, rest = url.split("://", 1)
        host, sep, port = rest.partition(":")
    else:
        scheme = "http"
        host, _, port = url.partition(":")
        sep, port = ":", port or "11434"
    if host in ("", "0.0.0.0"):
        host = "127.0.0.1"
    return f"{scheme}://{host}{sep}{port}"


# --- Ollama models ---
# Same OLLAMA_HOST variable Ollama and rag_webapp/server.py read (default: local).
OLLAMA_BASE_URL = ollama_base_url(os.environ.get("OLLAMA_HOST"))
GEN_MODEL = "scb10x/typhoon2.5-qwen3-4b"     # generation + query rewriting + eval-question generation

# --- Dense retriever ---
# Fixed: bge-m3-nitibench won the Phase-0 bake-off against e5-base/e5-large/bge-m3
# (doc-level indexes, all retired 2026-10).
DENSE_MODEL_KEY = "bge-m3-nitibench"

# --- Reranker (Level 4) ---
RERANKER_MODEL = "BAAI/bge-reranker-v2-m3"

# --- Chunking (Level 2) ---
CHUNK_CHAR_TARGET = 1000
CHUNK_CHAR_OVERLAP = 150          # within a section only - never across sections
CHUNK_MIN_SECTION_CHARS = 300     # smaller sections fold into a neighbour

# --- Eval set ---
EVAL_SET_SIZE = 100
EVAL_SET_SEED = 42

# --- RRF fusion ---
RRF_K = 60

# --- Retrieval defaults ---
TOP_K_DEFAULT = 5

# retrieve() always fetches/returns this many doc-level candidates (stored
# in retrieval.jsonl), independent of ModuleConfig.top_k (which only governs
# how many passages are sliced off for generation). Metrics are reported at
# k in {5,10,20} - retrieve() must actually go this deep or Hit Rate@10/@20
# degenerate to Hit Rate@5 (this was a real bug: first Level-1 run only
# fetched top-5, making all three k values identical).
METRICS_TOP_K = 20

# Query-time retrieval (encoding ~100 short questions, plus reranking ~40
# short pairs per question) runs on CPU during tier evaluation - trivial
# workload at this scale, and it frees the 6GB GPU entirely for Ollama's
# generation model. Loading a SentenceTransformer on CUDA *alongside* an
# already-resident Ollama model pushes VRAM usage to the 6GB ceiling and
# causes severe slowdown (measured: ~100s/question instead of ~10s) even
# without an outright OOM. Bulk corpus-embedding scripts (build_chunk_embeddings.py
# etc.) still default to "cuda" since that workload genuinely needs it.
# RAG_RETRIEVAL_DEVICE=cuda on a server whose GPU isn't shared with the LLM.
RETRIEVAL_DEVICE = os.environ.get("RAG_RETRIEVAL_DEVICE", "cpu")

# Query encoder + reranker on a GPU endpoint (RunPod Serverless running
# rag_pipeline/worker/) instead of in-process: set RAG_MODEL_ENDPOINT to the
# endpoint's base URL (https://api.runpod.ai/v2/<endpoint id>) and
# RUNPOD_API_KEY. The index itself always stays local. Unset = load locally.
MODEL_ENDPOINT = os.environ.get("RAG_MODEL_ENDPOINT", "").strip()
RUNPOD_API_KEY = os.environ.get("RUNPOD_API_KEY", "").strip()
MODEL_ENDPOINT_TIMEOUT = int(os.environ.get("RAG_MODEL_ENDPOINT_TIMEOUT", "300"))  # covers a cold start
# OCR for scanned uploads: a separate RunPod endpoint running the stock vLLM
# worker with Typhoon OCR (same RUNPOD_API_KEY). Unset = scans can't be read.
OCR_ENDPOINT = os.environ.get("RAG_OCR_ENDPOINT", "").strip()
OCR_MODEL = os.environ.get("RAG_OCR_MODEL", "typhoon-ai/typhoon-ocr1.5-2b").strip()
OCR_ENDPOINT_TIMEOUT = int(os.environ.get("RAG_OCR_ENDPOINT_TIMEOUT", "600"))  # cold start + model load

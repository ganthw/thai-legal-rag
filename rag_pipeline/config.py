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
EMB_ROOT = os.path.join(EMBEDDING_INDEX_DIR, "embeddings")

DATA_DIR = os.path.join(ROOT, "data")
EVAL_QUESTIONS_PATH = os.path.join(DATA_DIR, "eval_questions.jsonl")
# Structure-aware chunks (common/judgment_chunker.py). They replaced the crfcut
# greedy-packed chunks in 2026-10; that run's results are in results/archive_crfcut_chunks/.
CHUNK_INDEX_TAG = "judgment_chunks"
CHUNKS_PATH = os.path.join(DATA_DIR, f"{CHUNK_INDEX_TAG}.jsonl")
DOCID_INDEX_PATH = os.path.join(DATA_DIR, "docid_index.json")

CHUNK_EMB_ROOT = os.path.join(ROOT, "embeddings")

RESULTS_DIR = os.path.join(ROOT, "results")

# --- Ollama models (all local) ---
OLLAMA_BASE_URL = "http://localhost:11434"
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
RETRIEVAL_DEVICE = "cpu"

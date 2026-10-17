# RAG Pipeline over Thai Supreme Court Judgments

The shared retrieval/generation code for RAG over `judgments_json/` (Thai Supreme
Court "ฎีกา" judgments). `rag_webapp/` imports `pipeline.retrieve()` from here
rather than wiring retrievers itself.

> **2026-10-13:** the old evaluation work is deleted: the tiered ladder code, BM25,
> the eval question set, and all experiment records (`results/`, `PROGRESS_NOTES.md`).
> Only the code the live system uses, plus the index build scripts, remains.

Uses the sibling `embedding_index/` read-only (`data/corpus.jsonl`,
`src/models_config.py`). Generation and query rewriting run on local Ollama
(`scb10x/typhoon2.5-qwen3-4b`).

## Modules

`src/rag_modules.py` holds `ModuleConfig`, whose flags pick the path that
`src/pipeline.py`'s `retrieve()` takes:

| Flag | What it switches on | Key files |
|---|---|---|
| (none) | dense search over the headnote view of the chunk index | `retrieval/dense.py` |
| `chunking` | dense search over the structure-aware chunk index, best chunk per doc | `retrieval/chunk_dense.py` |
| `hybrid` (+ `lexical="sparse"`) | bge-m3-nitibench sparse head + dense chunks, fused with RRF | `retrieval/sparse.py`, `retrieval/hybrid_fusion.py` |
| `rerank` | cross-encoder rerank (`bge-reranker-v2-m3`) | `retrieval/rerank.py` |
| `query_rewrite` | LLM multi-query rewriting, fused per variant | `retrieval/query_rewrite.py` |

## Rebuilding the indexes

```
pip install -r requirements.txt

# Chunk index (GPU, several hours, checkpointed/resumable). The dense model is
# fixed to bge-m3-nitibench (config.DENSE_MODEL_KEY).
python src/retrieval/chunk_builder.py
python src/retrieval/build_chunk_embeddings.py bge-m3-nitibench
python src/retrieval/merge_chunk_embeddings.py bge-m3-nitibench

# Doc-level sparse matrix (~25 min GPU)
python src/retrieval/build_doc_sparse.py
```

## Query encoder + reranker on a GPU endpoint (optional)

By default the query encoder and the reranker load in-process. To run them on
a RunPod Serverless GPU instead (the webapp server then never imports torch
and needs ~5-8GB RAM for the index alone), build `worker/` and point the
server at it:

```
# from the repo root
docker build -f rag_pipeline/worker/Dockerfile -t <user>/rag-encoder-worker:1 .

# on the CPU server
export RAG_MODEL_ENDPOINT=https://api.runpod.ai/v2/<endpoint id>
export RUNPOD_API_KEY=...
```

Test the worker locally without RunPod (the SDK serves `/runsync` + `/status`):

```
cd worker && WORKER_DEVICE=cpu python handler.py --rp_serve_api --rp_api_port 8100
RAG_MODEL_ENDPOINT=http://localhost:8100 RUNPOD_API_KEY=x python ../rag_webapp/server.py
```

Unit tests: `python -m unittest discover -s tests -v` (from rag_pipeline/).

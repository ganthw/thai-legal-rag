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

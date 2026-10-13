# RAG Pipeline over Thai Supreme Court Judgments

The shared retrieval/generation code for RAG over `judgments_json/` (Thai Supreme
Court "ฎีกา" judgments). `rag_webapp/` imports `pipeline.retrieve()` from here
rather than wiring retrievers itself.

> **2026-10-09:** the tiered evaluation ladder (Levels 1-6: `tier_configs.py`,
> `run_tier.py`, `judge.py`, `compute_retrieval_metrics.py`, `compare_report.py`,
> `iterative.py`) and its `results/tier_*` folders were deleted, and so was BM25.
> Earlier results are kept as records in `results/archive_crfcut_chunks/`,
> `results/bigger_models_colab/` and `results/sparse_experiment/`, and in
> `PROGRESS_NOTES.md`.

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

`data/eval_questions.jsonl` (100 synthetic questions, built by
`src/eval/build_eval_set.py`) is kept as a record. No metrics scripts use it now.

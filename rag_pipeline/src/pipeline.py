"""
Shared retrieve()/generate() spine. Which path retrieve() takes is set by a
ModuleConfig (rag_modules.py); rag_webapp goes through here rather than
wiring retrievers itself.
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import config  # noqa: E402

from generation.generate_answer import generate_answer  # noqa: E402


class RetrievalContext:
    """Holds the shared, expensive-to-load resources (models/indexes),
    constructed once by the caller (the webui) and passed into
    retrieve() per question - never reloaded per-question."""

    def __init__(self, dense=None, chunk_dense=None, reranker=None, sparse=None):
        self.dense = dense              # retrieval.dense.DenseRetriever (headnote-only view of the chunk index), no chunking
        self.sparse = sparse            # retrieval.sparse.SparseRetriever, hybrid with lexical="sparse"
        self.chunk_dense = chunk_dense  # retrieval.chunk_dense.ChunkDenseRetriever, chunking
        self.reranker = reranker        # retrieval.rerank.Reranker, rerank


def retrieve(query, cfg, ctx, exclude_docid=None, year_range=None):
    """Returns a doc-level ranked list of up to config.METRICS_TOP_K
    candidates: each a dict with at least docid, case_number, year, law,
    text, score. Callers doing generation should slice to cfg.top_k
    themselves (see generate_passages()) - retrieve() always goes deep
    enough for k in {5,10,20} metrics regardless of the config's generation
    top_k. year_range=(from, to) keeps only cases decided in that range
    (chunking paths only)."""
    k = config.METRICS_TOP_K
    if not cfg.chunking:
        if year_range is not None:
            raise NotImplementedError("year_range needs the chunk index (cfg.chunking=True)")
        # No chunking: single dense retriever, one headnote vector per case, no extras.
        return ctx.dense.search(query, k=k, exclude_docid=exclude_docid)

    if cfg.chunking and not cfg.hybrid:
        # Chunking only: single dense retriever over chunks, collapsed to best-chunk-per-doc.
        from retrieval.chunk_dense import chunk_search_doc_level
        return chunk_search_doc_level(ctx.chunk_dense, query, k=k, exclude_docid=exclude_docid,
                                      year_range=year_range)

    if cfg.hybrid and not cfg.query_rewrite:
        from retrieval.hybrid_fusion import hybrid_retrieve
        candidates = hybrid_retrieve(query, ctx, pool_size=max(cfg.rerank_pool_size, k),
                                     exclude_docid=exclude_docid, lexical=cfg.lexical, year_range=year_range)
        if cfg.rerank:
            from retrieval.rerank import rerank_candidates
            candidates = rerank_candidates(query, candidates, ctx.reranker)
        return candidates[:k]

    if cfg.query_rewrite:
        from retrieval.query_rewrite import multi_query_retrieve
        candidates = multi_query_retrieve(query, cfg, ctx, exclude_docid=exclude_docid, year_range=year_range)
        return candidates[:k]

    raise NotImplementedError(f"No retrieval path wired up for config: {cfg}")


def generate_passages(passages, cfg):
    """Slice retrieve()'s deep candidate list down to what generation
    actually sees (cfg.top_k)."""
    return passages[:cfg.top_k]


def generate(question, passages):
    return generate_answer(question, passages)

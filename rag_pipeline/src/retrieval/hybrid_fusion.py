"""
Level 3: fuse a doc-level lexical retriever - bge-m3-nitibench's sparse
head (retrieval/sparse.py; BM25 was retired 2026-10-09) - with Level 2's
dense chunk retrieval, via Reciprocal Rank Fusion, at doc level.

Passages handed to generation are each fused doc's best-matching chunk:
looked up from the dense system's own candidate pool where available, or
via ChunkDenseRetriever.best_chunk_for_doc() (a cheap per-doc dot product,
no full-index rescan) for docs that entered the fused list via lexical alone
- their chunks exist in the Level-2 index regardless of whether dense
search's own top-N happened to surface them.
"""
import sys
import os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))  # rag_pipeline root, for config
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))        # src, for retrieval.* package imports
import config  # noqa: E402

from retrieval.chunk_dense import chunk_search_doc_level  # noqa: E402
from retrieval.year_filter import normalize_year_range  # noqa: E402


def reciprocal_rank_fusion(ranked_lists, k=config.RRF_K):
    """ranked_lists: list of ranked docid lists (best first). Returns
    docid -> fused score, higher is better."""
    scores = {}
    for ranked in ranked_lists:
        for rank, docid in enumerate(ranked, 1):
            scores[docid] = scores.get(docid, 0.0) + 1.0 / (k + rank)
    return scores


def hybrid_retrieve(query, ctx, pool_size=40, exclude_docid=None, lexical="sparse", year_range=None):
    """year_range=(from, to) restricts both sides of the fusion to cases
    decided in that range (see year_filter.py); None searches everything."""
    lexical_retriever = {"sparse": ctx.sparse}[lexical]
    if lexical_retriever is None:
        raise ValueError(f"hybrid lexical={lexical!r} but its retriever is not loaded in the RetrievalContext")
    year_range = normalize_year_range(year_range)
    keep = None
    if year_range is not None:
        keep = lexical_retriever.year_keep_mask(year_range, ctx.chunk_dense.doc_year())
    lexical_pool_size = max(pool_size * 3, 100)
    lexical_ranked = lexical_retriever.ranked_docids(query, k=lexical_pool_size + 1, keep=keep)
    if exclude_docid is not None:
        lexical_ranked = [d for d in lexical_ranked if d != exclude_docid][:lexical_pool_size]

    dense_pool_size = max(pool_size * 3, 100)
    dense_hits = chunk_search_doc_level(ctx.chunk_dense, query, k=dense_pool_size, exclude_docid=exclude_docid,
                                        year_range=year_range)
    dense_by_docid = {h["docid"]: h for h in dense_hits}
    dense_ranked = [h["docid"] for h in dense_hits]

    fused_scores = reciprocal_rank_fusion([lexical_ranked, dense_ranked])
    fused_order = sorted(fused_scores, key=lambda d: -fused_scores[d])[:pool_size]

    query_emb = None
    results = []
    for docid in fused_order:
        if docid in dense_by_docid:
            hit = dict(dense_by_docid[docid])
        else:
            if query_emb is None:
                query_emb = ctx.chunk_dense.encode_query(query)
            hit = ctx.chunk_dense.best_chunk_for_doc(query_emb, docid)
            if hit is None:
                continue  # doc has no chunks in the index (shouldn't happen; defensive)
        hit["rrf_score"] = fused_scores[docid]
        hit["score"] = fused_scores[docid]  # keep the "score" field generic across tiers for metrics/reporting
        results.append(hit)

    return results

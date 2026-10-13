"""
Level 5: LLM-based multi-query expansion before retrieval. typhoon
generates a few alternative phrasings (legal synonyms, likely statute
vocabulary), the full Level-4 pipeline (hybrid + chunk + rerank) runs for
the original question plus each variant, and the resulting per-variant doc
rankings are RRF-fused before generation.

Placed last among the retrieval-side levels since it's the most
structurally invasive change (an LLM call before retrieval, and it
multiplies retrieval calls per question) - but retrieval itself stays
cheap (no GPU LLM involved in retrieval), so the multiplication is fine;
the only added cost is one extra Ollama call per question for the rewrite.
"""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import config  # noqa: E402
from common.ollama_client import generate_json  # noqa: E402
from generation.prompts import QUERY_REWRITE_PROMPT  # noqa: E402
from retrieval.hybrid_fusion import hybrid_retrieve, reciprocal_rank_fusion  # noqa: E402
from retrieval.rerank import rerank_candidates  # noqa: E402


def get_query_rewrites(question, n_variants):
    try:
        result, _ = generate_json(QUERY_REWRITE_PROMPT.format(question=question), config.GEN_MODEL)
        rewrites = [r for r in result.get("rewrites", []) if r and r.strip()]
        return rewrites[:n_variants]
    except Exception as e:
        print(f"  [query_rewrite] failed, falling back to original query only: {e}")
        return []


def multi_query_retrieve(query, cfg, ctx, exclude_docid=None, year_range=None):
    rewrites = get_query_rewrites(query, cfg.n_query_variants)
    all_queries = [query] + rewrites

    per_variant_rankings = []
    doc_info = {}
    for q in all_queries:
        candidates = hybrid_retrieve(q, ctx, pool_size=cfg.rerank_pool_size, exclude_docid=exclude_docid,
                                     lexical=cfg.lexical, year_range=year_range)
        if cfg.rerank:
            candidates = rerank_candidates(q, candidates, ctx.reranker)
        per_variant_rankings.append([c["docid"] for c in candidates])
        for c in candidates:
            if c["docid"] not in doc_info or c["score"] > doc_info[c["docid"]]["score"]:
                doc_info[c["docid"]] = c

    fused_scores = reciprocal_rank_fusion(per_variant_rankings)
    fused_order = sorted(fused_scores, key=lambda d: -fused_scores[d])

    results = []
    for docid in fused_order:
        c = dict(doc_info[docid])
        c["multi_query_rrf_score"] = fused_scores[docid]
        c["score"] = fused_scores[docid]
        results.append(c)
    return results

"""
Level 4: cross-encoder reranking of Level 3's fused candidate pool.

BAAI/bge-reranker-v2-m3 (568M, fp16 ~1.1-1.2GB VRAM) - same architectural
family as the already-in-use bge-m3/nitibench models. Combined with a
2.5-3.3GB Ollama generation model, total peak VRAM stays under the 6GB
budget as long as stages run sequentially and release VRAM between them
(see unload()) - the actual risk on a 6GB card, not any single model's size.
"""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))
import config  # noqa: E402



class Reranker:
    def __init__(self, model_name=config.RERANKER_MODEL, device="cuda"):
        from sentence_transformers import CrossEncoder  # lazy: remote mode never loads torch
        self.model = CrossEncoder(model_name, device=device)

    def score(self, query, texts):
        pairs = [[query, t] for t in texts]
        return self.model.predict(pairs)

    def unload(self):
        import torch
        del self.model
        torch.cuda.empty_cache()


def rerank_text(candidate):
    """What the reranker reads for a candidate: the chunk with the header it
    was embedded with ("<case_number> <law_area>: ", chunk_builder), so a
    chunk from the facts or a lower court still says which case and which
    area of law it belongs to."""
    from common.law_area import law_area_of  # not chunk_builder: that one needs pythainlp, which the server lacks
    header = " ".join(p for p in (candidate.get("case_number") or "", law_area_of(candidate.get("law"))) if p)
    return f"{header}: {candidate['text']}" if header else candidate["text"]


def rerank_candidates(query, candidates, reranker):
    if not candidates:
        return candidates
    texts = [rerank_text(c) for c in candidates]
    scores = reranker.score(query, texts)
    reranked = []
    for c, s in zip(candidates, scores):
        c2 = dict(c)
        c2["rerank_score"] = float(s)
        c2["score"] = float(s)
        reranked.append(c2)
    reranked.sort(key=lambda r: -r["score"])
    return reranked

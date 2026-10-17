"""
Level 2: dense retrieval over the passage-chunk index built by
chunk_builder.py + build_chunk_embeddings.py/merge_chunk_embeddings.py.

chunk_search_doc_level() collapses chunk-level FAISS hits to one row per
doc (keeping each doc's best-scoring chunk), so every retrieval path
returns a doc-level ranking.
"""
import json
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))
import config  # noqa: E402

sys.path.insert(0, config.EMBEDDING_INDEX_SRC)
from models_config import get_model_config  # noqa: E402

import faiss  # noqa: E402
import numpy as np  # noqa: E402

from common.io_utils import load_jsonl  # noqa: E402
from retrieval.year_filter import normalize_year_range, year_mask  # noqa: E402

MAX_FETCH_K = 2000


class ChunkDenseRetriever:
    def __init__(self, model_key, device="cuda", load_embeddings=False, remote_encoder=None):
        """remote_encoder: a retrieval.remote_models.RemoteEncoder -- queries are
        encoded by the GPU endpoint and the model is never loaded here."""
        self.model_key = model_key
        self.cfg = get_model_config(model_key)
        model_dir = os.path.join(config.CHUNK_EMB_ROOT, f"{config.CHUNK_INDEX_TAG}_{model_key}")
        self.index = faiss.read_index(os.path.join(model_dir, "index.faiss"))
        self.meta = load_jsonl(os.path.join(model_dir, "meta.jsonl"))
        with open(os.path.join(model_dir, "docid_to_rows.json"), encoding="utf-8") as f:
            self.docid_to_rows = json.load(f)
        self.remote_encoder = remote_encoder
        self.model = None
        if remote_encoder is None:
            # Imported here so remote-encoder mode never loads torch (~0.5GB RAM).
            from sentence_transformers import SentenceTransformer
            self.model = SentenceTransformer(self.cfg["hf_name"], device=device)
        # Only needed by hybrid_fusion.py's doc-restricted lookup (Level 3+) -
        # skip loading this multi-hundred-MB array for plain Level 2 usage.
        self.embeddings = None
        if load_embeddings:
            self.embeddings = np.load(os.path.join(model_dir, "embeddings.npy"))
        self._row_years = None
        self._doc_year = None

    def row_years(self):
        """Year of each index row (chunk), built on first use of a year filter."""
        if self._row_years is None:
            self._row_years = np.fromiter((m["year"] for m in self.meta), dtype=np.int32, count=len(self.meta))
        return self._row_years

    def doc_year(self):
        """docid -> year for every doc in the index (each doc's chunks share one year)."""
        if self._doc_year is None:
            self._doc_year = {m["docid"]: m["year"] for m in self.meta}
        return self._doc_year

    def year_search_params(self, year_range):
        """FAISS search params restricting search to chunks whose year is in
        year_range (see year_filter.py), so a narrow range still gets a full
        top-k instead of whatever survives post-filtering. Returns
        (params, bitmap); the caller must keep `bitmap` alive while searching."""
        keep = year_mask(self.row_years(), year_range)
        bitmap = np.packbits(keep, bitorder="little")
        sel = faiss.IDSelectorBitmap(len(keep), faiss.swig_ptr(bitmap))
        return faiss.SearchParameters(sel=sel), bitmap

    def best_chunk_for_doc(self, query_emb, docid):
        """Best-matching chunk for a specific doc, via a cheap dot product
        over just that doc's rows (no full-index scan). Used for docs that
        entered a fused ranking via BM25 alone, whose chunks still exist in
        this index regardless of whether dense search surfaced them."""
        rows = self.docid_to_rows.get(docid)
        if not rows:
            return None
        vecs = self.embeddings[rows]
        scores = vecs @ query_emb[0]
        best_i = int(np.argmax(scores))
        row = rows[best_i]
        m = self.meta[row]
        return {"docid": docid, "case_number": m["case_number"], "year": m["year"],
                "law": m["law"], "score": float(scores[best_i]), "text": m["text"],
                "chunk_type": m["chunk_type"], "section": m.get("section")}

    def encode_query(self, query):
        if self.remote_encoder is not None:
            return self.remote_encoder.dense(self.cfg["query_prefix"] + query)
        return self.model.encode(
            [self.cfg["query_prefix"] + query],
            normalize_embeddings=True,
            convert_to_numpy=True,
        ).astype("float32")

    def unload(self):
        if self.model is None:
            return
        import torch
        del self.model
        torch.cuda.empty_cache()


def chunk_search_doc_level(retriever, query, k=5, exclude_docid=None, year_range=None):
    """Doc-level ranked list: each doc's best-scoring chunk, sorted by that score.
    year_range=(from, to) (Buddhist-era years, either end None = open) limits
    the search itself to cases decided in that range."""
    query_emb = retriever.encode_query(query)
    year_range = normalize_year_range(year_range)
    params = bitmap = None  # bitmap must outlive every search using params
    if year_range is not None:
        params, bitmap = retriever.year_search_params(year_range)

    fetch_k = min(max(k * 10, 100), MAX_FETCH_K)
    while True:
        scores, idxs = retriever.index.search(query_emb, fetch_k, params=params)
        best_per_doc = {}
        for score, idx in zip(scores[0], idxs[0]):
            if idx == -1:
                continue
            m = retriever.meta[idx]
            docid = m["docid"]
            if exclude_docid is not None and docid == exclude_docid:
                continue
            if docid not in best_per_doc or score > best_per_doc[docid]["score"]:
                best_per_doc[docid] = {
                    "docid": docid, "case_number": m["case_number"], "year": m["year"],
                    "law": m["law"], "score": float(score), "text": m["text"],
                    "chunk_type": m["chunk_type"], "section": m.get("section"),
                }
        if len(best_per_doc) >= k or fetch_k >= MAX_FETCH_K or fetch_k >= retriever.index.ntotal:
            break
        fetch_k = min(fetch_k * 2, MAX_FETCH_K)

    ranked = sorted(best_per_doc.values(), key=lambda r: -r["score"])
    return ranked[:k]

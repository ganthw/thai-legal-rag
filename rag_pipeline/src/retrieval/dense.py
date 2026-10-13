"""
Level 1 (naive) dense retrieval: one vector per case, searched directly.

This used to load embedding_project's doc-level FAISS indexes. Those
vectors were just law + short_text, which is exactly the headnote chunk
already stored in the chunk index (chunk_type="headnote"), so the doc-level
indexes were retired (2026-10) and Level 1 now searches a headnote-only
view of the chunk index. Same text, same model, one fewer 2GB index.
"""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))
import config  # noqa: E402

sys.path.insert(0, config.EMBEDDING_INDEX_SRC)
from models_config import MODELS, get_model_config  # noqa: E402

import faiss  # noqa: E402
import numpy as np  # noqa: E402
from sentence_transformers import SentenceTransformer  # noqa: E402

from common.io_utils import load_jsonl  # noqa: E402


class DenseRetriever:
    def __init__(self, model_key, device="cuda"):
        self.model_key = model_key
        self.cfg = get_model_config(model_key)
        model_dir = os.path.join(config.CHUNK_EMB_ROOT, f"{config.CHUNK_INDEX_TAG}_{model_key}")
        all_meta = load_jsonl(os.path.join(model_dir, "meta.jsonl"))
        rows = [i for i, m in enumerate(all_meta) if m["chunk_type"] == "headnote"]
        self.meta = [all_meta[i] for i in rows]
        # mmap so only the headnote rows (~1/4 of the file) are actually read
        emb = np.load(os.path.join(model_dir, "embeddings.npy"), mmap_mode="r")
        vecs = np.ascontiguousarray(emb[rows], dtype="float32")
        self.index = faiss.IndexFlatIP(vecs.shape[1])
        self.index.add(vecs)
        self.model = SentenceTransformer(self.cfg["hf_name"], device=device)

    def search(self, query, k=5, exclude_docid=None):
        q_emb = self.encode_query(query)
        fetch_k = k + 1 if exclude_docid is not None else k
        scores, idxs = self.index.search(q_emb, fetch_k)
        results = []
        for score, idx in zip(scores[0], idxs[0]):
            if idx == -1:
                continue
            m = self.meta[idx]
            if exclude_docid is not None and m["docid"] == exclude_docid:
                continue
            results.append({"docid": m["docid"], "case_number": m["case_number"],
                             "year": m["year"], "law": m["law"], "score": float(score),
                             "text": m["text"], "chunk_type": "headnote", "section": "headnote"})
            if len(results) >= k:
                break
        return results

    def encode_query(self, query):
        return self.model.encode(
            [self.cfg["query_prefix"] + query],
            normalize_embeddings=True,
            convert_to_numpy=True,
        ).astype("float32")

    def unload(self):
        import torch
        del self.model
        torch.cuda.empty_cache()


def list_model_keys():
    return list(MODELS)

"""
bge-m3-nitibench's own sparse (lexical-weight) head, as a drop-in lexical
retriever for hybrid search (ModuleConfig.lexical = "sparse"; replaced BM25).

Encoding follows FlagEmbedding's BGE-M3 recipe without adding that
dependency: token weight = relu(sparse_linear(last_hidden_state)), max per
token id, special tokens dropped; score = dot product over shared tokens.

Doc vectors are built over the doc-level text (corpus.jsonl embed_text =
law + short_text) by build_doc_sparse.py and stored as one CSR matrix. It
replaced BM25 as the lexical side of hybrid search (2026-10): on a 20k-doc
subset it scored Hit@5 .66 vs .43 alone, .72 vs .61 fused with dense chunks.
"""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))
import config  # noqa: E402

import numpy as np  # noqa: E402
import scipy.sparse as sp  # noqa: E402

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))  # src, for retrieval.* imports
from retrieval.year_filter import year_mask  # noqa: E402

QUERY_MAX_TOKENS = 512
DOC_MAX_TOKENS = 8192  # bge-m3's limit; the longest doc text (law + whole headnote) is ~5,800 tokens


def doc_sparse_dir(model_key=config.DENSE_MODEL_KEY):
    return os.path.join(config.CHUNK_EMB_ROOT, f"doc_sparse_{model_key}")


class SparseEncoder:
    """Pass tokenizer/backbone to share an already-loaded model (e.g. the
    SentenceTransformer inside ChunkDenseRetriever) instead of loading a
    second copy of the same weights."""

    def __init__(self, hf_name, device, tokenizer=None, backbone=None):
        # torch is imported only where a model is actually loaded, so
        # SparseRetriever with a remote encoder doesn't pull it in.
        import torch
        from huggingface_hub import hf_hub_download
        from transformers import AutoModel, AutoTokenizer
        self.device = device
        self.tokenizer = tokenizer or AutoTokenizer.from_pretrained(hf_name)
        if backbone is None:
            backbone = AutoModel.from_pretrained(hf_name).to(device).eval()
            if device == "cuda":
                backbone.half()
        self.model = backbone
        dtype = next(self.model.parameters()).dtype
        self.sparse_linear = torch.nn.Linear(self.model.config.hidden_size, 1)
        self.sparse_linear.load_state_dict(torch.load(hf_hub_download(hf_name, "sparse_linear.pt"), map_location="cpu"))
        self.sparse_linear.to(device).to(dtype).eval()
        self.special_ids = {self.tokenizer.cls_token_id, self.tokenizer.eos_token_id,
                            self.tokenizer.pad_token_id, self.tokenizer.unk_token_id}
        self.vocab_size = self.model.config.vocab_size

    def encode(self, texts, max_length):
        """Returns (list of {token_id: weight}, dense CLS vectors normalized)."""
        import torch
        enc = self.tokenizer(texts, padding=True, truncation=True, max_length=max_length, return_tensors="pt").to(self.device)
        with torch.no_grad():
            hidden = self.model(input_ids=enc["input_ids"], attention_mask=enc["attention_mask"]).last_hidden_state
            weights = torch.relu(self.sparse_linear(hidden)).squeeze(-1).float().cpu().numpy()
            dense = torch.nn.functional.normalize(hidden[:, 0].float(), dim=-1).cpu().numpy()
        ids = enc["input_ids"].cpu().numpy()
        out = []
        for row_ids, row_w in zip(ids, weights):
            d = {}
            for t, w in zip(row_ids, row_w):
                t = int(t)
                if t in self.special_ids or w <= 0:
                    continue
                if w > d.get(t, 0.0):
                    d[t] = float(w)
            out.append(d)
        return out, dense


def to_csr(dicts, vocab_size):
    indptr, indices, data = [0], [], []
    for d in dicts:
        indices.extend(d.keys())
        data.extend(d.values())
        indptr.append(len(indices))
    return sp.csr_matrix((np.array(data, dtype=np.float32), np.array(indices, dtype=np.int64), np.array(indptr)),
                         shape=(len(dicts), vocab_size))


def save_csr(path, m, docids):
    np.savez(path, docids=np.array(docids), data=m.data, indices=m.indices, indptr=m.indptr, shape=np.array(m.shape))


def load_csr(path):
    z = np.load(path, allow_pickle=False)
    m = sp.csr_matrix((z["data"], z["indices"], z["indptr"]), shape=tuple(z["shape"]))
    return m, [str(d) for d in z["docids"]]


class SparseRetriever:
    """Doc-level lexical retriever with the same ranked_docids() interface
    hybrid_fusion.py expects from a lexical retriever."""

    def __init__(self, model_key=config.DENSE_MODEL_KEY, device="cpu", chunk_dense=None, remote_encoder=None):
        """remote_encoder: a retrieval.remote_models.RemoteEncoder -- the query's
        sparse weights come from the GPU endpoint and no model is loaded here."""
        self.remote_encoder = remote_encoder
        self.encoder = None
        if remote_encoder is None:
            sys.path.insert(0, config.EMBEDDING_INDEX_SRC)
            from models_config import get_model_config
            hf_name = get_model_config(model_key)["hf_name"]
            tokenizer = backbone = None
            if chunk_dense is not None and chunk_dense.model is not None:
                # Same weights as the dense chunk retriever - reuse its backbone.
                tokenizer = chunk_dense.model.tokenizer
                backbone = chunk_dense.model[0].auto_model
                device = str(chunk_dense.model.device).split(":")[0]
            self.encoder = SparseEncoder(hf_name, device, tokenizer=tokenizer, backbone=backbone)
        # Stored transposed (vocab x docs) so a query is one sparse row x CSR product.
        matrix, self.docids = load_csr(os.path.join(doc_sparse_dir(model_key), "doc_sparse.npz"))
        self.doc_matrix_t = matrix.T.tocsr()
        self._doc_years = None

    def year_keep_mask(self, year_range, doc_year):
        """Mask over self.docids for year_range; doc_year maps docid -> year
        (ChunkDenseRetriever.doc_year(), since this index stores no years).
        Docs without a known year count as out of range."""
        if self._doc_years is None:
            self._doc_years = np.array([doc_year.get(d, 0) for d in self.docids], dtype=np.int32)
        return year_mask(self._doc_years, year_range)

    def scores(self, query):
        if self.remote_encoder is not None:
            q = self.remote_encoder.sparse(query)
        else:
            q = self.encoder.encode([query], QUERY_MAX_TOKENS)[0][0]
        if not q:
            return np.zeros(len(self.docids), dtype=np.float32)
        ids = np.fromiter(q.keys(), dtype=np.int64)
        w = np.fromiter(q.values(), dtype=np.float32)
        return np.asarray(self.doc_matrix_t[ids].T @ w).ravel()

    def ranked_docids(self, query, k=1000, keep=None):
        """keep: optional bool mask over self.docids (e.g. year_keep_mask());
        docs outside it are never returned."""
        s = self.scores(query)
        if keep is not None:
            s = np.where(keep, s, -np.inf)
            k = min(k, int(keep.sum()))
        k = min(k, len(s))
        if k <= 0:
            return []
        top = np.argpartition(-s, k - 1)[:k]
        top = top[np.argsort(-s[top])]
        return [self.docids[i] for i in top]

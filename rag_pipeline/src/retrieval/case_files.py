"""
Search inside a user's own case file -- the documents uploaded to
rag_webapp (pleadings, evidence, a whole case file), separate from the
Supreme Court index.

A case holds at most a few thousand chunks, so there is no FAISS index:
the chunks' dense vectors and sparse weights (bge-m3-nitibench, the same
encoder as the judgments, which takes no query/passage prefix) are scored
directly and the two rankings fused with RRF, like hybrid_fusion does for
the judgments.

    chunk_pages(pages)                               -> [{seq, page, text}]
    search_chunks(chunks, query_dense, query_sparse) -> [(chunk, fused score)]
"""
import re

import numpy as np

CHUNK_CHAR_TARGET = 1000   # same size as the judgment chunks (config.CHUNK_CHAR_TARGET)
CHUNK_CHAR_OVERLAP = 150
RRF_K = 60

_PARAGRAPH_BREAK = re.compile(r"\n\s*\n")


def _units(text, limit):
    """Paragraphs, with any longer than `limit` split at the last whitespace
    before it (Thai separates phrases with spaces), else cut hard."""
    out = []
    for para in _PARAGRAPH_BREAK.split(text):
        para = re.sub(r"[ \t]+", " ", para).strip()
        while len(para) > limit:
            cut = para.rfind(" ", limit // 2, limit)
            cut = cut if cut > 0 else limit
            out.append(para[:cut].strip())
            para = para[cut:].strip()
        if para:
            out.append(para)
    return out


def _tail(text, n):
    """The last ~n chars of a chunk, starting at a word boundary."""
    if len(text) <= n:
        return text
    tail = text[-n:]
    space = tail.find(" ")
    return tail[space + 1:] if 0 <= space < n // 2 else tail


def chunk_pages(pages, char_target=CHUNK_CHAR_TARGET, char_overlap=CHUNK_CHAR_OVERLAP):
    """pages: [(page number or None, text)] in reading order -> chunks of
    ~char_target chars packed from whole paragraphs, each starting with the
    last ~char_overlap chars of the one before. `page` is where a chunk starts."""
    chunks = []
    cur, cur_page = "", None
    for page, text in pages:
        for unit in _units(text or "", char_target):
            if cur and len(cur) + 1 + len(unit) > char_target:
                chunks.append({"seq": len(chunks), "page": cur_page, "text": cur})
                cur, cur_page = _tail(cur, char_overlap), page
            if not cur:
                cur_page = page
            cur = f"{cur}\n{unit}" if cur else unit
    if cur and (not chunks or cur != _tail(chunks[-1]["text"], char_overlap)):
        chunks.append({"seq": len(chunks), "page": cur_page, "text": cur})
    return chunks


def _ranks(scores):
    """1-based rank of every item (best = 1)."""
    order = np.argsort(-scores, kind="stable")
    ranks = np.empty(len(scores), dtype=np.int64)
    ranks[order] = np.arange(1, len(scores) + 1)
    return ranks


def search_chunks(chunks, query_dense, query_sparse, k=20, rrf_k=RRF_K):
    """Best k chunks for a query by RRF over the dense (cosine) and sparse
    (dot product) rankings. chunks: dicts with `dense` (float32 bytes or
    array, normalized) and `sparse` ({token_id: weight}); query_dense:
    normalized vector, shape (dim,) or (1, dim); query_sparse: {token_id: weight}."""
    if not chunks:
        return []
    matrix = np.stack([np.frombuffer(c["dense"], dtype=np.float32) if isinstance(c["dense"], bytes)
                       else np.asarray(c["dense"], dtype=np.float32) for c in chunks])
    dense = matrix @ np.asarray(query_dense, dtype=np.float32).reshape(-1)
    sparse = np.array([sum(w * c["sparse"].get(t, 0.0) for t, w in query_sparse.items()) for c in chunks],
                      dtype=np.float32)
    fused = 1.0 / (rrf_k + _ranks(dense))
    if sparse.any():  # a query with no shared tokens says nothing about the order
        fused = fused + 1.0 / (rrf_k + _ranks(sparse))
    top = np.argsort(-fused, kind="stable")[:k]
    return [(chunks[i], float(fused[i])) for i in top]

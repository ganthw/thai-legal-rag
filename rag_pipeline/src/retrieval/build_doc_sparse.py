"""
Encode the whole corpus (corpus.jsonl embed_text, the same doc-level text
BM25 indexes) with bge-m3-nitibench's sparse head, for SparseRetriever.

Resumable like build_chunk_embeddings.py: docs are processed in parts
(sorted by length within each part for padding efficiency); each finished
part is saved under parts/ immediately and skipped on re-run. When all
parts exist they are merged into doc_sparse.npz and parts/ is deleted.

Usage:
  python src/retrieval/build_doc_sparse.py [part_size]      # default 10000

Output: rag_pipeline/embeddings/doc_sparse_<model_key>/doc_sparse.npz
"""
import json
import os
import shutil
import sys
import time

sys.stdout.reconfigure(encoding="utf-8")
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import config  # noqa: E402

sys.path.insert(0, config.EMBEDDING_INDEX_SRC)
from models_config import get_model_config  # noqa: E402

import scipy.sparse as sp  # noqa: E402
import torch  # noqa: E402

from retrieval.sparse import DOC_MAX_TOKENS, SparseEncoder, doc_sparse_dir, load_csr, save_csr, to_csr  # noqa: E402

BATCH_SIZE = 16


def main():
    part_size = int(sys.argv[1]) if len(sys.argv) > 1 else 10000
    out_dir = doc_sparse_dir()
    parts_dir = os.path.join(out_dir, "parts")
    final_path = os.path.join(out_dir, "doc_sparse.npz")
    if os.path.exists(final_path):
        print(f"Already built: {final_path}")
        return
    os.makedirs(parts_dir, exist_ok=True)

    docids, texts = [], []
    with open(config.CORPUS_PATH, encoding="utf-8") as f:
        for line in f:
            r = json.loads(line)
            docids.append(r["docid"])
            texts.append(r["embed_text"])
    print(f"{len(docids)} docs, part size {part_size}")

    device = "cuda" if torch.cuda.is_available() else "cpu"
    encoder = None
    part_paths = []
    t_all = time.time()
    for start in range(0, len(docids), part_size):
        end = min(start + part_size, len(docids))
        path = os.path.join(parts_dir, f"part_{start:06d}_{end:06d}.npz")
        part_paths.append(path)
        if os.path.exists(path):
            print(f"  part {start}-{end} done, skipping")
            continue
        if encoder is None:
            hf_name = get_model_config(config.DENSE_MODEL_KEY)["hf_name"]
            print(f"Loading {hf_name} on {device} ...")
            encoder = SparseEncoder(hf_name, device)
        idx = sorted(range(start, end), key=lambda i: len(texts[i]))
        vecs = {}
        t0 = time.time()
        for b in range(0, len(idx), BATCH_SIZE):
            batch = idx[b:b + BATCH_SIZE]
            out, _ = encoder.encode([texts[i] for i in batch], DOC_MAX_TOKENS)
            vecs.update(zip(batch, out))
        m = to_csr([vecs[i] for i in range(start, end)], encoder.vocab_size)
        save_csr(path, m, docids[start:end])
        dt = time.time() - t0
        print(f"  part {start}-{end}: {dt:.0f}s ({(end - start) / dt:.1f} docs/s), "
              f"elapsed {time.time() - t_all:.0f}s", flush=True)

    print("Merging parts ...")
    mats, ids = [], []
    for p in part_paths:
        m, d = load_csr(p)
        mats.append(m)
        ids.extend(d)
    merged = sp.vstack(mats).tocsr()
    assert ids == docids, "part docids out of order with corpus.jsonl"
    save_csr(final_path, merged, ids)
    shutil.rmtree(parts_dir)
    print(f"Saved {merged.shape[0]} docs, {merged.nnz} nonzeros -> {final_path}")


if __name__ == "__main__":
    main()

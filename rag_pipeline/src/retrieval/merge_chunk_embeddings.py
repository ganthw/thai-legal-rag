"""
Merge per-shard chunk embeddings into embeddings.npy / meta.jsonl /
index.faiss for one model, plus docid_to_rows.json - a small
dict[docid] -> [row_index, ...] that lets Level 3's hybrid fusion (and
Level 2's doc-level collapsing) look up "just this doc's chunks" via a
cheap numpy slice instead of a full FAISS scan.

Adapted from the retired embedding_project/src/merge_embeddings.py.

Usage:
  python src/retrieval/merge_chunk_embeddings.py <model_key>
"""
import glob
import json
import os
import re
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))
import config  # noqa: E402

import faiss  # noqa: E402
import numpy as np  # noqa: E402


def shard_key(path):
    m = re.search(r"emb_(\d+)_(\d+)\.npy$", path)
    return int(m.group(1))


def main():
    if len(sys.argv) < 2:
        print("Usage: python src/retrieval/merge_chunk_embeddings.py <model_key>")
        sys.exit(1)
    model_key = sys.argv[1]

    model_dir = os.path.join(config.CHUNK_EMB_ROOT, f"{config.CHUNK_INDEX_TAG}_{model_key}")
    shard_dir = os.path.join(model_dir, "shards")

    emb_files = sorted(glob.glob(os.path.join(shard_dir, "emb_*.npy")), key=shard_key)
    if not emb_files:
        print("No shards found in", shard_dir)
        return

    all_embeddings = []
    all_meta = []
    for emb_path in emb_files:
        start, end = shard_key(emb_path), int(re.search(r"emb_\d+_(\d+)\.npy$", emb_path).group(1))
        meta_path = os.path.join(shard_dir, f"meta_{start}_{end}.jsonl")
        emb = np.load(emb_path)
        with open(meta_path, encoding="utf-8") as f:
            meta = [json.loads(line) for line in f]
        assert len(meta) == emb.shape[0], f"mismatch in shard {emb_path}"
        all_embeddings.append(emb)
        all_meta.extend(meta)
        print(f"Loaded shard {start}-{end}: {emb.shape}")

    embeddings = np.vstack(all_embeddings).astype("float32")
    print("Total embeddings:", embeddings.shape, "meta rows:", len(all_meta))
    assert embeddings.shape[0] == len(all_meta)

    np.save(os.path.join(model_dir, "embeddings.npy"), embeddings)
    with open(os.path.join(model_dir, "meta.jsonl"), "w", encoding="utf-8") as f:
        for m in all_meta:
            f.write(json.dumps(m, ensure_ascii=False) + "\n")

    dim = embeddings.shape[1]
    index = faiss.IndexFlatIP(dim)
    index.add(embeddings)
    faiss.write_index(index, os.path.join(model_dir, "index.faiss"))

    docid_to_rows = {}
    for i, m in enumerate(all_meta):
        docid_to_rows.setdefault(m["docid"], []).append(i)
    with open(os.path.join(model_dir, "docid_to_rows.json"), "w", encoding="utf-8") as f:
        json.dump(docid_to_rows, f, ensure_ascii=False)

    print(f"Merged {embeddings.shape[0]} vectors (dim={dim}) from "
          f"{len(docid_to_rows)} docs into {model_dir}")


if __name__ == "__main__":
    main()

"""
Embed data/chunks.jsonl with a chosen model (from embedding_index's
models_config.MODELS registry, reused as-is). Adapted directly from
the retired embedding_project/src/build_embeddings.py's shard+resume pattern: each
shard's output is saved to disk immediately, so an interrupted run only
loses its in-progress shard and already-finished shards are skipped on
the next invocation.

Usage:
  python src/retrieval/build_chunk_embeddings.py <model_key> [shard_size] [max_shards_per_run]

Outputs (per shard, in rag_pipeline/embeddings/chunks_<model_key>/shards/):
  emb_<start>_<end>.npy    - float32 array [n, dim], L2-normalized
  meta_<start>_<end>.jsonl - metadata rows matching embeddings order

Run merge_chunk_embeddings.py <model_key> afterwards to combine shards.
"""
import json
import os
import sys
import time

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))
import config  # noqa: E402

sys.path.insert(0, config.EMBEDDING_INDEX_SRC)
from models_config import get_model_config  # noqa: E402

import numpy as np  # noqa: E402
from sentence_transformers import SentenceTransformer  # noqa: E402

DEFAULT_SHARD_SIZE = 15000
META_FIELDS = ("chunk_id", "docid", "chunk_index", "chunk_type", "section", "text",
               "char_start", "char_end", "case_number", "year", "law")


def load_chunks():
    records = []
    with open(config.CHUNKS_PATH, encoding="utf-8") as f:
        for line in f:
            if line.strip():
                records.append(json.loads(line))
    return records


def encode_and_save_shard(model, cfg, shard_dir, records, start, end):
    chunk = records[start:end]
    texts = [cfg["passage_prefix"] + r["embed_text"] for r in chunk]
    print(f"Encoding shard {start}-{end} ({len(texts)} chunks) ...", flush=True)
    t0 = time.time()
    embeddings = model.encode(
        texts,
        batch_size=cfg["batch_size"],
        show_progress_bar=False,
        normalize_embeddings=True,
        convert_to_numpy=True,
    ).astype("float32")
    dt = time.time() - t0
    print(f"Shard {start}-{end} encoded in {dt:.1f}s ({len(texts)/dt:.1f} chunks/sec)", flush=True)

    emb_path = os.path.join(shard_dir, f"emb_{start}_{end}.npy")
    meta_path = os.path.join(shard_dir, f"meta_{start}_{end}.jsonl")
    np.save(emb_path, embeddings)
    with open(meta_path, "w", encoding="utf-8") as f:
        for r in chunk:
            meta = {k: r[k] for k in META_FIELDS}
            f.write(json.dumps(meta, ensure_ascii=False) + "\n")
    print(f"Saved shard {start}-{end}", flush=True)


def main():
    if len(sys.argv) < 2:
        print("Usage: python src/retrieval/build_chunk_embeddings.py <model_key> [shard_size] [max_shards_per_run]")
        sys.exit(1)

    model_key = sys.argv[1]
    cfg = get_model_config(model_key)
    shard_dir = os.path.join(config.CHUNK_EMB_ROOT, f"{config.CHUNK_INDEX_TAG}_{model_key}", "shards")

    print("Loading chunks...")
    records = load_chunks()
    n = len(records)
    os.makedirs(shard_dir, exist_ok=True)

    shard_size = int(sys.argv[2]) if len(sys.argv) > 2 else DEFAULT_SHARD_SIZE
    max_shards_per_run = int(sys.argv[3]) if len(sys.argv) > 3 else None

    print(f"Loaded {n} chunks, model={model_key} ({cfg['hf_name']}), shard_size={shard_size}")

    shard_bounds = [(s, min(s + shard_size, n)) for s in range(0, n, shard_size)]
    pending = []
    for start, end in shard_bounds:
        emb_path = os.path.join(shard_dir, f"emb_{start}_{end}.npy")
        meta_path = os.path.join(shard_dir, f"meta_{start}_{end}.jsonl")
        if os.path.exists(emb_path) and os.path.exists(meta_path):
            print(f"Shard {start}-{end} already done, skipping")
            continue
        pending.append((start, end))

    if not pending:
        print("All shards already embedded.")
        return

    if max_shards_per_run:
        pending = pending[:max_shards_per_run]

    print(f"Processing {len(pending)} shard(s) this run, loading model {cfg['hf_name']} ...")
    model = SentenceTransformer(cfg["hf_name"], device="cuda")
    print("Model loaded. Max seq length:", model.max_seq_length)

    for start, end in pending:
        encode_and_save_shard(model, cfg, shard_dir, records, start, end)

    print("All pending shards done.")


if __name__ == "__main__":
    main()

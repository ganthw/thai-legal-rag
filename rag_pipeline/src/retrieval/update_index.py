"""
Rebuild the search index after judgments_json/ or the chunking changed,
re-embedding only what changed instead of all ~550k chunks (6-10 GPU hours).

  python src/retrieval/update_index.py          # build/resume into embeddings/_rebuild/
  python src/retrieval/update_index.py --swap   # put the rebuilt index in place (old -> *.bak-<date>)

Steps (each resumable; a finished step leaves a marker in _rebuild/):
  1. chunks   judgments.jsonl -> _rebuild/judgment_chunks.jsonl (chunk_builder)
  2. plan     match every new chunk to the current index by chunk_id + its
              text/case_number/law (which fully determine its embed_text);
              matches reuse the stored vector, the rest are queued to encode
  3. encode   queued chunks with the dense model on the local GPU, in shards
  4. dense    _rebuild/dense/: embeddings.npy, meta.jsonl, index.faiss,
              docid_to_rows.json (the same files merge_chunk_embeddings.py writes)
  5. sparse   rebuild corpus.jsonl (build_corpus.py), then the doc-level sparse
              matrix, re-encoding only docs whose embed_text changed
--swap moves the current embeddings/<dense dir>, doc_sparse dir and
data/judgment_chunks.jsonl to *.bak-<date>, puts _rebuild's in place and rebuilds
the data/docid_index.json cache from index.csv (/api/health needs the file).
"""
import datetime
import hashlib
import json
import os
import shutil
import subprocess
import sys
import time

sys.stdout.reconfigure(encoding="utf-8")
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import config  # noqa: E402

sys.path.insert(0, config.EMBEDDING_INDEX_SRC)
from models_config import get_model_config  # noqa: E402

import numpy as np  # noqa: E402

from common.io_utils import iter_judgments  # noqa: E402
from retrieval.build_chunk_embeddings import META_FIELDS  # noqa: E402
from retrieval.chunk_builder import build_doc_chunks  # noqa: E402
from retrieval.sparse import DOC_MAX_TOKENS, doc_sparse_dir, load_csr, save_csr, to_csr  # noqa: E402

MODEL_KEY = config.DENSE_MODEL_KEY
DENSE_DIR = os.path.join(config.CHUNK_EMB_ROOT, f"{config.CHUNK_INDEX_TAG}_{MODEL_KEY}")
SPARSE_DIR = doc_sparse_dir(MODEL_KEY)
WORK = os.path.join(config.CHUNK_EMB_ROOT, "_rebuild")
NEW_CHUNKS = os.path.join(WORK, "judgment_chunks.jsonl")
NEW_DENSE = os.path.join(WORK, "dense")
NEW_SPARSE = os.path.join(WORK, "doc_sparse")
SHARD = 5000
MAX_REENCODE = 120_000  # more than this means the chunker changed a lot - stop and look first
SPARSE_CHAR_BUDGET = 24_000  # chars per sparse batch (~7k tokens), so ~5,800-token docs fit a 6GB GPU


def done(step):
    return os.path.exists(os.path.join(WORK, f"{step}.done"))


def mark(step, info=""):
    with open(os.path.join(WORK, f"{step}.done"), "w", encoding="utf-8") as f:
        f.write(info)
    print(f"[{step}] done {info}", flush=True)


def sig(m):
    """What a chunk's embed_text is made of (embed_text = header(case_number, law) + text)."""
    return hashlib.blake2b(f"{m['case_number']}\x00{m['law']}\x00{m['text']}".encode("utf-8"),
                           digest_size=16).digest()


def step_chunks():
    t0, n_docs, n = time.time(), 0, 0
    with open(NEW_CHUNKS + ".tmp", "w", encoding="utf-8") as out:
        for record in iter_judgments():
            chunks = build_doc_chunks(record)
            if chunks:
                out.write("".join(json.dumps(c, ensure_ascii=False) + "\n" for c in chunks))
                n_docs += 1
                n += len(chunks)
    os.replace(NEW_CHUNKS + ".tmp", NEW_CHUNKS)
    mark("chunks", f"{n_docs} docs, {n} chunks, {time.time() - t0:.0f}s")


def step_plan():
    old = {}
    with open(os.path.join(DENSE_DIR, "meta.jsonl"), encoding="utf-8") as f:
        for row, line in enumerate(f):
            m = json.loads(line)
            old[m["chunk_id"]] = (row, sig(m))
    plan, n_new = [], 0
    with open(NEW_CHUNKS, encoding="utf-8") as src, \
            open(os.path.join(WORK, "to_encode.jsonl"), "w", encoding="utf-8") as enc, \
            open(os.path.join(WORK, "meta.jsonl"), "w", encoding="utf-8") as meta:
        for line in src:
            c = json.loads(line)
            hit = old.get(c["chunk_id"])
            if hit and hit[1] == sig(c):
                plan.append(hit[0])
            else:
                plan.append(-1 - n_new)
                n_new += 1
                enc.write(json.dumps(c["embed_text"], ensure_ascii=False) + "\n")
            meta.write(json.dumps({k: c[k] for k in META_FIELDS}, ensure_ascii=False) + "\n")
    np.save(os.path.join(WORK, "plan.npy"), np.array(plan, dtype=np.int64))
    reused = len(plan) - n_new
    print(f"[plan] {len(plan)} chunks: reuse {reused} vectors, encode {n_new} "
          f"(old index had {len(old)}; {len(old) - reused} old vectors dropped)")
    if n_new > MAX_REENCODE:
        sys.exit(f"{n_new} chunks to encode is more than MAX_REENCODE={MAX_REENCODE} - check the chunker first")
    mark("plan", f"{len(plan)} chunks, encode {n_new}")


def step_encode():
    with open(os.path.join(WORK, "to_encode.jsonl"), encoding="utf-8") as f:
        texts = [json.loads(line) for line in f]
    shard_dir = os.path.join(WORK, "enc")
    os.makedirs(shard_dir, exist_ok=True)
    cfg = get_model_config(MODEL_KEY)
    model = None
    t0 = time.time()
    for s in range(0, len(texts), SHARD):
        e = min(s + SHARD, len(texts))
        path = os.path.join(shard_dir, f"emb_{s:07d}_{e:07d}.npy")
        if os.path.exists(path):
            continue
        if model is None:
            from sentence_transformers import SentenceTransformer
            model = SentenceTransformer(cfg["hf_name"], device="cuda")
        emb = model.encode([cfg["passage_prefix"] + t for t in texts[s:e]], batch_size=cfg["batch_size"],
                           normalize_embeddings=True, convert_to_numpy=True, show_progress_bar=False)
        np.save(path + ".tmp.npy", emb.astype("float32"))
        os.replace(path + ".tmp.npy", path)
        print(f"[encode] {e}/{len(texts)} ({(e - 0) / (time.time() - t0):.1f} chunks/s overall)", flush=True)
    mark("encode", f"{len(texts)} chunks")


def step_dense():
    import faiss
    plan = np.load(os.path.join(WORK, "plan.npy"))
    old = np.load(os.path.join(DENSE_DIR, "embeddings.npy"), mmap_mode="r")
    shard_dir = os.path.join(WORK, "enc")
    shards = sorted(os.listdir(shard_dir))
    enc = np.concatenate([np.load(os.path.join(shard_dir, p)) for p in shards]) if shards else \
        np.zeros((0, old.shape[1]), dtype="float32")
    assert enc.shape[0] == int((plan < 0).sum()), "encoded shards don't match the plan"
    os.makedirs(NEW_DENSE, exist_ok=True)
    out = np.lib.format.open_memmap(os.path.join(NEW_DENSE, "embeddings.npy"), mode="w+",
                                    dtype="float32", shape=(len(plan), old.shape[1]))
    index = faiss.IndexFlatIP(old.shape[1])
    for s in range(0, len(plan), 20000):
        p = plan[s:s + 20000]
        block = np.empty((len(p), old.shape[1]), dtype="float32")
        reuse = p >= 0
        if reuse.any():
            block[reuse] = old[p[reuse]]
        block[~reuse] = enc[-1 - p[~reuse]]
        out[s:s + len(p)] = block
        index.add(block)
    out.flush()
    del out
    faiss.write_index(index, os.path.join(NEW_DENSE, "index.faiss"))
    del index
    shutil.move(os.path.join(WORK, "meta.jsonl"), os.path.join(NEW_DENSE, "meta.jsonl"))
    docid_to_rows = {}
    with open(os.path.join(NEW_DENSE, "meta.jsonl"), encoding="utf-8") as f:
        for i, line in enumerate(f):
            docid_to_rows.setdefault(json.loads(line)["docid"], []).append(i)
    with open(os.path.join(NEW_DENSE, "docid_to_rows.json"), "w", encoding="utf-8") as f:
        json.dump(docid_to_rows, f, ensure_ascii=False)
    mark("dense", f"{len(plan)} vectors, {len(docid_to_rows)} docs")


def read_corpus(path):
    with open(path, encoding="utf-8") as f:
        return [(r["docid"], r["embed_text"]) for r in map(json.loads, f)]


def step_sparse():
    old_corpus = os.path.join(WORK, "corpus.old.jsonl")
    if not os.path.exists(old_corpus):
        shutil.copyfile(config.CORPUS_PATH, old_corpus)
    if not done("corpus"):
        subprocess.run([sys.executable, os.path.join(config.EMBEDDING_INDEX_SRC, "build_corpus.py")], check=True)
        mark("corpus")
    old_text = dict(read_corpus(old_corpus))
    new = read_corpus(config.CORPUS_PATH)
    old_m, old_ids = load_csr(os.path.join(SPARSE_DIR, "doc_sparse.npz"))
    old_row = {d: i for i, d in enumerate(old_ids)}
    todo = [i for i, (d, t) in enumerate(new) if d not in old_row or old_text.get(d) != t]
    print(f"[sparse] {len(new)} docs: reuse {len(new) - len(todo)}, encode {len(todo)}", flush=True)

    vecs = {}
    if todo:
        import torch
        from retrieval.sparse import SparseEncoder
        encoder = SparseEncoder(get_model_config(MODEL_KEY)["hf_name"], "cuda" if torch.cuda.is_available() else "cpu")
        todo.sort(key=lambda i: len(new[i][1]))
        b, t0 = 0, time.time()
        while b < len(todo):  # batches capped by size: the longest docs go a few at a time
            e = b + 1
            while e < len(todo) and e - b < 16 and len(new[todo[e]][1]) * (e - b + 1) <= SPARSE_CHAR_BUDGET:
                e += 1
            out, _ = encoder.encode([new[i][1] for i in todo[b:e]], DOC_MAX_TOKENS)
            vecs.update(zip(todo[b:e], out))
            b = e
        print(f"[sparse] encoded {len(todo)} docs in {time.time() - t0:.0f}s", flush=True)
        vocab = encoder.vocab_size
    else:
        vocab = old_m.shape[1]
    import scipy.sparse as sp
    # Reused rows are sliced straight out of the old CSR; then one row permutation
    # puts [reused..., encoded...] back into corpus order.
    reuse = [i for i in range(len(new)) if i not in vecs]
    enc_ids = sorted(vecs)
    parts = [old_m[[old_row[new[i][0]] for i in reuse]]]
    if enc_ids:
        parts.append(to_csr([vecs[i] for i in enc_ids], vocab))
    stacked = sp.vstack(parts).tocsr()
    pos = np.empty(len(new), dtype=np.int64)
    pos[reuse + enc_ids] = np.arange(len(new))
    m = stacked[pos]
    os.makedirs(NEW_SPARSE, exist_ok=True)
    save_csr(os.path.join(NEW_SPARSE, "doc_sparse.npz"), m, [d for d, _ in new])
    mark("sparse", f"{m.shape[0]} docs, {m.nnz} nonzeros, re-encoded {len(todo)}")


def swap():
    for step in ("chunks", "plan", "encode", "dense", "sparse"):
        if not done(step):
            sys.exit(f"step {step} isn't finished - run without --swap first")
    tag = "bak-" + datetime.date.today().isoformat()
    for cur, new in ((DENSE_DIR, NEW_DENSE), (SPARSE_DIR, NEW_SPARSE), (config.CHUNKS_PATH, NEW_CHUNKS)):
        bak = f"{cur}.{tag}"
        if os.path.exists(bak):
            sys.exit(f"{bak} already exists")
        os.rename(cur, bak)
        os.rename(new, cur)
        print(f"{cur}: new in place, old -> {bak}")
    # Rebuild (not just delete) the docid cache: /api/health needs the file to exist.
    from common.io_utils import build_docid_index
    print(f"docid_index.json: {len(build_docid_index(force=True))} docids")
    print("Swapped. The rest of _rebuild/ (plan, encoded shards, old corpus) can be deleted once checked.")


def main():
    if "--swap" in sys.argv:
        return swap()
    os.makedirs(WORK, exist_ok=True)
    for step, fn in (("chunks", step_chunks), ("plan", step_plan), ("encode", step_encode),
                     ("dense", step_dense), ("sparse", step_sparse)):
        if done(step):
            print(f"[{step}] already done")
            continue
        print(f"[{step}] ...", flush=True)
        fn()


if __name__ == "__main__":
    main()

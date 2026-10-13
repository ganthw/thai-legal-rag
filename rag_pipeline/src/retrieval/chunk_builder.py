"""
Level 2: build data/judgment_chunks.jsonl - structure-aware passage chunks of
`long_text` plus a headnote chunk per doc, streamed straight from
judgments_json/judgments.jsonl (one record per line, so no per-docid file
lookup - which is also what the old docid->file bug came from).

Each doc contributes:
  - one chunk_type="headnote" chunk = law + short_text (embedding_index's
    embed_text convention), skipped if the doc has neither.
  - N chunk_type="body" chunks from long_text via
    common.judgment_chunker.chunk_judgment: split at procedural sections
    (facts / trial_court / appeal_court / supreme_court / verdict), packed
    to ~1000 chars inside each section, never cut inside a citation. Each
    body chunk carries its `section` label.

Each chunk's embed_text is header-prefixed ("<case_number> <law_area>: ")
so an isolated chunk retrieved out of context still carries minimal
identifying signal.

Checkpointed/resumable - already-processed docids are skipped on re-run.

Usage:
  python src/retrieval/chunk_builder.py [max_docs]
"""
import json
import os
import re
import sys
import time

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import config  # noqa: E402
from common.io_utils import iter_judgments  # noqa: E402
from common.judgment_chunker import chunk_judgment  # noqa: E402

HEADNOTE_CAP = 1500   # same cap as embedding_index/src/build_corpus.py's embed_text

LAW_AREA_RE = re.compile(r"^(.*?)\s*มาตรา")


def law_area_of(law_text):
    if not law_text:
        return ""
    m = LAW_AREA_RE.match(law_text.strip())
    return m.group(1).strip() if m else ""


def build_doc_chunks(record):
    """record: a raw judgments_json record (docid, year, case_number, sections{...})."""
    docid = str(record["docid"])
    case_number = (record.get("case_number") or "").strip()
    year = record.get("year")
    sections = record.get("sections") or {}
    law = (sections.get("law") or "").strip()
    short_text = (sections.get("short_text") or "").strip()
    long_text = sections.get("long_text") or ""
    header = " ".join(p for p in (case_number, law_area_of(law)) if p) + ":"

    chunks = []
    common = {"docid": docid, "case_number": case_number, "year": year, "law": law}

    headnote = " ".join(p for p in (law, short_text) if p)[:HEADNOTE_CAP]
    if headnote:
        chunks.append({
            "chunk_id": f"{docid}_0", "chunk_index": 0, "chunk_type": "headnote",
            "section": "headnote", "text": headnote, "embed_text": header + " " + headnote,
            "char_start": None, "char_end": None, **common,
        })

    for i, c in enumerate(chunk_judgment(long_text, config.CHUNK_CHAR_TARGET,
                                         config.CHUNK_CHAR_OVERLAP,
                                         config.CHUNK_MIN_SECTION_CHARS), 1):
        chunks.append({
            "chunk_id": f"{docid}_{i}", "chunk_index": i, "chunk_type": "body",
            "section": c["section"], "sections": c["sections"],
            "part": c["part"], "n_parts": c["n_parts"], "hard_split": c["hard_split"],
            "text": c["text"], "embed_text": header + " " + c["text"],
            "char_start": c["char_start"], "char_end": c["char_end"], **common,
        })
    return chunks


def main():
    max_docs = int(sys.argv[1]) if len(sys.argv) > 1 else None

    done_docids = set()
    if os.path.exists(config.CHUNKS_PATH):
        with open(config.CHUNKS_PATH, encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    done_docids.add(json.loads(line)["docid"])
    print(f"{len(done_docids)} docs already chunked -> {config.CHUNKS_PATH}")

    os.makedirs(config.DATA_DIR, exist_ok=True)
    t0 = time.time()
    n_docs = n_chunks = n_skipped = 0
    with open(config.CHUNKS_PATH, "a", encoding="utf-8") as out:
        for record in iter_judgments():
            if max_docs and n_docs >= max_docs:
                break
            if str(record["docid"]) in done_docids:
                continue
            chunks = build_doc_chunks(record)
            if not chunks:
                n_skipped += 1
                continue
            # one write per doc so a kill mid-run never leaves a half-chunked doc
            out.write("".join(json.dumps(c, ensure_ascii=False) + "\n" for c in chunks))
            n_docs += 1
            n_chunks += len(chunks)
            if n_docs % 5000 == 0:
                out.flush()
                elapsed = time.time() - t0
                print(f"  {n_docs} docs, {n_chunks} chunks ({elapsed:.0f}s, "
                      f"{n_docs / elapsed:.1f} docs/sec)", flush=True)

    print(f"Done. {n_docs} new docs, {n_chunks} new chunks, {n_skipped} empty docs skipped "
          f"-> {config.CHUNKS_PATH}")


if __name__ == "__main__":
    main()

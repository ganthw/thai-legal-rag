"""
Level 2: build data/judgment_chunks.jsonl - structure-aware passage chunks of
`long_text` plus a headnote chunk per doc, streamed straight from
judgments_json/judgments.jsonl (one record per line, so no per-docid file
lookup - which is also what the old docid->file bug came from).

Each doc contributes:
  - chunk_type="headnote" chunk(s) = law + short_text, skipped if the doc has
    neither. A headnote longer than HEADNOTE_CAP (12,030 docs, ~10.6%) is split
    into several headnote chunks at spaces, each overlapping the previous one
    by ~HEADNOTE_OVERLAP chars, so its tail is searchable too (it used to be cut
    at 1500). The first keeps chunk_id "<docid>_0"; the rest are "<docid>_0_<k>"
    (k = 2, 3, ...) with chunk_index 0, so body chunk ids don't move.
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

HEADNOTE_CAP = 1500      # chars per headnote chunk (~450 tokens; the longest headnote is ~5,800 tokens)
HEADNOTE_OVERLAP = 200   # chars a continuation part repeats, so a sentence cut at a part's end is whole in the next

LAW_AREA_RE = re.compile(r"^(.*?)\s*มาตรา")


def law_area_of(law_text):
    if not law_text:
        return ""
    m = LAW_AREA_RE.match(law_text.strip())
    return m.group(1).strip() if m else ""


def split_headnote(text, cap=HEADNOTE_CAP, overlap=HEADNOTE_OVERLAP):
    """[(start, end)] spans covering text: each at most `cap` chars, ending at
    a space when there is one in the second half of the span, and each part
    after the first starting at a space ~`overlap` chars before the previous end."""
    spans, start = [], 0
    while True:
        end = min(start + cap, len(text))
        if end < len(text):
            cut = text.rfind(" ", start + cap // 2, end)
            if cut != -1:
                end = cut
        spans.append((start, end))
        if end >= len(text):
            return spans
        nxt = text.find(" ", max(end - overlap, start + 1), end)  # first space in the overlap window
        start = nxt + 1 if nxt != -1 else max(end - overlap, start + 1)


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

    headnote = " ".join(p for p in (law, short_text) if p)
    if headnote:
        spans = split_headnote(headnote)
        for k, (a, b) in enumerate(spans, 1):
            text = headnote[a:b].strip()
            chunks.append({
                "chunk_id": f"{docid}_0" if k == 1 else f"{docid}_0_{k}", "chunk_index": 0,
                "chunk_type": "headnote", "section": "headnote", "part": k, "n_parts": len(spans),
                "text": text, "embed_text": header + " " + text,
                "char_start": a, "char_end": b, **common,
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

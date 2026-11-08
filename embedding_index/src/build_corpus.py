"""
Read judgments_json/judgments.jsonl and build a clean corpus.jsonl for embedding.
(The dataset was replaced 2026-10: flat judgments_json/*.json files became
judgments_json/<year>/*.json, which also ships every record in one judgments.jsonl.)

Each source record looks like:
{
  "docid": "...",
  "year": 2513,
  "case_number": "คำพิพากษาศาลฎีกาที่ 1448/2513",
  "page_num": 4101,
  "sections": {
    "title": "...",
    "litigant": "...",
    "law": "ป.อ. มาตรา 295...",
    "short_text": "<headnote summary>",
    "long_text": "<full judgment text>",
    "judge": "(...)",
    ...
  }
}

Many older cases (esp. year 0 / very early) are empty placeholders with no
law/short_text/long_text - those are skipped since there's nothing to embed.

Output: one JSON object per line in data/corpus.jsonl with:
  docid, case_number, year, law, short_text, long_text_preview, embed_text
"""
import json
import os
import sys

SRC_PATH = os.path.join(os.path.dirname(__file__), "..", "..", "judgments_json", "judgments.jsonl")
OUT_PATH = os.path.join(os.path.dirname(__file__), "..", "data", "corpus.jsonl")

LONG_TEXT_CAP = 2000       # keep a preview only, embeddings use short_text primarily
EMBED_TEXT_CAP = 1500      # cap on the long_text fallback only (docs with no law/short_text)


def clean(s):
    return (s or "").strip()


def build_embed_text(case_number, law, short_text, long_text):
    """Prefer law + short_text (headnote) since it's a concise, information-dense
    summary of the legal principle - whole: it was cut at 1500 chars until
    2026-11, which left the tail of 12k long headnotes unsearchable by the
    sparse side (the longest is ~5,800 tokens, inside sparse.DOC_MAX_TOKENS).
    Fall back to a slice of long_text when no headnote exists (mostly very old cases)."""
    parts = []
    if law:
        parts.append(law)
    if short_text:
        parts.append(short_text)
    if not parts and long_text:
        parts.append(long_text[:EMBED_TEXT_CAP])
    return " ".join(parts).strip()


def main():
    limit = int(sys.argv[1]) if len(sys.argv) > 1 else None

    total = 0
    kept = 0
    skipped_empty = 0
    errors = 0

    os.makedirs(os.path.dirname(OUT_PATH), exist_ok=True)
    with open(SRC_PATH, encoding="utf-8") as src, open(OUT_PATH, "w", encoding="utf-8") as out:
        for i, line in enumerate(src):
            if limit and i >= limit:
                break
            total += 1
            if i % 10000 == 0:
                print(f"[{i}] kept={kept} skipped_empty={skipped_empty} errors={errors}", flush=True)
            try:
                d = json.loads(line)
            except json.JSONDecodeError:
                errors += 1
                continue

            sections = d.get("sections", {})
            law = clean(sections.get("law"))
            short_text = clean(sections.get("short_text"))
            long_text = clean(sections.get("long_text"))
            case_number = clean(d.get("case_number"))

            embed_text = build_embed_text(case_number, law, short_text, long_text)
            if not embed_text:
                skipped_empty += 1
                continue

            record = {
                "docid": str(d.get("docid")),
                "case_number": case_number,
                "year": d.get("year"),
                "law": law,
                "short_text": short_text,
                "long_text_preview": long_text[:LONG_TEXT_CAP],
                "embed_text": embed_text,
            }
            out.write(json.dumps(record, ensure_ascii=False) + "\n")
            kept += 1

    print(f"DONE. total={total} kept={kept} skipped_empty={skipped_empty} errors={errors}")
    print(f"Wrote {OUT_PATH}")


if __name__ == "__main__":
    main()

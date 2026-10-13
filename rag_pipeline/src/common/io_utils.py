"""
Shared I/O: reading embedding_index's corpus.jsonl, resolving a docid to
its full judgments_json/ record (needed for `long_text`, which is not
present in corpus.jsonl), and loading/writing JSONL result files.
"""
import csv
import json
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))
import config  # noqa: E402


def load_jsonl(path):
    rows = []
    if not os.path.exists(path):
        return rows
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def append_jsonl(path, row):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "a", encoding="utf-8") as f:
        f.write(json.dumps(row, ensure_ascii=False) + "\n")


def write_jsonl(path, rows):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def load_corpus():
    """embedding_index's doc-level corpus: docid, case_number, year, law,
    short_text, long_text_preview, embed_text (no full long_text)."""
    return load_jsonl(config.CORPUS_PATH)


def build_docid_index(corpus=None, force=False):
    """
    docid -> file path (relative to judgments_json/), from the dataset's own
    index.csv, cached to data/docid_index.json.

    The old version derived "<n>-<year>.json" from case_number, which is
    wrong whenever several records share a case_number: those files are
    named "<n>-<year>-<docid>.json", and the derived name pointed 41,379
    docids at a sibling record's file (so their body chunks held the wrong
    long_text). index.csv is authoritative, so there's nothing to derive.
    `corpus` is accepted for backward compatibility and ignored.
    """
    if not force and os.path.exists(config.DOCID_INDEX_PATH):
        with open(config.DOCID_INDEX_PATH, encoding="utf-8") as f:
            index = json.load(f)
        # a cache from the old dataset layout maps to flat "<n>-<year>.json" names - rebuild it
        if not index or "/" in next(iter(index.values())):
            return index

    index = {}
    with open(config.JUDGMENTS_INDEX_CSV, encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f):
            index[str(row["docid"])] = row["file"]

    os.makedirs(config.DATA_DIR, exist_ok=True)
    with open(config.DOCID_INDEX_PATH, "w", encoding="utf-8") as f:
        json.dump(index, f, ensure_ascii=False)
    print(f"[io_utils] docid_index built from index.csv: {len(index)} docids -> {config.DOCID_INDEX_PATH}")
    return index


def iter_judgments():
    """Stream every raw judgment record from judgments_json/judgments.jsonl."""
    with open(config.JUDGMENTS_JSONL, encoding="utf-8") as f:
        for line in f:
            if line.strip():
                yield json.loads(line)


def load_full_judgment(docid, docid_index=None):
    """Full judgments_json record for a docid, including `long_text`."""
    docid_index = docid_index or build_docid_index()
    fname = docid_index.get(str(docid))
    if fname is None:
        return None
    path = os.path.join(config.JUDGMENTS_JSON_DIR, fname)
    with open(path, encoding="utf-8") as f:
        return json.load(f)

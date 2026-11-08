"""
Rebuild judgments_json/ from the deka_downloader mirror of deka.supremecourt.or.th.

judgments_json/ is the deka_json/deka_judgments/ tree with three kinds of record
left out:
  - cases that check_quality.py flagged (empty / tiny / unmapped rows / fallback),
  - cases filed under unknown_year (malformed years such as 0/0 or 2015/2015),
  - files whose docid is not in manifest_judgments.csv (the site no longer lists them).
Files are copied byte for byte; index.csv and judgments.jsonl are regenerated in
path order (year ascending, then file name), which is the order they always had.

--headnote-only also keeps the flagged "unmapped_body_rows" cases that are a
6-row print layout (tag, title+litigant, law, short_text, judge, primarycourt):
they have a headnote but no long_text on the site. Their rows are mapped into
the normal fields and written as a new JSON (not a byte copy).

Nothing live is touched: the result goes to a staging folder next to
judgments_json/, plus diff_vs_current.txt. Swapping it in is a separate step.

  python embedding_index/src/sync_judgments.py --deka ../deka_downloader [--headnote-only]
"""
import argparse
import csv
import json
import os
import shutil
import sys
from collections import Counter

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
CURRENT = os.path.join(ROOT, "judgments_json")
SIX_ROW_FIELDS = ["title", "litigant", "law", "short_text", "judge", "primarycourt"]


def read_csv(path):
    with open(path, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def headnote_only_record(data):
    """Map a 6-row unmapped layout into fields, or None if it isn't one with a headnote."""
    rows = data["sections"].get("_unmapped_body_rows")
    if not rows or len(rows) != 6 or not rows[3].strip():
        return None
    sections = {k: v for k, v in data["sections"].items() if k != "_unmapped_body_rows"}
    sections.update(zip(SIX_ROW_FIELDS, rows))
    sections["long_text"] = ""
    return {**data, "sections": sections}


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser()
    ap.add_argument("--deka", required=True, help="deka_downloader folder")
    ap.add_argument("--out", default=os.path.join(ROOT, "judgments_json_staging"))
    ap.add_argument("--headnote-only", action="store_true")
    args = ap.parse_args()

    deka = os.path.abspath(args.deka)
    src_root = os.path.join(deka, "deka_json", "deka_judgments")
    listed = {r["docid"] for r in read_csv(os.path.join(deka, "manifest_judgments.csv"))}
    flags = {r["docid"]: r["issues"] for r in read_csv(os.path.join(deka, "quality_report.csv"))
             if r["doc_type"] == "deka_judgments"}

    if os.path.exists(args.out):
        sys.exit(f"{args.out} already exists - remove it first")
    os.makedirs(args.out)

    # Stream the jsonl: holding all ~1.3GB of records in memory got the run killed.
    kept, skipped, seen = [], Counter(), set()
    jsonl = open(os.path.join(args.out, "judgments.jsonl"), "w", encoding="utf-8")
    for year in sorted(os.listdir(src_root)):
        ydir = os.path.join(src_root, year)
        if not os.path.isdir(ydir):
            continue
        for fn in sorted(f for f in os.listdir(ydir) if f.endswith(".json")):
            if year == "unknown_year":
                skipped["unknown_year"] += 1
                continue
            src = os.path.join(ydir, fn)
            with open(src, encoding="utf-8") as f:
                data = json.load(f)
            docid = str(data["docid"])
            if docid not in listed:
                skipped["not_in_manifest"] += 1
                continue
            if docid in seen:
                sys.exit(f"docid {docid} appears twice ({year}/{fn})")
            seen.add(docid)
            rel = f"{year}/{fn}"
            dst = os.path.join(args.out, year, fn)
            rec = None
            if docid in flags:
                rec = headnote_only_record(data) if args.headnote_only else None
                if rec is None:
                    skipped[flags[docid]] += 1
                    continue
            os.makedirs(os.path.dirname(dst), exist_ok=True)
            if rec is not None:
                with open(dst, "w", encoding="utf-8") as f:
                    json.dump(rec, f, ensure_ascii=False, indent=2)
                data = rec
                skipped["(kept headnote-only)"] += 1
            else:
                shutil.copyfile(src, dst)
            if not isinstance(data["year"], int):
                data["year"] = int(data["year"])  # jsonl has always held int years
            jsonl.write(json.dumps(data, ensure_ascii=False) + "\n")
            kept.append((docid, data["year"], data["case_number"], rel))
    jsonl.close()

    with open(os.path.join(args.out, "index.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["docid", "year", "case_number", "file"])
        w.writerows(kept)

    # Diff against the live judgments_json/.
    cur = {r["docid"]: r for r in read_csv(os.path.join(CURRENT, "index.csv"))}
    new = {docid: rel for docid, _, _, rel in kept}
    added = [d for d in new if d not in cur]
    removed = [d for d in cur if d not in new]
    renamed = [d for d in new if d in cur and cur[d]["file"] != new[d]]
    changed = [d for d in new if d in cur and cur[d]["file"] == new[d]
               and open(os.path.join(CURRENT, new[d]), "rb").read()
               != open(os.path.join(args.out, new[d]), "rb").read()]

    lines = [f"staging: {len(kept)} records (current: {len(cur)})",
             f"left out: {dict(skipped)}",
             f"added {len(added)}, removed {len(removed)}, renamed {len(renamed)}, content changed {len(changed)}",
             f"added by year: {Counter(new[d].split('/')[0] for d in added).most_common()}",
             f"removed by year: {Counter(cur[d]['year'] for d in removed).most_common()}"]
    for label, ids, show in (("added", added, lambda d: new[d]), ("removed", removed, lambda d: cur[d]["file"]),
                             ("renamed", renamed, lambda d: f"{cur[d]['file']} -> {new[d]}"),
                             ("changed", changed, lambda d: new[d])):
        lines.append(f"\n[{label}]")
        lines += [f"  {d}  {show(d)}" for d in ids]
    report = os.path.join(args.out, "diff_vs_current.txt")
    with open(report, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    print("\n".join(lines[:5]))
    print("report:", report)


if __name__ == "__main__":
    main()

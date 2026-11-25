"""
Supreme Court case numbers ("ฎีกาที่ 52/2567") in a user's question, looked
up exactly -- semantic search can't find a case by its number, so a question
like "คำพิพากษาศาลฎีกาที่ 52/2567 มีเนื้อความว่าอย่างไร" would otherwise get
five unrelated cases.

    parse_case_numbers(text)                  -> ["52/2567", ...]
    CaseNumberIndex(meta, docid_to_rows).docids("52/2567") -> [docid, ...]

Keys are "<number>/<year>" in Arabic digits. A joined case ("382 - 383/2471")
is found by each of its numbers and by the range; a prefixed one ("ครพ.
1020/2567", "ADMIN 5/2560") also by the bare number, since users rarely type
the prefix.
"""
import re

THAI_DIGITS = str.maketrans("๐๑๒๓๔๕๖๗๘๙", "0123456789")
# number[-number]/year, year 2400-2599 (Buddhist era); not part of a date or a มาตรา "193/30"
CASE_RE = re.compile(r"(?<!\d\.)(?<![\d/])(\d{1,5})(?:\s*-\s*(\d{1,5}))?\s*/\s*(2[45]\d\d)(?![\d/])")


def _keys(first, last, year):
    keys = [f"{int(first)}/{year}"]
    if last:
        keys += [f"{int(last)}/{year}", f"{int(first)}-{int(last)}/{year}"]
    return keys


def parse_case_numbers(text):
    """Case numbers in `text`, as typed order, without repeats ("52/2567",
    "382-383/2471")."""
    out = []
    for m in CASE_RE.finditer((text or "").translate(THAI_DIGITS)):
        first, last, year = m.groups()
        key = f"{int(first)}-{int(last)}/{year}" if last else f"{int(first)}/{year}"
        if key not in out:
            out.append(key)
    return out


def case_number_keys(case_number):
    """Every key a record's case number is known by: "1131 - 1132/2533" and
    "1131/2533" share one, "ADMIN 5/2560" and "5/2560" too."""
    keys = set()
    for m in CASE_RE.finditer(str(case_number or "").translate(THAI_DIGITS)):
        keys.update(_keys(*m.groups()))
    return keys


class CaseNumberIndex:
    """case number -> docids, from the chunk index's meta (one row per case is
    enough). One number often has several docids: a judgment that laid down
    several principles is published as one record per headnote."""

    def __init__(self, meta, docid_to_rows):
        self.by_number = {}
        for docid, rows in docid_to_rows.items():
            if not rows:
                continue
            for m in CASE_RE.finditer(str(meta[rows[0]].get("case_number") or "").translate(THAI_DIGITS)):
                for key in _keys(*m.groups()):
                    found = self.by_number.setdefault(key, [])
                    if docid not in found:
                        found.append(docid)

    def docids(self, number):
        return list(self.by_number.get(number, []))

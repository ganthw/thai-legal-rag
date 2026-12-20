"""The area of law a judgment's `law` field names ("ประมวลกฎหมายอาญา" from
"ประมวลกฎหมายอาญา มาตรา 341"): part of the header each chunk is embedded
with (retrieval/chunk_builder.py) and reranked with (retrieval/rerank.py).
Standard library only: the web server imports it, and it doesn't install the
index-building dependencies (pythainlp)."""
import re

LAW_AREA_RE = re.compile(r"^(.*?)\s*มาตรา")


def law_area_of(law_text):
    if not law_text:
        return ""
    m = LAW_AREA_RE.match(law_text.strip())
    return m.group(1).strip() if m else ""

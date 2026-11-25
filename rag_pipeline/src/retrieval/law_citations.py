"""
Statute citations (code + มาตรา) in a user's question, and which cases cite
them in their `law` field -- so a search that names "ป.อ. มาตรา 341" can add
the cases that apply that section to the reranker's pool.

The citation never filters or rescores anything: cases citing it are only
*added* as candidates and the cross-encoder decides, so a user who remembers
the number wrong (or only roughly) still gets the cases that match what they
describe. A number said to be approximate ("มาตรา 340 กว่าๆ") is not used.

    parse_citations(text)  -> [(code or None, section)]   from a user's text
    parse_law(law)         -> {(code, section)}           from a case's `law` field
    LawIndex(meta, docid_to_rows).docids_citing(citations) -> {docid}
    cited_candidates(query, ctx, law_index, citations, k, ...) -> extra hits for the reranker

Codes are canonical keys: "ป.พ.พ.", "ป.อ.", "ป.วิ.พ.", "ป.วิ.อ.", "ป.รัษฎากร",
"ป.ที่ดิน", "กฎหมายลักษณะอาญา" (the penal code before 2499, numbered
differently from ป.อ.), and "พ.ร.บ.<name>" / "พ.ร.ก.<name>" with the year and
spaces dropped. Sections keep their "/" part ("193/30") and drop วรรค/ทวิ/(n).
"""
import re

import numpy as np

from retrieval.year_filter import normalize_year_range

THAI_DIGITS = str.maketrans("๐๑๒๓๔๕๖๗๘๙", "0123456789")
THAI_LETTERS = "ก-ฺเ-๎"  # letters, vowels, tone marks -- not Thai digits

# Longest alternatives first where one contains another.
_CODE_ALIASES = [
    (r"ประมวลกฎหมายวิธีพิจารณาความแพ่ง|ป\.\s?วิ\.\s?พ\.?|ป\.วิแพ่ง", "ป.วิ.พ."),
    (r"ประมวลกฎหมายวิธีพิจารณาความอาญา|ป\.\s?วิ\.\s?อ\.?|ป\.วิอาญา", "ป.วิ.อ."),
    (r"ประมวลกฎหมายแพ่งและพาณิชย์|ป\.\s?พ\.\s?พ\.?|กฎหมายแพ่ง(?:และพาณิชย์)?", "ป.พ.พ."),
    (r"กฎหมายลักษณะอาญา|กฎหมายลักษณอาญา", "กฎหมายลักษณะอาญา"),
    (r"ประมวลกฎหมายอาญา|ป\.\s?อ\.?(?![ก-๙])|กฎหมายอาญา", "ป.อ."),
    (r"ประมวลรัษฎากร|ป\.\s?รัษฎากร", "ป.รัษฎากร"),
    (r"ประมวลกฎหมายที่ดิน|ป\.\s?ที่ดิน", "ป.ที่ดิน"),
]
_ACT = r"(?P<act>พ\.\s?ร\.\s?บ\.|พ\.\s?ร\.\s?ก\.|พระราชบัญญัติ|พระราชกำหนด|พรบ\.?|พรก\.?)\s*(?P<name>(?:(?!มาตรา)[" + THAI_LETTERS + r"])+)"
# Any other law ("พระธรรมนูญศาลยุติธรรม มาตรา 5", "รัฐธรรมนูญ ... มาตรา 4"): keyed by its own
# name, mostly so the sections after it are not taken for the code named before it.
_OTHER = (r"(?P<other>(?:รัฐธรรมนูญ|พระธรรมนูญ|ประกาศ|กฎกระทรวง|กฎหมายลักษณะ|พระราชกฤษฎีกา|ประมวลกฎหมาย|ประมวล|"
          r"วิธีพิจารณา)(?:(?!มาตรา)[" + THAI_LETTERS + r"])*)")
CODE_RE = re.compile("|".join(f"(?P<c{i}>{pat})" for i, (pat, _) in enumerate(_CODE_ALIASES)) + "|" + _ACT
                     + "|" + _OTHER)

NUMBER = r"(\d+(?:\s*/\s*\d+)?)"
# "มาตรา 341", "ม. 341", "ม.341" -- "ม." only at a word start, so "ม.ค." etc. don't count.
SECTION_RE = re.compile(r"(?:มาตรา|(?<![" + THAI_LETTERS + r"])ม\.)\s*" + NUMBER)
MORE_RE = re.compile(r"\s*(?:,|และ|หรือ)\s*(?:มาตรา|ม\.)?\s*" + NUMBER)  # "มาตรา 341, 342 และ 343"
CODE_THEN_NUMBER_RE = re.compile(r"\s*" + NUMBER + r"(?!\s*/?\s*\d)")  # "ป.อ. 341" (codes only, not acts)
APPROX_AFTER_RE = re.compile(r"\s*(?:กว่า|ต้นๆ|ต้น ๆ|ปลายๆ|ปลาย ๆ|เศษ|นิดๆ|ๆ)")
APPROX_BEFORE_RE = re.compile(r"(?:ประมาณ|ราวๆ|ราว ๆ|ราว|แถวๆ|แถว ๆ|แถว|ช่วง|สัก)\s*(?:มาตรา|ม\.)?\s*$")
GLUE_RE = re.compile(r"\s*(?:แห่ง|ของ|ตาม|ใน)?\s*$")  # "มาตรา 341 แห่ง ป.อ."


def canonical_code(match):
    """Canonical key of a CODE_RE match."""
    for i, (_, key) in enumerate(_CODE_ALIASES):
        if match.group(f"c{i}"):
            return key
    if match.group("other"):
        return match.group("other")
    act = match.group("act").replace(" ", "")
    kind = "พ.ร.ก." if act in ("พ.ร.ก.", "พระราชกำหนด", "พรก", "พรก.") else "พ.ร.บ."
    return kind + match.group("name")


def _section(raw):
    return re.sub(r"\s+", "", raw)


def parse_law(law):
    """{(code, section)} cited in a judgment's `law` field, where codes run on
    without a separator ("ป.พ.พ. มาตรา 1382ป.วิ.พ. มาตรา 55"): every มาตรา
    belongs to the code named last before it."""
    law = (law or "").translate(THAI_DIGITS)
    codes = [(m.start(), canonical_code(m)) for m in CODE_RE.finditer(law)]
    out = set()
    for m in SECTION_RE.finditer(law):
        before = [code for pos, code in codes if pos < m.start()]
        if before:
            out.add((before[-1], _section(m.group(1))))
    return out


def parse_citations(text):
    """[(code or None, section)] the user named, in order, without repeats.
    A section's code is the one right after it ("มาตรา 341 แห่ง ป.อ."), else
    the last one before it in the text, else None (any code). Sections said
    to be approximate are left out."""
    text = (text or "").translate(THAI_DIGITS)
    codes = list(CODE_RE.finditer(text))
    found = []

    def add(start, end, raw):
        if APPROX_BEFORE_RE.search(text[:start]) or APPROX_AFTER_RE.match(text, end):
            return
        code = None
        for c in codes:
            if c.start() >= end and GLUE_RE.fullmatch(text[end:c.start()]):
                code = canonical_code(c)
                break
        if code is None:
            before = [c for c in codes if c.end() <= start]
            code = canonical_code(before[-1]) if before else None
        found.append((code, _section(raw)))

    taken_until = 0
    for m in SECTION_RE.finditer(text):
        if m.start() < taken_until:
            continue
        add(m.start(), m.end(1), m.group(1))
        end = m.end()
        while (more := MORE_RE.match(text, end)):
            add(more.start(1), more.end(1), more.group(1))
            end = more.end()
        taken_until = end
    for c in codes:  # "ป.อ. 341" -- a number straight after a code (not an act: "พ.ร.บ.... 2541" is a year)
        if c.group("act"):
            continue
        n = CODE_THEN_NUMBER_RE.match(text, c.end())
        if n and not APPROX_AFTER_RE.match(text, n.end()):
            found.append((canonical_code(c), _section(n.group(1))))
    seen, out = set(), []
    for cit in found:
        if cit not in seen:
            seen.add(cit)
            out.append(cit)
    return out


# What ties a section to the words before it, and what may follow its number.
_SECTION_TIE_RE = re.compile(r"(?:ตาม|ภายใต้|แห่ง|ใน|ของ)\s*$")
_PARAGRAPH_RE = re.compile(r"\s*(?:วรรค\s?(?:หนึ่ง|สอง|สาม|สี่|ห้า|แรก|ท้าย|สุดท้าย|\d+)|อนุมาตรา\s?\(?\d+\)?|\(\d+\))")
_LAW_FOLLOWS_RE = re.compile(r"\s*(?:แห่ง|ของ|ใน)?\s*(?=" + "|".join(p for p, _ in _CODE_ALIASES)
                             + r"|พ\.\s?ร\.|พระราช|พรบ|พรก|ประมวล|ประกาศ|กฎกระทรวง|รัฐธรรมนูญ)")


def drop_unasked_sections(text, asked):
    """`text` (an LLM's rewording of `asked`) without the มาตรา numbers that
    `asked` doesn't contain: a small model adds made-up ones ("มาตรา 345 แห่ง
    ประมวลกฎหมายอาญา" for defamation) and the search then follows them. Only
    the section goes; the name of the law and the rest of the text stay."""
    allowed = {_section(n) for n in re.findall(NUMBER, (asked or "").translate(THAI_DIGITS))}
    plain = text.translate(THAI_DIGITS)  # same length: positions match `text`
    cuts, taken_until = [], 0  # (start, end, what goes in between)
    for m in SECTION_RE.finditer(plain):
        if m.start() < taken_until:
            continue
        numbers, end = [_section(m.group(1))], m.end()
        while (more := MORE_RE.match(plain, end)):
            numbers.append(_section(more.group(1)))
            end = more.end()
        taken_until = end
        kept = [n for n in numbers if n in allowed]
        if len(kept) == len(numbers):
            continue
        if kept:  # "มาตรา 341 และ 345" when only 341 was asked
            cuts.append((m.start(), end, "มาตรา " + ", ".join(kept)))
            continue
        while (p := _PARAGRAPH_RE.match(plain, end)):
            end = p.end()
        start = m.start()
        law = _LAW_FOLLOWS_RE.match(plain, end)
        if law:  # "ตามมาตรา 345 แห่งประมวลกฎหมายอาญา" -> "ตามประมวลกฎหมายอาญา"
            end = law.end()
        elif (tie := _SECTION_TIE_RE.search(plain[:start])):
            start = tie.start()
        cuts.append((start, end, ""))
    for c in CODE_RE.finditer(plain):  # "ป.อ. 345"
        if c.group("act") or c.group("other"):
            continue
        n = CODE_THEN_NUMBER_RE.match(plain, c.end())
        if n and _section(n.group(1)) not in allowed:
            cuts.append((c.end(), n.end(), ""))
    for start, end, between in sorted(cuts, reverse=True):
        text = text[:start] + between + text[end:]
    return re.sub(r"\s{2,}", " ", text).strip()


def normalize_law_names(text):
    """The spellings of one law made alike ("ประมวลกฎหมายอาญา" / "ป.อ.",
    "พระราชบัญญัติ" / "พ.ร.บ.", "ม. 341" / "มาตรา 341", Thai digits), to
    compare texts typed by different people."""
    text = (text or "").translate(THAI_DIGITS)
    for pattern, key in _CODE_ALIASES:
        text = re.sub(pattern, key, text)
    text = re.sub(r"พระราชบัญญัติ|พ\.\s?ร\.\s?บ\.|พรบ\.?", "พ.ร.บ.", text)
    return re.sub(r"(?<![" + THAI_LETTERS + r"])ม\.\s*(?=\d)", "มาตรา", text)


def code_matches(asked, cited):
    """An act named by the user may be the start of its full name
    ("พ.ร.บ.คุ้มครองแรงงาน" for "พ.ร.บ.คุ้มครองแรงงาน(ฉบับที่2)..."); codes must match exactly."""
    if asked is None or asked == cited:
        return True
    return asked.startswith(("พ.ร.บ.", "พ.ร.ก.")) and cited.startswith(asked)


class LawIndex:
    """section -> code -> {docid}, built from the chunk index's meta (every
    chunk of a case carries the case's `law`). ~1-2 s for the full corpus."""

    def __init__(self, meta, docid_to_rows):
        self.by_section = {}
        for docid, rows in docid_to_rows.items():
            if not rows:
                continue
            for code, section in parse_law(meta[rows[0]].get("law")):
                self.by_section.setdefault(section, {}).setdefault(code, set()).add(docid)

    def docids_citing(self, citations):
        out = set()
        for asked, section in citations:
            for code, docids in self.by_section.get(section, {}).items():
                if code_matches(asked, code):
                    out |= docids
        return out


def cited_candidates(query, ctx, law_index, citations, k, exclude=(), year_range=None):
    """Up to k more candidates for `query`: cases citing any of `citations`
    that are not in `exclude` (docids already pooled), best sparse match to
    the query first, each as its best-matching chunk -- the same hit shape
    hybrid_retrieve returns, for the reranker to score with the rest.
    ctx: pipeline.RetrievalContext with sparse + chunk_dense (embeddings loaded)."""
    citing = law_index.docids_citing(citations) - set(exclude)
    if not citing or k <= 0:
        return []
    sparse = ctx.sparse
    if getattr(law_index, "_positions_for", None) is not sparse.docids:
        law_index._positions = {d: i for i, d in enumerate(sparse.docids)}
        law_index._positions_for = sparse.docids
    keep = np.zeros(len(sparse.docids), dtype=bool)
    keep[[law_index._positions[d] for d in citing if d in law_index._positions]] = True
    year_range = normalize_year_range(year_range)
    if year_range is not None:
        keep &= sparse.year_keep_mask(year_range, ctx.chunk_dense.doc_year())
    docids = sparse.ranked_docids(query, k=k, keep=keep)
    if not docids:
        return []
    query_emb = ctx.chunk_dense.encode_query(query)
    hits = []
    for docid in docids:
        hit = ctx.chunk_dense.best_chunk_for_doc(query_emb, docid)
        if hit is not None:
            hits.append(dict(hit, score=0.0, cited=True))
    return hits

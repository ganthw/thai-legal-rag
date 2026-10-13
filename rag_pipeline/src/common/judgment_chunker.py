"""
Structure-aware chunking of a Supreme Court judgment's `long_text`
(replaces the plain crfcut greedy packing in thai_text.chunk_long_text).

Thai ฎีกา bodies follow a fixed procedural arc, so instead of breaking at
whatever space falls near 1000 chars, the text is first split into
sections at stage markers:

    facts         โจทก์ฟ้อง..., จำเลยให้การ...        (pleadings)
    trial_court   ศาลชั้นต้น/ศาลเดิม/ศาลแรงงาน... พิพากษา
    appeal_court  ศาลอุทธรณ์... พิพากษา
    supreme_court ศาลฎีกาวินิจฉัยว่า / มีปัญหาต้องวินิจฉัย / ปัญหาต่อไปมีว่า
    verdict       (จึง)พิพากษายืน/แก้/กลับ/ยก   (final operative part)

Stages only move forward, so a quoted "ศาลชั้นต้นพิพากษา" inside the
Supreme Court's reasoning does not reopen the trial-court section.
Markers within the same stage (e.g. a second "ปัญหาต่อไปมีว่า") become
preferred break points rather than new sections.

Each section is then packed into ~CHUNK_CHAR_TARGET-char chunks (balanced,
so no tiny tail chunk), with overlap only *within* a section, and never
breaking right after a citation prefix (มาตรา / พ.ศ. / ป.พ.พ. / ฉบับที่ ...)
or right before a number.
"""
import math
import re

from pythainlp.tokenize import sent_tokenize

# --- stage markers ---------------------------------------------------------

_TRIAL_COURTS = (r"ศาล(?:ชั้นต้น|เดิม|แพ่ง|อาญา|จังหวัด|แขวง|แรงงาน|ภาษีอากร|"
                 r"ทรัพย์สินทางปัญญา|ล้มละลาย|เยาวชน|คดีเด็ก|ปกครอง)")
_COURT_VERB = r"(?:พิพากษา|ฟังข้อเท็จจริง|ฟังว่า|เห็นว่า|วินิจฉัย|ไต่สวน|มีคำสั่ง|สั่ง|ตรวจ|พิจารณาแล้ว|ตัดสิน)"

STAGES = ["facts", "trial_court", "appeal_court", "supreme_court", "verdict"]

MARKERS = [
    (0, re.compile(r"(?:คดีนี้)?โจทก์(?:ทั้ง\S{1,6}?|ที่ \d+)?\s?ฟ้อง|ผู้ร้อง(?:ทั้ง\S{1,6}?)?ยื่นคำร้อง|"
                   r"จำเลย(?:ทั้ง\S{1,6}?|ที่ \d+)?\s?ให้การ|คดีสืบเนื่อง")),
    (1, re.compile(_TRIAL_COURTS + r"[^\n]{0,40}?" + _COURT_VERB)),
    (2, re.compile(r"ศาลอุทธรณ์[^\n]{0,40}?(?:พิพากษา|ฟังข้อเท็จจริง|ฟังว่า|เห็นว่า|วินิจฉัย|มีคำสั่ง|สั่ง|ตรวจ|ตัดสิน)")),
    (3, re.compile(r"ศาลฎีกา[^\n]{0,40}?(?:วินิจฉัย|เห็นว่า|ตรวจสำนวน|ฟังข้อเท็จจริง|ฟังว่า|ตัดสิน|พิเคราะห์)|"
                   r"(?:คดี)?มีปัญหา(?:ที่)?ต้องวินิจฉัย|"
                   r"ปัญหา(?:ต่อไป|ข้อต่อไป|ประการต่อไป|ข้อสุดท้าย|ที่ต้องวินิจฉัย|ต้องวินิจฉัย)|"
                   r"ข้อเท็จจริง(?:รับฟังได้|ฟังได้)(?:เป็น)?ยุติ")),
]
VERDICT_RE = re.compile(r"(?:จึง|อาศัยเหตุดัง\S{0,20}?\s?)?พิพากษา(?:ยืน|แก้|กลับ|ยก)")
# a verdict marker that's really a lower court's ruling being quoted
_LOWER_COURT_BEFORE = re.compile(r"ศาล(?:ชั้นต้น|อุทธรณ์|เดิม|แพ่ง|อาญา|แรงงาน|ภาษีอากร|จังหวัด)[^\n]{0,30}$")

# --- citation-safe boundaries ---------------------------------------------

# never end a chunk/sentence with one of these (the cited number follows)
BAD_END_RE = re.compile(
    r"(?:มาตรา|ม\.|พ\.ศ\.|ป\.[ก-ฮ.]{1,8}\.?|พ\.ร\.[บก]\.|ฉบับที่|เลขที่|ฎีกาที่|คดีหมายเลข\S*|"
    r"ที่|ข้อ|วรรค\S{0,8}|อนุมาตรา|ประกอบ|และ|หรือ|ตาม|แห่ง|จำนวน|ของ|,|\(|/)\s*$")
# never start a chunk/sentence with one of these (it continues a citation/number)
BAD_START_RE = re.compile(r"^\s*(?:[\d๐-๙(/.,)]|วรรค|อนุมาตรา|ประกอบ|ถึง|ฉบับที่|บาท)")
CITATION_START_RE = BAD_START_RE  # exported for chunk-quality metrics


def bad_boundary(left, right):
    return bool(BAD_END_RE.search(left) or BAD_START_RE.match(right))


# --- section splitting -----------------------------------------------------

def _find_sections(text):
    """[(stage, start, end)] covering text, stages non-decreasing."""
    hits = []
    for stage, rx in MARKERS:
        for m in rx.finditer(text):
            hits.append((m.start(), stage))
    hits.sort()

    cuts = [(0, 0)]      # (pos, stage); text before first marker counts as facts
    sub_breaks = []      # same-stage markers -> preferred break points
    cur = 0
    for pos, stage in hits:
        if pos == 0:
            cuts[0] = (0, stage)
            cur = stage
            continue
        if stage > cur:
            cuts.append((pos, stage))
            cur = stage
        elif stage == cur:
            sub_breaks.append(pos)

    # verdict: last (จึง)พิพากษา... after the supreme-court section starts,
    # that isn't a lower court's ruling being recounted
    if cur == 3:
        sup_start = cuts[-1][0]
        for m in reversed(list(VERDICT_RE.finditer(text, sup_start + 1))):
            if not _LOWER_COURT_BEFORE.search(text[max(0, m.start() - 60):m.start()]):
                cuts.append((m.start(), 4))
                break

    sections = []
    for i, (pos, stage) in enumerate(cuts):
        end = cuts[i + 1][0] if i + 1 < len(cuts) else len(text)
        if end > pos:
            sections.append([stage, pos, end])
    return sections, sub_breaks


def _merge_run(run, text, min_chars):
    """Fold sections shorter than min_chars into the next one (or the
    previous one, for the last section) within one run."""
    i = 0
    while i < len(run) and len(run) > 1:
        labels, a, b = run[i]
        if len(text[a:b].strip()) >= min_chars:
            i += 1
            continue
        if i + 1 < len(run):
            nxt = run[i + 1]
            run[i + 1] = [labels + nxt[0], a, nxt[2]]
        else:
            prv = run[i - 1]
            run[i - 1] = [prv[0] + labels, prv[1], b]
        del run[i]
    return run


def _merge_small_sections(sections, text, min_chars):
    """Fold small sections into neighbours, but keep the Supreme Court
    pivot as a chunk boundary: lower-court history (facts/trial/appeal)
    and the Supreme Court's own part (reasoning/verdict) are merged
    separately, and only joined if one side is itself too small.
    Returns [([(label, n_chars)], start, end)]."""
    out = [[[(STAGES[s], b - a)], a, b] for s, a, b in sections]
    before = _merge_run([x for x in out if x[0][0][0] not in ("supreme_court", "verdict")], text, min_chars)
    after = _merge_run([x for x in out if x[0][0][0] in ("supreme_court", "verdict")], text, min_chars)
    if before and after:
        # a looser floor across the pivot: a 200-char lower-court summary is
        # still worth its own chunk rather than diluting the reasoning chunk
        pivot_min = min_chars // 2
        if (len(text[after[0][1]:after[-1][2]].strip()) < pivot_min
                or len(text[before[0][1]:before[-1][2]].strip()) < pivot_min):
            return _merge_run(before + after, text, min_chars)
    return before + after


# --- sentence units + packing ---------------------------------------------

def _units(text, a, b, sub_breaks):
    """Sentence-ish units [(start, end)] for text[a:b], via crfcut, with
    forced breaks at same-stage markers, then rejoined wherever a break
    would split a citation."""
    seg = text[a:b]
    raw = []
    pos = 0
    for s in sent_tokenize(seg, engine="crfcut"):
        i = seg.find(s, pos)
        if i < 0:
            continue
        raw.append([a + i, a + i + len(s)])
        pos = i + len(s)
    if not raw:
        return [(a, b)]
    # make units contiguous (whitespace between crfcut sentences goes to the left unit)
    raw[0][0] = a
    for k in range(len(raw) - 1):
        raw[k][1] = raw[k + 1][0]
    raw[-1][1] = b

    # forced breaks at sub-section markers
    breaks = sorted(p for p in sub_breaks if a < p < b)
    units = []
    for s, e in raw:
        inner = [p for p in breaks if s < p < e]
        prev = s
        for p in inner:
            units.append([prev, p])
            prev = p
        units.append([prev, e])

    # rejoin citation-splitting boundaries (but keep forced sub-breaks)
    forced = set(breaks)
    merged = [units[0]]
    for s, e in units[1:]:
        ps, pe = merged[-1]
        if s not in forced and bad_boundary(text[ps:pe], text[s:e]):
            merged[-1][1] = e
        else:
            merged.append([s, e])
    return [tuple(u) for u in merged]


def _split_long_unit(text, s, e, target):
    """A run-on unit far longer than target: cut at the space nearest each
    target-sized step that isn't a citation boundary; char cut as last resort."""
    pieces = []
    while e - s > target * 1.5:
        ideal = s + target
        cut = None
        for delta in range(0, int(target * 0.4)):
            for p in (ideal - delta, ideal + delta):
                if s < p < e and text[p - 1].isspace() and not text[p].isspace() \
                        and not bad_boundary(text[s:p], text[p:e]):
                    cut = p
                    break
            if cut:
                break
        hard = cut is None
        cut = cut or ideal
        pieces.append((s, cut, hard))
        s = cut
    pieces.append((s, e, False))
    return pieces


def _pack(text, units, target, overlap):
    """Balanced greedy packing of units into chunks [(start, end, hard)]."""
    s0, e0 = units[0][0], units[-1][1]
    total = e0 - s0
    if total <= target * 1.3:
        return [(s0, e0, False)]

    flat = []
    for s, e in units:
        if e - s > target * 1.5:
            flat.extend(_split_long_unit(text, s, e, target))
        else:
            flat.append((s, e, False))

    n = math.ceil(total / target)
    per = total / n
    chunks = []
    cur = []
    cur_new = 0
    for u in flat:
        cur.append(u)
        cur_new += u[1] - u[0]
        if cur_new >= per:
            chunks.append((cur[0][0], cur[-1][1], any(x[2] for x in cur)))
            # carry the last unit(s) up to `overlap` chars into the next chunk
            carry, clen = [], 0
            for x in reversed(cur):
                if clen + (x[1] - x[0]) > overlap:
                    break
                carry.insert(0, x)
                clen += x[1] - x[0]
            cur, cur_new = carry, 0
    if cur_new > 0:
        tail_new = cur_new
        if chunks and tail_new < per * 0.35:
            # fold a small tail into the previous chunk instead of emitting a stub
            ps, _, ph = chunks[-1]
            chunks[-1] = (ps, cur[-1][1], ph or any(x[2] for x in cur))
        else:
            chunks.append((cur[0][0], cur[-1][1], any(x[2] for x in cur)))
    return chunks


def chunk_judgment(text, char_target=1000, char_overlap=150, min_section_chars=300):
    """long_text -> list of dicts: text, char_start, char_end, section
    (primary label), sections (all labels covered), part (k-th chunk of
    its section, 1-based), n_parts, hard_split."""
    if not text or not text.strip():
        return []
    sections, sub_breaks = _find_sections(text)
    sections = _merge_small_sections(sections, text, min_section_chars)

    out = []
    for labels, a, b in sections:
        # strip leading/trailing whitespace from the section span
        while a < b and text[a].isspace():
            a += 1
        while b > a and text[b - 1].isspace():
            b -= 1
        if a >= b:
            continue
        units = _units(text, a, b, sub_breaks)
        packed = _pack(text, units, char_target, char_overlap)
        # for merged sections, the label covering the most text wins
        primary = max(labels, key=lambda x: x[1])[0]
        uniq = list(dict.fromkeys(l for l, _ in labels))
        for k, (s, e, hard) in enumerate(packed, 1):
            chunk_text = text[s:e].strip()
            if not chunk_text:
                continue
            out.append({
                "text": chunk_text, "char_start": s, "char_end": e,
                "section": primary, "sections": uniq,
                "part": k, "n_parts": len(packed), "hard_split": hard,
            })
    return out

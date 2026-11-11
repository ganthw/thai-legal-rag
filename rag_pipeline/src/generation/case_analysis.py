"""
A user's case file compared with Supreme Court precedents.

A whole case file is far longer than typhoon 4B's context, so it is
summarized map-reduce style first: the case's chunks are packed into
batches of ~MAP_CHARS, the LLM notes each batch's facts, claims, issues and
cited sections (map), and one more call merges the notes into a summary --
case type, the facts as prose, the disputed issues phrased as search
queries, the sections (reduce). A case that fits one batch skips the map.
A case longer than MAX_BATCHES is read from its start and its end,
skipping the middle (a report's conclusion is at its end).
The issues (plus the facts) are then searched in the judgments index, and
the comparison is written in two calls, as one call's output cap (2048
tokens on the worker) is too little for all of it in Thai: each precedent
against the case first, then -- reading that -- the outlook per issue and
the facts worth checking.

The LLM is passed in as llm_json(prompt, max_tokens, source) -> dict, so
this module stays testable without one.

    batches(chunks)                         -> ([text], truncated)
    summarize(texts, llm_json, on_progress) -> summary dict
    search_queries(summary)                 -> [query]
    interleave(results_per_query, k)        -> the precedents to compare, every issue represented
    build_compare_prompts(summary, passages) -> (precedents prompt, outlook prompt template)
"""
from concurrent.futures import ThreadPoolExecutor

MAP_CHARS = 6000        # per map call; ~2.5k tokens of Thai, well inside the 16k Ollama / 32k vLLM context
MAX_BATCHES = 24        # ~144k chars read; a longer case keeps its start and end, skipping the middle (reported as truncated)
TAIL_SHARE = 1 / 3      # of MAX_BATCHES, taken from the end of a case that is too long
NOTE_CHARS = 1500       # per map note fed to the reduce call: 24 notes ~ 19k tokens, inside the 32k vLLM context
MAP_WORKERS = 8         # the worker takes 8 jobs at once (vLLM batches them: 8 map calls ~ 55 s); Ollama just queues them
MAP_MAX_TOKENS = 2048     # the worker's cap; 1500 still cut ~1 in 8 notes of dense judgment text off mid-JSON
SUMMARY_MAX_TOKENS = 2048
COMPARE_MAX_TOKENS = 2048  # per comparison call: the worker's cap (worker/llm.py MAX_NEW_TOKENS)
MAX_ISSUE_QUERIES = 4   # + one query from the facts = at most 5 searches
FACTS_QUERY_CHARS = 500
PRECEDENT_HEADNOTE_CHARS = 700
PRECEDENT_MATCH_CHARS = 600

MAP_PROMPT = """คุณเป็นผู้ช่วยนักกฎหมายไทย อ่านเอกสารส่วนหนึ่งจากสำนวนคดี (ช่วงที่ {part} จาก {total})
แล้วจดเฉพาะสิ่งที่ปรากฏในเอกสารช่วงนี้ ห้ามเดาหรือเติมข้อมูลที่ไม่มี
จดให้กระชับ: หัวข้อละไม่เกิน 6 รายการ รายการละหนึ่งประโยคสั้นๆ ข้อความที่ซ้ำกันให้จดครั้งเดียว

- facts: ข้อเท็จจริงสำคัญ (ใครทำอะไร เมื่อไร เกี่ยวกับทรัพย์/สัญญา/การกระทำใด)
- claims: สิ่งที่คู่ความกล่าวอ้าง ขอให้ศาลบังคับ หรือต่อสู้
- issues: ประเด็นข้อกฎหมายหรือข้อเท็จจริงที่โต้แย้งกัน
- laws: ตัวบทกฎหมายที่อ้างถึง เช่น "ป.พ.พ. มาตรา 574" (ข้อของสัญญาไม่ใช่มาตรา ให้จดไว้ใน facts)
ถ้าช่วงนี้มีข้อสรุป ผลการพิจารณา หรือความเห็นของผู้พิจารณา ให้จดไว้ใน facts ด้วย

เอกสาร:
{text}

ตอบเป็น JSON เท่านั้นในรูปแบบ (รายการละสั้นๆ ถ้าไม่มีให้ใช้ []):
{{"facts": ["..."], "claims": ["..."], "issues": ["..."], "laws": ["..."]}}"""

SUMMARY_PROMPT = """คุณเป็นผู้ช่วยนักกฎหมายไทย จาก{material_kind}ด้านล่าง ให้สรุปสำนวนคดีนี้เพื่อใช้ค้นคำพิพากษาศาลฎีกาที่ใกล้เคียง
ใช้เฉพาะข้อมูลที่ปรากฏ ห้ามเดาหรือเติมข้อเท็จจริงใหม่

- case_type: ประเภทคดี เช่น "แพ่ง - ผิดสัญญาเช่าซื้อ" หรือ "อาญา - ลักทรัพย์"
- facts: ข้อเท็จจริงของคดีเป็นร้อยแก้ว 3-8 ประโยค รวมข้อสรุป ผลการพิจารณา หรือคำวินิจฉัยท้ายสำนวน (ถ้ามี)
- issues: ประเด็นที่ต้องวินิจฉัย ไม่เกิน {max_issues} ประเด็น แต่ละประเด็นเขียนเป็นประโยคที่สมบูรณ์ในตัวเอง
  ใส่ข้อเท็จจริงสำคัญที่เกี่ยวกับประเด็นนั้น และใช้ถ้อยคำทางกฎหมาย เพื่อใช้เป็นคำค้นได้ทันที
  ห้ามใส่ชื่อบุคคล ชื่อบริษัท เลขคดี วันที่ หรือเลขข้อสัญญา ให้ใช้คำว่า โจทก์ จำเลย ผู้เช่าซื้อ ผู้ค้ำประกัน ฯลฯ
  และบรรยายเนื้อหาของข้อสัญญาแทนเลขข้อ ให้ครอบคลุมทุกเรื่องที่คู่ความโต้แย้งกัน
- laws: ตัวบทกฎหมายที่อ้างถึงในสำนวน ไม่เกิน 8 รายการที่สำคัญที่สุด เช่น "ป.พ.พ. มาตรา 574" (ข้อของสัญญาไม่ใช่มาตรา ห้ามใส่ในช่องนี้)

{material}

ตอบเป็น JSON เท่านั้นในรูปแบบ:
{{"case_type": "...", "facts": "...", "issues": ["...", "..."], "laws": ["..."]}}"""

COMPARE_CONTEXT = """คุณเป็นผู้ช่วยนักกฎหมายไทย เปรียบเทียบสำนวนคดีของผู้ใช้กับคำพิพากษาศาลฎีกาที่ค้นมาด้านล่าง
ใช้เฉพาะข้อมูลในสรุปสำนวนและคำพิพากษาที่ให้มา ห้ามแต่งเลขคดี มาตรา หรือข้อเท็จจริงที่ไม่ปรากฏ
อ้างหมายเลขคำพิพากษา [1],[2],... ทุกครั้งที่ใช้ข้อมูลจากคำพิพากษานั้น

สรุปสำนวนของผู้ใช้
ประเภทคดี: {case_type}
ข้อเท็จจริง: {facts}
ประเด็น:
{issues}
กฎหมายที่อ้าง: {laws}

คำพิพากษาศาลฎีกาที่ค้นพบ:
{precedents}

ในคำพิพากษา "โจทก์" และ "จำเลย" คือคู่ความของคดีนั้น ไม่ใช่คู่ความในสำนวนของผู้ใช้ ให้เทียบตามบทบาท (เช่น ผู้เช่าซื้อ ผู้ให้เช่าซื้อ)
"""

PRECEDENTS_TASK = """เขียนเป็นภาษาไทยในรูปแบบ Markdown เฉพาะหัวข้อนี้หัวข้อเดียว ให้กระชับ
## ฎีกาที่ใกล้เคียง
แต่ละเรื่องที่เกี่ยวข้องจริง ให้มีหัวข้อย่อย "### [n] ฎีกาที่ ..." แล้วเขียนสั้นๆ อย่างละ 1-2 ประโยค: ประเด็นที่ตรงกับสำนวน,
ข้อเท็จจริงที่คล้ายกัน, ข้อเท็จจริงที่ต่างกัน และหลักที่ศาลวางไว้ เรื่องที่ไม่เกี่ยวข้องกับสำนวนให้รวมไว้บรรทัดเดียวท้ายหัวข้อนี้ว่าไม่เกี่ยวข้องเพราะอะไร"""

OUTLOOK_TASK = """การเปรียบเทียบรายฎีกาที่เขียนไว้แล้ว:
{comparison}

เขียนต่อจากข้างต้นเป็นภาษาไทยในรูปแบบ Markdown เฉพาะสองหัวข้อนี้ (ห้ามเขียนการเปรียบเทียบรายฎีกาซ้ำ)
## แนวโน้มต่อสำนวนนี้
ไล่ตามประเด็นของสำนวน ประเด็นละ 1-2 ประโยค ว่าหลักจากฎีกาข้างต้นน่าจะส่งผลต่อสำนวนนี้อย่างไร ถ้าไม่มีฎีกาที่ตอบประเด็นใด ให้บอกตรงๆ
## ข้อเท็จจริงที่ควรตรวจสอบเพิ่ม
ไม่เกิน 4 ข้อ: สิ่งที่สำนวนยังไม่ชัดแต่มีผลต่อการเทียบกับฎีกา"""

def batches(chunks, map_chars=MAP_CHARS, max_batches=MAX_BATCHES):
    """chunks: the case's chunks in reading order ({filename, page, text}).
    Packs them into texts of ~map_chars, each chunk headed by where it is
    from. Returns ([text], truncated) -- truncated when batches were left out.
    A case longer than max_batches keeps its beginning and its END and skips
    the middle: a report's conclusion (the committee's findings, the
    judgment asked for) sits at the end, so reading only the start lost it."""
    out, cur = [], []
    size = 0
    for c in chunks:
        where = c.get("filename") or ""
        if c.get("page"):
            where += f" หน้า {c['page']}"
        piece = f"[{where}]\n{c['text']}" if where else c["text"]
        if cur and size + len(piece) > map_chars:
            out.append("\n\n".join(cur))
            cur, size = [], 0
        cur.append(piece)
        size += len(piece) + 2
    if cur:
        out.append("\n\n".join(cur))
    if len(out) <= max_batches:
        return out, False
    tail = max(1, round(max_batches * TAIL_SHARE))
    head = max_batches - tail
    return out[:head] + out[-tail:], True


def _strings(value, limit=None):
    """A JSON field that should be a list of strings, cleaned; anything else -> []."""
    if isinstance(value, str):
        value = [value]
    if not isinstance(value, list):
        return []
    items = [v.strip() for v in value if isinstance(v, str) and v.strip()]
    return items[:limit] if limit else items


LAW_CODE_WORDS = ("ประมวล", "ป.พ.พ", "ป.อ", "ป.วิ", "พ.ร.บ", "พระราชบัญญัติ", "พระราชกำหนด", "รัฐธรรมนูญ", "กฎกระทรวง")


def _is_statute(item):
    """False for a contract clause the model filed as a law ("สัญญาเช่าซื้อ มาตรา 12"), despite being told not to."""
    return "สัญญา" not in item or any(w in item for w in LAW_CODE_WORDS)


def format_note(note, part):
    lines = [f"บันทึกช่วงที่ {part}:"]
    for key, label in (("facts", "ข้อเท็จจริง"), ("claims", "ข้ออ้าง/คำขอ"), ("issues", "ประเด็น"), ("laws", "กฎหมาย")):
        items = _strings(note.get(key) if isinstance(note, dict) else None)
        if items:
            lines.append(f"- {label}: " + "; ".join(items))
    text = "\n".join(lines)
    return text[:NOTE_CHARS] + (" …" if len(text) > NOTE_CHARS else "")


def summarize(texts, llm_json, on_progress=None, workers=MAP_WORKERS):
    """Summary dict {case_type, facts, issues, laws} of the case's batch
    texts. on_progress(done, total) after each map call. A map call that
    fails is skipped (its part is missing from the summary, not the whole
    analysis); a failed reduce raises, as there is nothing to search with."""
    if not texts:
        raise ValueError("no text to summarize")
    if len(texts) == 1:
        material_kind, material = "เอกสารในสำนวน", "เอกสาร:\n" + texts[0]
    else:
        def note(i):
            try:
                return llm_json(MAP_PROMPT.format(part=i + 1, total=len(texts), text=texts[i]), MAP_MAX_TOKENS,
                                "case_map")
            except Exception as e:  # noqa: BLE001 -- one unreadable part shouldn't sink the summary
                print(f"[case-analysis] map call {i + 1}/{len(texts)} failed: {e}")
                return None

        notes, done = [None] * len(texts), 0
        with ThreadPoolExecutor(max_workers=workers) as pool:
            futures = {pool.submit(note, i): i for i in range(len(texts))}
            for future in futures:  # in order, so progress counts up as parts finish
                notes[futures[future]] = future.result()
                done += 1
                if on_progress:
                    on_progress(done, len(texts))
        kept = [format_note(n, i + 1) for i, n in enumerate(notes) if isinstance(n, dict)]
        if not kept:
            raise RuntimeError("สรุปเอกสารในสำนวนไม่สำเร็จ")
        material_kind, material = "บันทึกที่จดจากเอกสารแต่ละช่วงในสำนวน", "\n\n".join(kept)
    out = llm_json(SUMMARY_PROMPT.format(material_kind=material_kind, material=material,
                                         max_issues=MAX_ISSUE_QUERIES), SUMMARY_MAX_TOKENS, "case_summary")
    if not isinstance(out, dict):
        raise RuntimeError("สรุปสำนวนไม่สำเร็จ: คำตอบของโมเดลอ่านไม่ได้")
    summary = {"case_type": out.get("case_type").strip() if isinstance(out.get("case_type"), str) else "",
               "facts": out.get("facts").strip() if isinstance(out.get("facts"), str) else "",
               "issues": _strings(out.get("issues"), MAX_ISSUE_QUERIES),
               "laws": [x for x in _strings(out.get("laws")) if _is_statute(x)]}
    if not summary["facts"] and not summary["issues"]:
        raise RuntimeError("สรุปสำนวนไม่สำเร็จ: ไม่พบข้อเท็จจริงหรือประเด็น")
    return summary


def search_queries(summary):
    """What to search the judgments with: each issue on its own, plus the
    facts as a fact-pattern query (case type first, so it carries the area of law)."""
    queries = list(summary["issues"][:MAX_ISSUE_QUERIES])
    facts = summary["facts"]
    if facts:
        if len(facts) > FACTS_QUERY_CHARS:
            cut = facts.rfind(" ", 0, FACTS_QUERY_CHARS)
            facts = facts[:cut if cut > FACTS_QUERY_CHARS // 2 else FACTS_QUERY_CHARS]
        queries.append(f"{summary['case_type']} {facts}".strip())
    return queries


def interleave(results_per_query, k):
    """Up to k results, taking each query's best, then each one's second
    best, and so on -- so every issue gets its own precedents instead of the
    one whose matches the reranker scores a hair higher taking every slot
    (its scores sit near 1.0 for all of them). A judgment is kept once
    (also when it's in the corpus twice under different docids)."""
    out, seen = [], set()
    for rank in range(max((len(r) for r in results_per_query), default=0)):
        for results in results_per_query:
            if rank < len(results) and results[rank]["case_number"] not in seen:
                seen.add(results[rank]["case_number"])
                out.append(results[rank])
                if len(out) == k:
                    return out
    return out


def format_precedents(passages):
    """[n] blocks: the case's headnote (the principle the court laid down)
    and the part that matched this case file."""
    lines = []
    for i, p in enumerate(passages, 1):
        lines.append(f"[{i}] คำพิพากษาศาลฎีกาที่ {p['case_number']} ({p['year']})")
        if p.get("law"):
            lines.append(f"    กฎหมายที่เกี่ยวข้อง: {p['law']}")
        headnote = (p.get("short_text") or "").strip()
        if headnote:
            lines.append(f"    สาระสำคัญ: {headnote[:PRECEDENT_HEADNOTE_CHARS]}")
        match = (p.get("text") or "").strip()
        if match and match[:200] not in headnote:
            lines.append(f"    ส่วนที่ตรงกับสำนวน: {match[:PRECEDENT_MATCH_CHARS]}")
    return "\n".join(lines)


def build_compare_prompts(summary, passages):
    """(the prompt comparing each precedent, and a function comparison ->
    the prompt for the outlook + facts to check, which reads that comparison)."""
    issues = "\n".join(f"{i}. {q}" for i, q in enumerate(summary["issues"], 1)) or "(ไม่ได้ระบุ)"
    context = COMPARE_CONTEXT.format(case_type=summary["case_type"] or "(ไม่ได้ระบุ)",
                                     facts=summary["facts"] or "(ไม่ได้ระบุ)", issues=issues,
                                     laws=", ".join(summary["laws"]) or "(ไม่ได้ระบุ)",
                                     precedents=format_precedents(passages))
    return context + "\n" + PRECEDENTS_TASK, lambda comparison: context + "\n" + OUTLOOK_TASK.format(
        comparison=comparison.strip() or "(ไม่มี)")

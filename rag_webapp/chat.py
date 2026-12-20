"""
Chat page logic: a conversational, modular RAG.

Per message:
  1. router (module "router"): the LLM reads the conversation and the cases
     the latest search found, decides whether this message needs a fresh
     case search or can be answered from those cases, and if so rewrites it
     into a self-contained search query (follow-ups like "แล้วถ้าเป็นที่ดิน
     มือเปล่าล่ะ" would retrieve nothing useful as-is). Router off = always
     search, with the message as typed.
  2. decomposition (module "decompose"): split the query into sub-issues,
     each searched on its own -- the Advanced RAG + Decomposition card's approach.
  3. retrieval per (sub-)query over the chunk index: dense only, or hybrid
     sparse+dense (module "hybrid"), optionally cross-encoder reranked
     (module "rerank"); pooled by best score per case, cut to top-k.
  4. generation with the recent conversation + the cases found. A message
     that doesn't search reuses the cases from the latest search in the
     conversation, so "อธิบายข้อ [2] เพิ่ม" still has its source text.

All switches off = Naive RAG; hybrid+rerank = Advanced; hybrid+rerank+decompose =
Advanced + Decomposition (the 4th card, once called Modular). Ollama and the retrievers are passed in, so this module stays
testable without models.
"""
import json
import re
import unicodedata

from generation.prompts import format_context_block

MODULE_KEYS = ("router", "decompose", "hybrid", "rerank")
DEFAULT_MODULES = {"router": True, "decompose": True, "hybrid": True, "rerank": True}
DEFAULT_TOP_K = 5
SINGLE_QUERY_RERANK_POOL = 40   # Advanced RAG's pool
MULTI_QUERY_RERANK_POOL = 20    # per sub-query: a rerank pass runs once per sub-query, so a lighter pool each
REPEAT_SLACK = 5                # extra results fetched so dropped repeats can be replaced (drop_repeats)
REPEAT_SIMILARITY = 0.9         # headnotes this alike (same case number) = one judgment stored twice
REPEAT_COMPARE_CHARS = 1500     # of each headnote, whitespace removed
HISTORY_TURNS = 6               # messages of conversation shown to the router / generator
HISTORY_CHARS = 1500            # per message, so one long answer can't flood the prompt
NEW_CHAT_TITLE = "แชทใหม่"

ROUTER_PROMPT = """คุณเป็นตัวคัดกรองของแชทบอทกฎหมายที่ค้นคำพิพากษาศาลฎีกาไทยได้
อ่านบทสนทนา คำพิพากษาที่ค้นมาแล้ว และข้อความล่าสุดของผู้ใช้ แล้วตัดสินว่าต้องค้นคำพิพากษาใหม่หรือไม่

ระบบนี้ตอบเรื่องกฎหมายได้จากคำพิพากษาเท่านั้น ถ้าไม่ค้นใหม่ ระบบจะตอบจาก "คำพิพากษาที่ค้นมาแล้ว" ด้านล่าง

ต้องค้นใหม่ เมื่อ:
- เป็นคำถามเกี่ยวกับกฎหมาย สิทธิ หน้าที่ ความรับผิด หรือข้อพิพาท และยังไม่มีคำพิพากษาที่ค้นมาแล้ว
  (แม้จะดูเป็นคำถามทั่วไปก็ตาม)
- ขยับไปประเด็นกฎหมายใหม่ หรือเปลี่ยนข้อเท็จจริงจนคำพิพากษาที่ค้นมาแล้วไม่ได้พูดถึง
ไม่ต้องค้น เมื่อ:
- ถามต่อในประเด็นเดิม และคำพิพากษาที่ค้นมาแล้วน่าจะตอบได้ เช่น ขอรายละเอียด เงื่อนไข เหตุผลของศาล
  หรือผลของคดีที่อ้างไปแล้ว หรือถามว่าคดีเหล่านั้นใช้กับกรณีที่ผู้ใช้เล่ามาได้ไหม
- ทักทาย ขอบคุณ คุยเล่น ถามเกี่ยวกับตัวผู้ช่วย หรือขอให้สรุป แปล เรียบเรียงคำตอบก่อนหน้า
ถ้าเป็นคำถามกฎหมายแต่ไม่แน่ใจว่าคำพิพากษาที่ค้นมาแล้วครอบคลุมหรือไม่ ให้ค้น

ถ้าต้องค้น ให้เขียน "query" เป็นคำถามที่สมบูรณ์ในตัวเอง แทนคำสรรพนามและบริบทจากบทสนทนาให้ครบ
เพื่อใช้ค้นคำพิพากษาได้โดยไม่ต้องอ่านบทสนทนา
- ถ้าผู้ใช้ค่อยๆ เล่ารายละเอียดเพิ่มเกี่ยวกับเรื่องเดิม ให้รวมรายละเอียดทุกข้อที่ผู้ใช้เล่ามาไว้ใน query
- คงเลขมาตรา เลขคดี ชื่อกฎหมาย และตัวเลขที่ผู้ใช้พิมพ์ (เช่น จำนวนเงิน ระยะเวลา) ไว้ตามเดิม ห้ามตัดทิ้งหรือแก้
- ห้ามเติมเลขมาตราหรือชื่อกฎหมายที่ผู้ใช้ไม่ได้พิมพ์เอง (ถ้าไม่แน่ใจ ให้บรรยายเรื่องแทน)
- "ฎีกาที่ 52/2567" หรือ "ฎ.52/2567" คือเลขที่คำพิพากษาศาลฎีกา ไม่ใช่กฎหมาย

บทสนทนาก่อนหน้า:
{history}

คำพิพากษาที่ค้นมาแล้วในบทสนทนานี้:
{sources}

ข้อความล่าสุดของผู้ใช้: {message}

ตอบเป็น JSON เท่านั้นในรูปแบบ:
{{"need_retrieval": true, "query": "...", "reason": "เหตุผลสั้นๆ"}}"""

CHAT_PROMPT = """คุณเป็นผู้ช่วยด้านกฎหมายไทยในบทสนทนาต่อเนื่อง
{instructions}

บทสนทนาก่อนหน้า:
{history}

{context_section}ข้อความล่าสุดของผู้ใช้: {message}

ตอบเป็นภาษาไทย กระชับ ชัดเจน"""

WITH_CONTEXT_INSTRUCTIONS = """ตอบเรื่องกฎหมายโดยอ้างอิงจากคำพิพากษาศาลฎีกาในเอกสารอ้างอิงด้านล่างเท่านั้น
ห้ามอ้างอิงมาตรากฎหมายหรือคำพิพากษาที่ไม่ปรากฏในเอกสารอ้างอิง
หากเอกสารไม่เพียงพอต่อการตอบ ให้ระบุตรงๆ ว่า "ข้อมูลที่มีไม่เพียงพอ"
คำพิพากษาแต่ละฉบับมีปี พ.ศ. กำกับ ฎีกาที่เก่ามากอาจใช้ตัวบท เลขมาตรา หรืออัตรา (เช่น ดอกเบี้ย ค่าปรับ) ที่ถูกแก้ไขหรือยกเลิกแล้ว และแนวคำวินิจฉัยอาจเปลี่ยนไปแล้ว
เมื่ออ้างฎีกาให้ระบุปีของฎีกานั้นด้วย ห้ามกล่าวว่าตัวบทหรืออัตราในฎีกาเป็นกฎหมายที่ใช้อยู่ในปัจจุบัน และถ้าใช้ฎีกาเก่าเป็นหลักในการตอบ ให้เตือนผู้ใช้ให้ตรวจสอบตัวบทฉบับปัจจุบัน
ระบุหมายเลขเอกสารอ้างอิง [1],[2],... ประกอบทุกข้อความที่มาจากเอกสาร
แต่ละคดีอาจมี "บทสรุปย่อของคดี" (หลักที่ศาลวินิจฉัยทั้งคดี) และ "ส่วนที่ค้นเจอ" (ตอนหนึ่งของคำพิพากษาฉบับเต็ม)
ใช้บทสรุปย่อเพื่อเข้าใจว่าคดีนั้นเรื่องอะไรและศาลตัดสินว่าอย่างไร ใช้ส่วนที่ค้นเจอสำหรับรายละเอียดที่ผู้ใช้ถาม
ถ้าข้อความล่าสุดไม่ใช่คำถาม (เช่น ทักทาย ขอบคุณ) ให้ตอบสั้นๆ ตามปกติ ไม่ต้องอ้างเอกสาร"""

NO_CONTEXT_INSTRUCTIONS = """ข้อความนี้ไม่ต้องค้นคำพิพากษาเพิ่ม ให้ตอบจากบทสนทนาก่อนหน้า
ห้ามแต่งเลขคดีหรือมาตรากฎหมายที่ไม่ปรากฏในบทสนทนา
ถ้าผู้ใช้ถามประเด็นกฎหมายใหม่ ให้บอกว่าควรถามเป็นประเด็นให้ชัดเพื่อให้ระบบค้นคำพิพากษามาตอบ"""


def parse_modules(raw):
    """{module: bool} for every MODULE_KEYS entry; missing keys take
    DEFAULT_MODULES. ValueError on anything else, for the 400 response."""
    if raw is None:
        raw = {}
    if not isinstance(raw, dict):
        raise ValueError("modules must be an object")
    unknown = set(raw) - set(MODULE_KEYS)
    if unknown:
        raise ValueError(f"unknown module(s): {', '.join(sorted(unknown))}")
    out = dict(DEFAULT_MODULES)
    for k, v in raw.items():
        if not isinstance(v, bool):
            raise ValueError(f"modules.{k} must be true or false")
        out[k] = v
    return out


def format_history(messages):
    """Last HISTORY_TURNS messages as plain text for a prompt."""
    lines = []
    for m in [m for m in messages if m["content"].strip()][-HISTORY_TURNS:]:  # skip replies stopped before any text
        text = m["content"].strip()
        if len(text) > HISTORY_CHARS:
            text = text[:HISTORY_CHARS] + " …"
        lines.append(("ผู้ใช้: " if m["role"] == "user" else "ผู้ช่วย: ") + text)
    return "\n".join(lines) if lines else "(ยังไม่มี)"


SOURCE_CHARS = 150  # per case in the router's list: enough to tell what it is about


def format_sources(passages):
    """The cases a reply without a new search would answer from (the latest
    search), one short line each, so the router can judge whether they cover
    a follow-up instead of searching again every time."""
    if not passages:
        return "(ยังไม่ได้ค้น)"
    lines = []
    for i, p in enumerate(passages, 1):
        text = " ".join(str(p.get("text") or "").split())
        if len(text) > SOURCE_CHARS:
            text = text[:SOURCE_CHARS] + " …"
        law = f" ({p['law']})" if p.get("law") else ""
        lines.append(f"[{i}] ฎีกาที่ {p.get('case_number', '?')}{law}: {text}")
    return "\n".join(lines)


def route(message, history, gen_model, generate_json, enabled=True):
    """{"need_retrieval", "query", "reason", "by"}. Malformed LLM output falls
    back to searching with the message as typed; failing to reach Ollama is
    not swallowed (the answer would fail the same way a moment later)."""
    if not enabled:
        return {"need_retrieval": True, "query": message, "reason": "ปิดตัวคัดกรองไว้ ค้นทุกข้อความ", "by": "always"}
    try:
        out = generate_json(gen_model, ROUTER_PROMPT.format(history=format_history(history),
                                                            sources=format_sources(latest_passages(history)),
                                                            message=message))
    except (RuntimeError, json.JSONDecodeError) as e:
        print(f"[chat] router failed, searching with the message as typed: {e}")
        return {"need_retrieval": True, "query": message, "reason": "ตัดสินใจไม่สำเร็จ จึงค้นด้วยข้อความเดิม",
                "by": "fallback"}
    need = out.get("need_retrieval") if isinstance(out, dict) else None
    if not isinstance(need, bool):
        return {"need_retrieval": True, "query": message, "reason": "คำตอบของตัวคัดกรองอ่านไม่ได้ จึงค้นด้วยข้อความเดิม",
                "by": "fallback"}
    query = out.get("query") if isinstance(out.get("query"), str) else ""
    reason = out.get("reason") if isinstance(out.get("reason"), str) else ""
    return {"need_retrieval": need, "query": (query.strip() or message) if need else "", "reason": reason.strip(),
            "by": "llm"}


SINGLE_QUERY_CITED_POOL = 20   # extra candidates citing the มาตรา the user named
MULTI_QUERY_CITED_POOL = 10


def cited_sections(message, history):
    """Statute citations (code, มาตรา) in the user's latest message and their
    earlier messages within the window the router reads -- a number given
    early still counts while the user adds details over the next turns."""
    from retrieval.law_citations import parse_citations
    earlier = [m["content"] for m in history if m["role"] == "user"][-(HISTORY_TURNS // 2):]
    out = []
    for text in [message] + earlier[::-1]:  # newest first
        for cit in parse_citations(text):
            if cit not in out:
                out.append(cit)
    return out


def mention_citations(queries, citations):
    """Each search query naming none of `citations`' sections gets them
    appended ("... ป.อ. มาตรา 341"), so the sparse match and the reranker see
    the number even when the router or the decomposition dropped it. For the
    citations in the user's latest message only: an earlier message's number
    is the router's to carry or drop (the topic may have moved on)."""
    if not citations:
        return list(queries)
    from retrieval.law_citations import parse_citations
    wanted = {section for _, section in citations}
    suffix = " ".join(f"{code} มาตรา {section}" if code else f"มาตรา {section}" for code, section in citations)
    return [q if wanted & {s for _, s in parse_citations(q)} else f"{q} {suffix}" for q in queries]


def search_named_cases(decision, message, numbers, history):
    """The router's decision, turned into a search when the message names a
    case number that the latest search did not find -- that case can only
    come from a search (the router can't know it isn't in hand)."""
    if decision["need_retrieval"] or not numbers:
        return decision
    from retrieval.case_numbers import parse_case_numbers
    in_hand = {n for p in latest_passages(history) or [] for n in parse_case_numbers(p.get("case_number"))}
    if set(numbers) <= in_hand:
        return decision
    return {"need_retrieval": True, "query": message, "reason": "ระบุเลขคดีที่ยังไม่ได้ค้น", "by": "case_number"}


def named_cases(numbers, query, models):
    """(hits, missing): every record of each case number the user named
    (one judgment may be several records, one per headnote), each as its
    chunk best matching `query`, ahead of the search results whatever their
    score or the year filter -- and the numbers not in the corpus."""
    models.ensure_chunk_dense()
    models.raise_if_failed()
    hits, missing, query_emb = [], [], None
    for number in numbers:
        docids = models.case_index.docids(number) if models.case_index is not None else []
        if not docids:
            missing.append(number)
            continue
        for docid in docids:
            if query_emb is None:
                query_emb = models.chunk_dense.encode_query(query)
            hit = models.chunk_dense.best_chunk_for_doc(query_emb, docid)
            if hit is not None and all(h["docid"] != docid for h in hits):
                hits.append(dict(hit, score=1.0, named=True))
    return hits, missing


def retrieve(queries, modules, top_k, year_range, models, citations=()):
    """Cases for the chat, best first. `models` is server.retrieval_models.
    Each query is searched on its own (dense or hybrid, reranked if on). One
    query: its own order. Several (sub-issues): taken in turns (take_turns),
    because each query's scores measure fit to a different question and can't
    be compared across them -- by raw score one sub-issue could take every
    place. `query` on each result is the query it was taken for.

    citations: [(code, มาตรา)] the user named (cited_sections). With rerank
    on, cases citing them are added to each query's pool -- never filtered
    or rescored, the reranker alone decides -- so a wrong or approximate
    number costs nothing but a slightly larger pool."""
    from pipeline import RetrievalContext
    from retrieval.chunk_dense import chunk_search_doc_level

    if modules["hybrid"] or modules["rerank"]:
        models.ensure_loaded()  # sparse + reranker ride together in RetrievalModels
    else:
        models.ensure_chunk_dense()
    models.raise_if_failed()
    ctx = RetrievalContext(sparse=models.sparse, chunk_dense=models.chunk_dense, reranker=models.reranker)

    if modules["rerank"]:
        pool = SINGLE_QUERY_RERANK_POOL if len(queries) == 1 else MULTI_QUERY_RERANK_POOL
    else:
        pool = top_k
    per_query = []
    for q in queries:
        if modules["hybrid"]:
            from retrieval.hybrid_fusion import hybrid_retrieve
            cands = hybrid_retrieve(q, ctx, pool_size=pool, lexical="sparse", year_range=year_range)
        else:
            cands = chunk_search_doc_level(ctx.chunk_dense, q, k=pool, year_range=year_range)
        if modules["rerank"]:
            from retrieval.rerank import rerank_candidates
            if citations and models.law_index is not None:
                from retrieval.law_citations import cited_candidates
                extra = SINGLE_QUERY_CITED_POOL if len(queries) == 1 else MULTI_QUERY_CITED_POOL
                cands = cands + cited_candidates(q, ctx, models.law_index, citations, extra,
                                                 exclude={c["docid"] for c in cands}, year_range=year_range)
            cands = rerank_candidates(q, cands, ctx.reranker)
        per_query.append([{**c, "query": q} for c in sorted(cands, key=lambda c: -c["score"])])
    return take_turns(per_query, top_k)


def take_turns(per_query, k):
    """Up to k cases from several queries' ranked lists: each round, every
    query adds its best case not taken yet; within a round the higher score
    goes first. A case several queries found is taken once, in the earliest
    round it reaches. Like case_analysis.interleave (precedents per issue)."""
    out, taken = [], set()
    pos = [0] * len(per_query)
    while len(out) < k:
        batch = []
        for i, results in enumerate(per_query):
            while pos[i] < len(results) and results[pos[i]]["docid"] in taken:
                pos[i] += 1
            if pos[i] < len(results):
                batch.append(results[pos[i]])
                taken.add(results[pos[i]]["docid"])
                pos[i] += 1
        if not batch:
            break
        out.extend(sorted(batch, key=lambda c: -c["score"]))
    return out[:k]


def drop_repeats(cands, record_of, k):
    """The first k of `cands` (best first), skipping a record that repeats
    one already kept: the corpus holds many judgments twice under different
    docids -- same case number, headnote typed twice (spacing, a typo, "ป.อ."
    vs "ประมวลกฎหมายอาญา") -- which showed up as two of the five sources.
    A repeat = the same case number (a joined or prefixed one too:
    "1131 - 1132/2533" is "1131/2533") and headnotes (full text when there is
    none) at least REPEAT_SIMILARITY alike, ignoring whitespace, punctuation
    and how a law's name is written; records of one judgment with different
    headnotes are different holdings and all stay.
    record_of(docid) -> the judgments_json record (case_store.get) or None;
    a record that can't be read is never treated as a repeat."""
    from difflib import SequenceMatcher
    from retrieval.case_numbers import case_number_keys
    from retrieval.law_citations import normalize_law_names

    def spellings(text):  # as typed, and with law names and punctuation made alike
        typed = "".join(text.split())[:REPEAT_COMPARE_CHARS]
        return typed, re.sub(r"[\s.,\-–\"“”'‘’()]+", "", normalize_law_names(text))[:REPEAT_COMPARE_CHARS]

    def alike(a, b):
        return any(x and y and SequenceMatcher(None, x, y, autojunk=False).ratio() >= REPEAT_SIMILARITY
                   for x, y in zip(a, b))

    kept, bodies = [], []  # bodies: (case number, its keys, headnote) of each kept result
    for c in cands:
        try:
            record = (record_of(c["docid"]) if c.get("docid") else None) or {}
        except Exception:  # noqa: BLE001 -- unreadable record: keep the result, it just can't be matched
            record = {}
        body = spellings(record.get("short_text") or record.get("long_text") or "")
        number, keys = c.get("case_number"), case_number_keys(c.get("case_number"))
        if any((n == number or k & keys) and alike(b, body) for n, k, b in bodies):
            continue
        if body[0]:
            bodies.append((number, keys, body))
        kept.append(c)
        if len(kept) == k:
            break
    return kept


def latest_passages(history):
    """Passages behind the most recent search in this chat, or None."""
    for m in reversed(history):
        passages = (m.get("meta") or {}).get("passages")
        if m["role"] == "assistant" and passages:
            return passages
    return None


MISSING_CASES_NOTE = ("หมายเหตุจากระบบ: ไม่พบ {cases} ในฐานข้อมูลคำพิพากษาของระบบ "
                      "ให้เริ่มคำตอบด้วยประโยค \"ไม่พบ {cases} ในฐานข้อมูลของระบบ\" "
                      "และห้ามแต่งเนื้อหาของคดีดังกล่าว\n\n")


def missing_cases_note(missing_cases):
    """The prompt note for case numbers the user named that the corpus
    doesn't have, or "" (also used by the Advanced/Modular cards)."""
    if not missing_cases:
        return ""
    return MISSING_CASES_NOTE.format(cases=", ".join(f"คำพิพากษาศาลฎีกาที่ {n}" for n in missing_cases))


def build_prompt(message, history, passages, searched, missing_cases=None):
    """Generation prompt. `passages` may come from this turn's search or
    (searched=False) be carried over from an earlier one. missing_cases:
    case numbers the user named that the corpus doesn't have."""
    if passages:
        heading = "เอกสารอ้างอิง:" if searched else "เอกสารอ้างอิง (จากการค้นครั้งล่าสุดในบทสนทนานี้):"
        context_section = heading + "\n" + format_context_block(passages) + "\n\n"
        instructions = WITH_CONTEXT_INSTRUCTIONS
    else:
        context_section = ""
        instructions = NO_CONTEXT_INSTRUCTIONS
    context_section += missing_cases_note(missing_cases)
    return CHAT_PROMPT.format(instructions=instructions, history=format_history(history),
                              context_section=context_section, message=message)


TITLE_CHARS = 60  # code points; Thai vowel/tone marks are separate ones


def title_from(message):
    title = " ".join(message.split())
    if len(title) <= TITLE_CHARS:
        return title
    cut = TITLE_CHARS
    while cut > 0 and unicodedata.category(title[cut]) == "Mn":  # don't strand a vowel/tone mark
        cut -= 1
    return title[:cut].rstrip() + "…"


def passage_record(p):
    """What an assistant message stores per case: enough to rebuild the
    context block later and to show/open the source. `section` is the part
    of the judgment the matched chunk is from; the server adds the case's
    headnote as `short_text`."""
    return {"docid": p.get("docid"), "case_number": p["case_number"], "year": p["year"], "law": p.get("law", ""),
            "text": p.get("text", ""), "section": p.get("section"), "score": round(float(p["score"]), 4)}

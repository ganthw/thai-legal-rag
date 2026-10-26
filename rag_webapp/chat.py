"""
Chat page logic: a conversational, modular RAG.

Per message:
  1. router (module "router"): the LLM reads the conversation and decides
     whether this message needs a fresh case search, and if so rewrites it
     into a self-contained search query (follow-ups like "แล้วถ้าเป็นที่ดิน
     มือเปล่าล่ะ" would retrieve nothing useful as-is). Router off = always
     search, with the message as typed.
  2. decomposition (module "decompose"): split the query into sub-issues,
     each searched on its own -- the Modular RAG card's approach.
  3. retrieval per (sub-)query over the chunk index: dense only, or hybrid
     sparse+dense (module "hybrid"), optionally cross-encoder reranked
     (module "rerank"); pooled by best score per case, cut to top-k.
  4. generation with the recent conversation + the cases found. A message
     that doesn't search reuses the cases from the latest search in the
     conversation, so "อธิบายข้อ [2] เพิ่ม" still has its source text.

All switches off = Naive RAG; hybrid+rerank = Advanced; everything on =
Modular. Ollama and the retrievers are passed in, so this module stays
testable without models.
"""
import json
import unicodedata

from generation.prompts import format_context_block

MODULE_KEYS = ("router", "decompose", "hybrid", "rerank")
DEFAULT_MODULES = {"router": True, "decompose": True, "hybrid": True, "rerank": True}
DEFAULT_TOP_K = 5
SINGLE_QUERY_RERANK_POOL = 40   # Advanced RAG's pool
MULTI_QUERY_RERANK_POOL = 20    # Modular RAG's per-sub-query pool (server.MODULAR_RERANK_POOL)
HISTORY_TURNS = 6               # messages of conversation shown to the router / generator
HISTORY_CHARS = 1500            # per message, so one long answer can't flood the prompt
NEW_CHAT_TITLE = "แชทใหม่"

ROUTER_PROMPT = """คุณเป็นตัวคัดกรองของแชทบอทกฎหมายที่ค้นคำพิพากษาศาลฎีกาไทยได้
อ่านบทสนทนาและข้อความล่าสุดของผู้ใช้ แล้วตัดสินว่าต้องค้นคำพิพากษาใหม่เพื่อตอบข้อความนี้หรือไม่

ระบบนี้ตอบเรื่องกฎหมายได้จากคำพิพากษาที่ค้นมาเท่านั้น จึงต้องค้นทุกครั้งที่มีคำถามเกี่ยวกับกฎหมาย
สิทธิ หน้าที่ ความรับผิด หรือข้อพิพาท ที่บทสนทนายังไม่ได้ตอบไว้ แม้จะดูเป็นคำถามทั่วไปก็ตาม
(รวมถึงคำถามต่อเนื่องที่เปลี่ยนข้อเท็จจริงหรือขยับไปประเด็นใหม่)
ไม่ต้องค้น: ทักทาย ขอบคุณ คุยเล่น ถามเกี่ยวกับตัวผู้ช่วย หรือขอให้จัดการกับคำตอบก่อนหน้า
(สรุป แปล เรียบเรียงใหม่ อธิบายเพิ่มจากเอกสารที่ค้นมาแล้ว)
ถ้าไม่แน่ใจ ให้ค้น

ถ้าต้องค้น ให้เขียน "query" เป็นคำถามที่สมบูรณ์ในตัวเอง แทนคำสรรพนามและบริบทจากบทสนทนาให้ครบ
เพื่อใช้ค้นคำพิพากษาได้โดยไม่ต้องอ่านบทสนทนา

บทสนทนาก่อนหน้า:
{history}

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
ระบุหมายเลขเอกสารอ้างอิง [1],[2],... ประกอบทุกข้อความที่มาจากเอกสาร"""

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


def route(message, history, gen_model, generate_json, enabled=True):
    """{"need_retrieval", "query", "reason", "by"}. Malformed LLM output falls
    back to searching with the message as typed; failing to reach Ollama is
    not swallowed (the answer would fail the same way a moment later)."""
    if not enabled:
        return {"need_retrieval": True, "query": message, "reason": "ปิดตัวคัดกรองไว้ ค้นทุกข้อความ", "by": "always"}
    try:
        out = generate_json(gen_model, ROUTER_PROMPT.format(history=format_history(history), message=message))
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


def retrieve(queries, modules, top_k, year_range, models):
    """Cases for the chat, best first. `models` is server.retrieval_models.
    Each query is searched on its own (dense or hybrid, reranked if on), then
    pooled by the best score each case got across queries; `query` on each
    result is the one it scored that best for."""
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
    pooled = {}
    for q in queries:
        if modules["hybrid"]:
            from retrieval.hybrid_fusion import hybrid_retrieve
            cands = hybrid_retrieve(q, ctx, pool_size=pool, lexical="sparse", year_range=year_range)
        else:
            cands = chunk_search_doc_level(ctx.chunk_dense, q, k=pool, year_range=year_range)
        if modules["rerank"]:
            from retrieval.rerank import rerank_candidates
            cands = rerank_candidates(q, cands, ctx.reranker)
        for c in cands:
            if c["docid"] not in pooled or c["score"] > pooled[c["docid"]]["score"]:
                pooled[c["docid"]] = {**c, "query": q}
    return sorted(pooled.values(), key=lambda c: -c["score"])[:top_k]


def latest_passages(history):
    """Passages behind the most recent search in this chat, or None."""
    for m in reversed(history):
        passages = (m.get("meta") or {}).get("passages")
        if m["role"] == "assistant" and passages:
            return passages
    return None


def build_prompt(message, history, passages, searched):
    """Generation prompt. `passages` may come from this turn's search or
    (searched=False) be carried over from an earlier one."""
    if passages:
        heading = "เอกสารอ้างอิง:" if searched else "เอกสารอ้างอิง (จากการค้นครั้งล่าสุดในบทสนทนานี้):"
        context_section = heading + "\n" + format_context_block(passages) + "\n\n"
        instructions = WITH_CONTEXT_INSTRUCTIONS
    else:
        context_section = ""
        instructions = NO_CONTEXT_INSTRUCTIONS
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
    context block later and to show/open the source."""
    return {"docid": p.get("docid"), "case_number": p["case_number"], "year": p["year"], "law": p.get("law", ""),
            "text": p.get("text", ""), "score": round(float(p["score"]), 4)}

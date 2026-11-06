"""All Thai prompt templates in one place."""

QUESTION_GEN_PROMPT = """อ่านหลักกฎหมาย (headnote) ของคำพิพากษาศาลฎีกาต่อไปนี้ แล้วเขียนคำถามที่ผู้ใช้ทั่วไป (ไม่ใช่นักกฎหมาย)
อาจถามเพื่อค้นหาคดีลักษณะนี้ ห้ามคัดลอกประโยคจากต้นฉบับตรงๆ ให้เรียบเรียงใหม่ด้วยถ้อยคำของคุณเอง
และห้ามระบุหมายเลขคดีหรือปีคำพิพากษาในคำถาม

กฎหมายที่เกี่ยวข้อง: {law}
หลักกฎหมาย: {short_text}

ตอบเป็น JSON เท่านั้นในรูปแบบ:
{{"question": "...", "question_type": "fact_pattern | legal_principle | outcome"}}"""


GENERATION_SYSTEM_PROMPT = """คุณเป็นผู้ช่วยด้านกฎหมายไทย ตอบคำถามโดยอ้างอิงจากคำพิพากษาศาลฎีกาที่ให้มาเท่านั้น
ห้ามอ้างอิงมาตรากฎหมายหรือคำพิพากษาที่ไม่ปรากฏในเอกสารอ้างอิงด้านล่าง
หากเอกสารที่ให้มาไม่เพียงพอต่อการตอบคำถาม ให้ระบุตรงๆ ว่า "ข้อมูลที่มีไม่เพียงพอ"

เอกสารอ้างอิง:
{context_block}

คำถาม: {question}

ตอบเป็นภาษาไทย กระชับ ชัดเจน และระบุหมายเลขเอกสารอ้างอิง [1],[2],... ประกอบทุกข้อความที่มาจากเอกสาร"""


HEADNOTE_CHARS = 3000  # ~98.7% of headnotes fit whole (1,424 of 113,215 are longer; the longest ~20k chars)

# Where a body chunk sits in the judgment (common/judgment_chunker.py STAGES).
SECTION_LABELS = {
    "facts": "คำฟ้องและคำให้การ",
    "trial_court": "คำพิพากษาศาลชั้นต้น",
    "appeal_court": "คำพิพากษาศาลอุทธรณ์",
    "supreme_court": "คำวินิจฉัยของศาลฎีกา",
    "verdict": "ผลคำพิพากษา",
}


def clip(text, limit):
    """text cut to about `limit` chars at a space, marked with " …"."""
    if len(text) <= limit:
        return text
    cut = text.rfind(" ", 0, limit)
    return text[:cut if cut > limit // 2 else limit].rstrip() + " …"


def format_context_block(passages):
    """passages: list of dicts with case_number, year, law, text.

    A passage that also carries `short_text` (the case's headnote, added by
    the chat) is shown small-to-big: the headnote for what the whole case
    decided, then the matched chunk labelled with the part of the judgment
    it comes from. Without `short_text` the block is the matched text alone."""
    lines = []
    for i, p in enumerate(passages, 1):
        lines.append(f"[{i}] คำพิพากษาศาลฎีกาที่ {p['case_number']} ({p['year']})")
        if p.get("law"):
            lines.append(f"    กฎหมายที่เกี่ยวข้อง: {p['law']}")
        headnote = " ".join(str(p.get("short_text") or "").split())
        if not headnote:
            lines.append(f"    {p['text']}")
            continue
        lines.append(f"    บทสรุปย่อของคดี: {clip(headnote, HEADNOTE_CHARS)}")
        if p.get("section") != "headnote":  # a matched headnote chunk is law + short_text again
            label = SECTION_LABELS.get(p.get("section"), "คำพิพากษาฉบับเต็ม")
            lines.append(f"    ส่วนที่ค้นเจอ ({label}): {p['text']}")
    return "\n".join(lines)


QUERY_REWRITE_PROMPT = """คุณเป็นผู้เชี่ยวชาญด้านการค้นคว้าคำพิพากษาศาลฎีกาไทย
จากคำถามนี้ ให้เขียนคำถามใหม่ 3 แบบที่มีความหมายเดียวกัน แต่ใช้ถ้อยคำ/ศัพท์กฎหมายที่อาจปรากฏในคำพิพากษาจริงแตกต่างกัน
ห้ามเติมข้อเท็จจริงใหม่ที่ไม่มีในคำถามเดิม

คำถามเดิม: {question}

ตอบเป็น JSON เท่านั้นในรูปแบบ:
{{"rewrites": ["...", "...", "..."]}}"""

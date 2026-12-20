"""All Thai prompt templates in one place."""

QUESTION_GEN_PROMPT = """อ่านหลักกฎหมาย (headnote) ของคำพิพากษาศาลฎีกาต่อไปนี้ แล้วเขียนคำถามที่ผู้ใช้ทั่วไป (ไม่ใช่นักกฎหมาย)
อาจถามเพื่อค้นหาคดีลักษณะนี้ ห้ามคัดลอกประโยคจากต้นฉบับตรงๆ ให้เรียบเรียงใหม่ด้วยถ้อยคำของคุณเอง
และห้ามระบุหมายเลขคดีหรือปีคำพิพากษาในคำถาม

กฎหมายที่เกี่ยวข้อง: {law}
หลักกฎหมาย: {short_text}

ตอบเป็น JSON เท่านั้นในรูปแบบ:
{{"question": "...", "question_type": "fact_pattern | legal_principle | outcome"}}"""


# Old judgments may apply law that has since been amended or repealed: name the
# case's year and don't present its law as current. Word for word in both
# prompts below and in rag_webapp/chat.py WITH_CONTEXT_INSTRUCTIONS (tests check).
OLD_LAW_RULE = """คำพิพากษาแต่ละฉบับมีปี พ.ศ. กำกับ ฎีกาที่เก่ามากอาจใช้ตัวบท เลขมาตรา หรืออัตรา (เช่น ดอกเบี้ย ค่าปรับ) ที่ถูกแก้ไขหรือยกเลิกแล้ว และแนวคำวินิจฉัยอาจเปลี่ยนไปแล้ว
เมื่ออ้างฎีกาให้ระบุปีของฎีกานั้นด้วย ห้ามกล่าวว่าตัวบทหรืออัตราในฎีกาเป็นกฎหมายที่ใช้อยู่ในปัจจุบัน และถ้าใช้ฎีกาเก่าเป็นหลักในการตอบ ให้เตือนผู้ใช้ให้ตรวจสอบตัวบทฉบับปัจจุบัน"""

GENERATION_SYSTEM_PROMPT = """คุณเป็นผู้ช่วยด้านกฎหมายไทย ตอบคำถามโดยอ้างอิงจากคำพิพากษาศาลฎีกาที่ให้มาเท่านั้น
ห้ามอ้างอิงมาตรากฎหมายหรือคำพิพากษาที่ไม่ปรากฏในเอกสารอ้างอิงด้านล่าง
หากเอกสารที่ให้มาไม่เพียงพอต่อการตอบคำถาม ให้ระบุตรงๆ ว่า "ข้อมูลที่มีไม่เพียงพอ"
คำพิพากษาแต่ละฉบับมีปี พ.ศ. กำกับ ฎีกาที่เก่ามากอาจใช้ตัวบท เลขมาตรา หรืออัตรา (เช่น ดอกเบี้ย ค่าปรับ) ที่ถูกแก้ไขหรือยกเลิกแล้ว และแนวคำวินิจฉัยอาจเปลี่ยนไปแล้ว
เมื่ออ้างฎีกาให้ระบุปีของฎีกานั้นด้วย ห้ามกล่าวว่าตัวบทหรืออัตราในฎีกาเป็นกฎหมายที่ใช้อยู่ในปัจจุบัน และถ้าใช้ฎีกาเก่าเป็นหลักในการตอบ ให้เตือนผู้ใช้ให้ตรวจสอบตัวบทฉบับปัจจุบัน

เอกสารอ้างอิง:
{context_block}

คำถาม: {question}

ตอบเป็นภาษาไทย กระชับ ชัดเจน และระบุหมายเลขเอกสารอ้างอิง [1],[2],... ประกอบทุกข้อความที่มาจากเอกสาร"""

# GENERATION_SYSTEM_PROMPT for a context block whose cases carry their
# headnote (format_context_block with `short_text`: the webapp's Advanced and
# Modular cards) -- the same rules plus what the two parts of a case are.
# {notes}: system notes such as case numbers not in the corpus, or "".
GENERATION_WITH_HEADNOTE_PROMPT = """คุณเป็นผู้ช่วยด้านกฎหมายไทย ตอบคำถามโดยอ้างอิงจากคำพิพากษาศาลฎีกาที่ให้มาเท่านั้น
ห้ามอ้างอิงมาตรากฎหมายหรือคำพิพากษาที่ไม่ปรากฏในเอกสารอ้างอิงด้านล่าง
หากเอกสารที่ให้มาไม่เพียงพอต่อการตอบคำถาม ให้ระบุตรงๆ ว่า "ข้อมูลที่มีไม่เพียงพอ"
คำพิพากษาแต่ละฉบับมีปี พ.ศ. กำกับ ฎีกาที่เก่ามากอาจใช้ตัวบท เลขมาตรา หรืออัตรา (เช่น ดอกเบี้ย ค่าปรับ) ที่ถูกแก้ไขหรือยกเลิกแล้ว และแนวคำวินิจฉัยอาจเปลี่ยนไปแล้ว
เมื่ออ้างฎีกาให้ระบุปีของฎีกานั้นด้วย ห้ามกล่าวว่าตัวบทหรืออัตราในฎีกาเป็นกฎหมายที่ใช้อยู่ในปัจจุบัน และถ้าใช้ฎีกาเก่าเป็นหลักในการตอบ ให้เตือนผู้ใช้ให้ตรวจสอบตัวบทฉบับปัจจุบัน
แต่ละคดีอาจมี "บทสรุปย่อของคดี" (หลักที่ศาลวินิจฉัยทั้งคดี) และ "ส่วนที่ค้นเจอ" (ตอนหนึ่งของคำพิพากษาฉบับเต็ม)
ใช้บทสรุปย่อเพื่อเข้าใจว่าคดีนั้นเรื่องอะไรและศาลตัดสินว่าอย่างไร ใช้ส่วนที่ค้นเจอสำหรับรายละเอียดที่คำถามถาม

เอกสารอ้างอิง:
{context_block}

{notes}คำถาม: {question}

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


def _headnote_part_tail(p):
    """Last 80 chars of a matched headnote chunk, without the law text the
    first part starts with (the shown headnote is short_text only)."""
    text = " ".join(str(p.get("text") or "").split())
    law = " ".join(str(p.get("law") or "").split())
    if law and text.startswith(law):
        text = text[len(law):].strip()
    return text[-80:]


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
        shown = clip(headnote, HEADNOTE_CHARS)
        lines.append(f"    บทสรุปย่อของคดี: {shown}")
        if p.get("section") != "headnote":
            label = SECTION_LABELS.get(p.get("section"), "คำพิพากษาฉบับเต็ม")
            lines.append(f"    ส่วนที่ค้นเจอ ({label}): {p['text']}")
        elif _headnote_part_tail(p) not in shown:
            # A matched headnote part is the headnote again - unless it is a
            # part of a long headnote past the clip, which the LLM must see.
            lines.append(f"    ส่วนที่ค้นเจอ (บทสรุปย่อ ช่วงท้าย): {p['text']}")
    return "\n".join(lines)


QUERY_REWRITE_PROMPT = """คุณเป็นผู้เชี่ยวชาญด้านการค้นคว้าคำพิพากษาศาลฎีกาไทย
จากคำถามนี้ ให้เขียนคำถามใหม่ 3 แบบที่มีความหมายเดียวกัน แต่ใช้ถ้อยคำ/ศัพท์กฎหมายที่อาจปรากฏในคำพิพากษาจริงแตกต่างกัน
ห้ามเติมข้อเท็จจริงใหม่ที่ไม่มีในคำถามเดิม

คำถามเดิม: {question}

ตอบเป็น JSON เท่านั้นในรูปแบบ:
{{"rewrites": ["...", "...", "..."]}}"""

# Changelog

เวอร์ชันของเว็บ Thai Legal RAG (ตาม semver: MAJOR.MINOR.PATCH)
แต่ละเวอร์ชันที่ปล่อยใช้มี commit "Release version X.Y.Z" + git tag `vX.Y.Z`

## 2.0.2 — 2026-11-05

- ชื่อแท็บเบราว์เซอร์เป็น **CBR-Chatbot** ตรงกับหัวเว็บ (เดิม `NEURAL_COMPARE - Dashboard`)
- ข้อความเวลารอบนการ์ดและในแชทตรงกับของจริงบน RunPod: ปกติไม่เกิน ~30 วินาที (Modular ไม่เกิน ~1 นาที),
  คำถามแรกตอนเซิร์ฟเวอร์ AI หลับรอ ~3–4 นาที (เดิมยังเป็นเวลาโหลดโมเดล/rerank บน CPU ~20–120 วินาที)
- ฐานข้อมูลมีเลขเวอร์ชัน schema (`PRAGMA user_version`, แสดงใน `/api/health` เป็น `db.schema`) — แก้ schema ได้แบบเพิ่มอย่างเดียว
  เพื่อให้ rollback กลับเวอร์ชันก่อนได้เสมอ; ฐานข้อมูลเดิมไม่มีอะไรเปลี่ยน
- เอกสาร: `deploy/` มี config เซิร์ฟเวอร์ + คู่มือตั้งเครื่อง + ค่า RunPod, `deploy/smoke.py`, CLAUDE.md สั้นลงเหลือแต่สถานะปัจจุบัน

## 2.0.1 — 2026-11-04

- **deploy แบบ release folders** (`deploy/deploy.sh`): แต่ละเวอร์ชันอยู่ใน `~/releases/vX.Y.Z` ของตัวเอง (โค้ดจาก `git archive` + `.venv` ของตัวเอง),
  ข้อมูล (คำพิพากษา, index, `app.db`, `.env`) อยู่ใน `~/shared` ใช้ร่วมกัน, `~/app` ชี้ไปเวอร์ชันที่รันอยู่
  — deploy = รัน tests → อัป → backup `app.db` → สลับ → รอ `/api/health` ไม่ผ่านก็ถอยกลับเอง; `deploy.sh rollback` กลับเวอร์ชันก่อนหน้าใน ~10 วิ
  — ไฟล์ที่เวอร์ชันใหม่ไม่มีแล้วไม่ค้างบนเซิร์ฟเวอร์อีก (เดิมแตก tar ทับ `~/app`)
- `/api/health` บอกเวอร์ชันที่รันอยู่ (`version`)
- `rag_webapp/requirements-server.txt` = library ทุกตัวของเซิร์ฟเวอร์แบบ pin เวอร์ชัน (ติดตั้งซ้ำได้เหมือนเดิมทุกครั้ง)
- หน้าเว็บและการใช้งานเหมือน 2.0.0 ทุกอย่าง

## 2.0.0 — 2026-10-29

- โหมดใหม่ **สำนวนคดี**: สร้างสำนวน, อัปโหลด PDF/DOCX/TXT/รูปภาพ (ตรวจชนิดจากเนื้อไฟล์), อ่านข้อความเป็นงานเบื้องหลังพร้อมแถบความคืบหน้า,
  ค้นในสำนวน (hybrid + rerank) — ไฟล์ต้นฉบับถูกลบทันทีหลังอ่าน เก็บแค่ข้อความ (แจ้งผู้ใช้ใต้ช่องอัปโหลด รวมถึงว่าข้อความถูกส่งไปประมวลผลบน RunPod)
- **OCR** ไฟล์สแกน/รูปภาพด้วย Typhoon OCR 1.5 บน RunPod endpoint แยก (`typhoon-ocr`, ปลุกเฉพาะตอนมีไฟล์สแกน)
- **เทียบสำนวนกับคำพิพากษาศาลฎีกา**: สรุปข้อเท็จจริง/ประเด็นจากเอกสารทั้งสำนวน (map-reduce), ค้นฎีกาทีละประเด็น,
  เทียบทีละเรื่อง + แนวโน้มต่อสำนวน + ข้อเท็จจริงที่ควรตรวจเพิ่ม (stream, ปุ่มหยุด, เก็บผลล่าสุดต่อสำนวน, เตือนเมื่อเอกสารเปลี่ยน)

## 1.1.0 — 2026-10-29

- backend เปลี่ยนจาก stdlib `http.server` เป็น **FastAPI + uvicorn** — API, หน้าเว็บ และพฤติกรรมเหมือนเดิมทุกอย่าง
  (ชั้น HTTP เขียนใหม่ใน `server.py`; logic RAG/แชท/DB ใช้ของเดิม) — เตรียมโครงสำหรับอัปโหลดไฟล์และงานเบื้องหลังใน 2.0.0
- กด STOP แล้วยกเลิกงานบน LLM ทันที + บันทึกคำตอบแชทครึ่งเดียวเป็น "หยุดแล้ว" (เหมือนเดิม แต่ทำผ่าน generator ที่ปิดเสมอ)
- ไม่เปิด /docs /openapi.json บนเว็บจริง, error ทุกตัวเป็น JSON
- `rag_webapp/requirements.txt` (pin fastapi/starlette/uvicorn); tests 131 ตัว ใช้ TestClient
- หน้าเว็บ: CSS build ด้วย Tailwind (เลิกโหลด Tailwind CDN ตอนเปิดหน้า), marked/DOMPurify เสิร์ฟจากเว็บเราเอง,
  JS แยกเป็น ES modules ใน `static/js/` — หน้าตาและการทำงานเหมือนเดิมทุกพิกเซล (ตรวจด้วย `tests/e2e_ui.py`)

## 1.0.2 — 2026-10-29

- **RunPod watchdog** บนเซิร์ฟเวอร์ (`rag_webapp/runpod_watchdog.py` + systemd timer ทุก 5 นาที): worker ค้างจนงานรอคิวเกิน 15 นาที
  → รีสตาร์ต worker ให้เอง (max workers 0 → ค่าเดิม, ≤2 ครั้ง/ชม.) และแจ้งเตือนเข้ามือถือผ่าน ntfy; แจ้งด้วยเมื่อ endpoint ถูกปิด (max workers 0)
  — มาจากเหตุ worker ค้าง 2 วัน (26–28 ต.ค.) ที่ทำให้แชท timeout

## 1.0.1 — 2026-10-26

- backup `app.db` บนเซิร์ฟเวอร์ทุกวัน 03:30 (`rag_webapp/backup_db.py` + systemd timer, เก็บ 14 ชุด)
- เอกสาร: CLAUDE.md ระบุสถานะ production, เพิ่ม CHANGELOG นี้

## 1.0.0 — 2026-10-21 (ประกาศให้อาจารย์ที่ปรึกษา 2026-10-23)

ปล่อยใช้งานจริงครั้งแรกที่ https://<server-ip-dashed>.sslip.io

- หน้าเทียบ RAG 4 การ์ด (Non / Naive / Advanced / Modular) และหน้าแชทที่ LLM ตัดสินใจเองว่าต้องค้นไหม
- ค้นจากคำพิพากษาศาลฎีกา 113,842 คดี (535,398 chunks), hybrid sparse+dense + rerank, กรองปี/top-k, ดูคดีเต็ม
- streaming, ประวัติต่อบัญชี, export Markdown/JSON, ธีมมืด, มือถือ, ไทย/อังกฤษ
- Hetzner CAX31 (เว็บ + DB + index) + RunPod Serverless (encoder + reranker + typhoon2.5-qwen3-4b)
- ปิดการสมัคร (สร้างบัญชีด้วย `manage_users.py`), rate limit, Secure cookie, HTTPS

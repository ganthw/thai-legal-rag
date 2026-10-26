# Changelog

เวอร์ชันของเว็บ Thai Legal RAG (ตาม semver: MAJOR.MINOR.PATCH)
แต่ละเวอร์ชันที่ปล่อยใช้มี commit "Release version X.Y.Z" + git tag `vX.Y.Z`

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

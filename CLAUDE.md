# CLAUDE.md — ภาพรวมโปรเจกต์นี้

เว็บค้นและเทียบคำพิพากษาศาลฎีกาไทย ("ฎีกา") ด้วย RAG — **dataset ดิบ 1 ชุด + โค้ด 3 โฟลเดอร์ที่ต่อกันเป็นชั้น**
+ โฟลเดอร์ `deploy/` สำหรับเอาขึ้นเซิร์ฟเวอร์ — **พักโปรเจกต์ตั้งแต่ 2026-12-21: ลบเซิร์ฟเวอร์ Hetzner (ทั้ง project) แล้ว**
(เคย LIVE 2026-10-21 → 2026-12-21 บน Hetzner + RunPod, release สุดท้าย v2.2.5; backup `app.db` เก็บนอก repo)

```
judgments_json/      dataset ดิบ 113,882 คดี (ไม่อยู่ใน git, ห้ามแก้มือ/ลบ — อัปเดตด้วย sync_judgments.py เท่านั้น)
      ▼
embedding_index/     corpus.jsonl + models_config.py (registry โมเดล embedding)
      ▼  ../embedding_index (read-only)
rag_pipeline/        โค้ด RAG กลาง: chunk → hybrid sparse+dense → rerank, generation, client RunPod, RunPod worker
      ▼  import ข้ามโฟลเดอร์ (ไม่ก็อปโค้ด)
rag_webapp/          เว็บ FastAPI: เทียบ RAG 4 การ์ด / แชท / สำนวนคดี (อัปโหลด + OCR + เทียบฎีกา)
deploy/              deploy.sh (release folders), smoke.py, config เซิร์ฟเวอร์, คู่มือ server + RunPod
```

## ข้อควรรู้ก่อนแก้ไข/รันโค้ด

- **Path เชื่อมกันแบบ sibling** (`../embedding_index`, `../judgments_json` ใน `rag_pipeline/config.py`) —
  **ห้ามย้าย/เปลี่ยนชื่อโฟลเดอร์ระดับบนสุด**
- **`rag_webapp/data/app.db` = ข้อมูลผู้ใช้จริง** ห้ามลบ ห้าม commit — ในเครื่องเป็นแค่ db ทดสอบ คนละไฟล์กับบนเซิร์ฟเวอร์ ห้ามอัปทับ
- **schema ของ db เพิ่มได้อย่างเดียว** (ตารางใหม่ / คอลัมน์ใหม่ที่ nullable หรือมี DEFAULT; ห้าม drop/rename/เปลี่ยนความหมาย)
  เพราะทุก release ใช้ `app.db` ร่วมกัน และ rollback ต้องรันบน db ที่เวอร์ชันใหม่แตะแล้วได้ — เวอร์ชันอยู่ใน `PRAGMA user_version`
  (`db.SCHEMA_VERSION` + `MIGRATIONS`; วิธีเพิ่มคอลัมน์อยู่ใน docstring ของ `rag_webapp/db.py`; `/api/health` แสดง `db.schema`)
- **ยกเลิกการวัดผลแบบ tier/level ถาวรแล้ว** (ลบโค้ด ladder + BM25) — ไม่วัดฝั่ง generation, ไม่เพิ่มคำถาม eval, ไม่ทำ Level 6
  — **อย่าเสนองานเหล่านี้กลับมาอีก**
- งาน build embeddings ทุกตัว **checkpoint/resumable** — โดน kill กลางทางให้รันคำสั่งเดิมซ้ำ
- Windows + locale ไทย (cp874): เขียนภาษาไทยลง stdout ต้อง `sys.stdout.reconfigure(encoding="utf-8")` (หรือ
  `PYTHONIOENCODING=utf-8`) ไม่งั้นได้ mojibake เงียบ ๆ — ภาษาไทยเพี้ยนใน terminal = ปัญหา codepage ไม่ใช่ไฟล์
- **LLM มี 2 backend** (`RAG_LLM_BACKEND`): `runpod` (production และ `.env` ในเครื่องตอนนี้) หรือ `ollama` (default ถ้าไม่ตั้ง —
  ต้อง `ollama serve` + `scb10x/typhoon2.5-qwen3-4b`; GPU ในเครื่อง 6GB จึงต้องตั้ง `RAG_RETRIEVAL_DEVICE=cpu` ไม่งั้น VRAM ชน)
- tests ไม่อ่าน `.env` (`RAG_ENV_FILE=os.devnull`) — เคยอ่านแล้วไปปลุก RunPod จริง
- ก่อนทำอะไรที่เสียเงิน (RunPod, Hetzner) บอกราคาก่อน

## `judgments_json/` — dataset ดิบ (จำเป็น, ห้ามลบ)

- 113,882 records (ซิงก์กับเว็บศาล 2026-11-07), layout `<ปี>/<เลขคดี>-<ปี>[-<docid>].json` + `index.csv` (docid,year,case_number,file — map docid→ไฟล์
  ด้วยไฟล์นี้เสมอ เพราะเลขคดีซ้ำกันได้) + `judgments.jsonl` (ทุก record ในไฟล์เดียว)
- field: `docid`, `year`, `case_number`, `sections.law` (มาตรา), `sections.short_text` (headnote), `sections.long_text` (คำพิพากษาเต็ม)
- **ที่มา**: `Desktop/deka_downloader` (mirror ของ deka.supremecourt.or.th) — `judgments_json` = `deka_json/deka_judgments`
  ลบคดีที่ `check_quality.py` ติดธง (เนื้อหาว่าง/สั้น/โครงไม่มาตรฐาน — ปีเก่า 2464–2483 ส่วนใหญ่, ตั้งใจตัด) และปีเพี้ยน
- อัปเดต: ใน deka_downloader `scan_site.py` → `diff_scan.py` → `apply_scan.py --apply` → `find_missing_judgments.py` →
  `download_missing_judgments.py` → `check_quality.py` (ใหม่ทั้งชุด) → ที่นี่ `python embedding_index/src/sync_judgments.py
  --deka ../deka_downloader` (สร้าง `judgments_json_staging/` + diff ไม่แตะของจริง) → สลับโฟลเดอร์ → rebuild index
  ด้วย `rag_pipeline/src/retrieval/update_index.py` (incremental, encode เฉพาะที่เปลี่ยน, resumable; แล้ว `--swap`)
  (`rag_pipeline/data/docid_index.json` เป็น cache ไม่สร้างใหม่เอง — ลบหรือ `build_docid_index(force=True)`)
- ปี พ.ศ. ~2464–2569; 1,165 ไฟล์เป็น placeholder เปล่า (ปี 0) ถูก drop ตอนสร้าง corpus; UTF-8 ทุกไฟล์

## `embedding_index/` — corpus

`data/corpus.jsonl` (embed_text = law + short_text เต็ม ไม่ตัด, ไม่อยู่ใน git) จาก `src/build_corpus.py`; `src/models_config.py` = registry
ของโมเดล embedding (hf_name, query prefix) — dense retriever หลัก `bge-m3-nitibench` (`rag_pipeline/config.DENSE_MODEL_KEY`)

## `rag_pipeline/` — RAG pipeline กลาง

path เลือกด้วย `ModuleConfig` (`src/rag_modules.py`: chunking / hybrid (`lexical="sparse"`) / rerank / query_rewrite)

```
config.py                    path ไป judgments_json/ และ embedding_index/
src/pipeline.py              retrieve()/generate()
src/retrieval/               dense, chunk_dense, sparse, hybrid_fusion, rerank, query_rewrite, year_filter
                             remote_models.py = client RunPod (encoder + reranker + LLM, RemoteOCR)
                             case_files.py = chunk + ค้น hybrid ในสำนวนที่ผู้ใช้อัปโหลด (เก็บใน SQLite ไม่ใช้ FAISS)
                             law_citations.py = อ่านมาตราจากคำถาม/ฟิลด์ law → เติมคดีที่อ้างมาตรานั้นเข้ากองก่อน rerank
                             case_numbers.py = เลขคดีในคำถาม ("ฎีกาที่ 52/2567") → หาตรงตัว (ค้นแบบความหมายหาเลขคดีไม่เจอ)
                             สคริปต์ build: chunk_builder, build_chunk_embeddings, merge_chunk_embeddings, build_doc_sparse
                             (build เต็ม); update_index.py = rebuild แบบ incremental หลังข้อมูลเปลี่ยน (ใช้ตัวนี้)
                             reranker อ่าน chunk พร้อม header เลขคดี + หมวดกฎหมาย (`rerank_text`) แบบเดียวกับตอน embed
                             headnote ยาว >1500 ตัวอักษร → แบ่งเป็นหลายส่วนซ้อนกัน id `<docid>_0_<k>`; dense ยุบเหลือ 1 ผล/คดี
src/generation/              generate_answer.py, prompts.py, case_analysis.py (เทียบสำนวนกับฎีกา ข้างล่าง)
worker/                      RunPod worker ตัวเดียว: query encoder (dense+sparse) + reranker + LLM (vLLM) — ดู deploy/runpod.md
tests/                       78 tests (client RunPod, OCR, case_analysis, context block, มาตรา, เลขคดี)
data/                        judgment_chunks.jsonl (550,704 chunks ตัดตามโครงสร้างคำพิพากษา), docid_index.json — ไม่อยู่ใน git
embeddings/                  judgment_chunks_bge-m3-nitibench/ (~5.4GB), doc_sparse_bge-m3-nitibench/doc_sparse.npz (ฝั่ง lexical)
```

`case_analysis.py`: สรุปสำนวนแบบ map-reduce (ช่วงละ ~6,000 ตัวอักษร, map ขนาน 8, ยาวเกิน 24 ช่วงอ่านส่วนต้น 16 + ส่วนท้าย 8 ข้ามช่วงกลาง เพราะข้อสรุปของสำนวนอยู่ท้าย) → ประเด็น ≤4
+ ข้อเท็จจริงเป็นคำค้น → interleave ผลค้นทีละประเด็น (คะแนน rerank ~1.0 เท่ากันหมด ไม่งั้นประเด็นเดียวกินทุกที่) → เขียนเทียบ 2 call
(รายฎีกา แล้วแนวโน้ม + ข้อเท็จจริงที่ควรตรวจ) เพราะ worker จำกัด 2048 token/call

ข้อสรุปที่เคยวัด (ไฟล์ผลลบแล้ว): rerank ช่วย retrieval มากสุด; query rewriting ไม่ช่วย retrieval แต่คำตอบดีสุด;
sparse ชนะ BM25 (Hit@5 .56→.58, Hit@20 .64→.73); โมเดลใหญ่บน Colab มีแค่ qwen2.5-32b ที่ชนะ typhoon 4B

## `rag_webapp/` — เว็บ (LIVE)

```
server.py        FastAPI (uvicorn ใน main()); route เป็น def ธรรมดา (thread pool); error ทุกตัวเป็น JSON {"error"}; ปิด /docs
chat.py          แชท: LLM router ตัดสินว่าต้องค้นไหม + เขียนคำค้นใหม่; โมดูล router/decompose/hybrid/rerank;
                 LLM ได้บทสรุปย่อของคดีคู่กับ chunk ที่ค้นเจอ; มาตราที่ผู้ใช้ระบุ = เติมผู้สมัครก่อน rerank (ไม่กรอง/ไม่ดันคะแนน);
                 เลขคดีที่ระบุ = ขึ้นอันดับแรกเสมอ (ไม่มีในฐานข้อมูล → บอก LLM ให้แจ้งตามจริง);
                 หลายคำค้น (แตกประเด็น) = ผลัดกันเลือกทีละประเด็น (`take_turns`) ไม่เรียงคะแนนดิบข้ามคำค้น;
                 record ซ้ำ (เลขคดีเดียวกัน/เลขรวม "1131 - 1132" + headnote คล้ายกัน ≥90% หลังปรับชื่อกฎหมายให้เหมือนกัน) ตัดเหลือตัวเดียว (`drop_repeats`)
cases.py         สำนวน: ตรวจชนิดไฟล์จากเนื้อไฟล์, อ่าน PDF/DOCX/TXT, สแกน → OCR, chunk + embed เบื้องหลัง,
                 **ลบไฟล์ต้นฉบับทันทีหลังอ่าน** เก็บแค่ข้อความ/chunk/vector
db.py            SQLite data/app.db: users (PBKDF2), sessions, compare_runs, chats, chat_messages, llm_usage,
                 cases, case_documents, case_chunks, case_analyses, account_flags (admin + ยินยอมวิจัย),
                 compare_ratings (คะแนนวิจัย) — schema versioning ดูข้อควรรู้ข้างบน
index.html       หน้าล็อกอิน + 3 โหมด: เทียบ RAG / แชท / สำนวนคดี
admin.html       รายงานผลวิจัย `/admin` (เฉพาะ admin; static/js/admin.js, สถิติใน research_stats.py — stdlib, ไม่มี scipy)
static/js/       ES modules (main.js เป็นทางเข้า; i18n.js = classic script ข้อความ TH/EN)
static/app.css   CSS ที่ build แล้ว (commit ไว้) — ซอร์สใน frontend/ (Tailwind 3.4.17): แก้แล้ว `npm run build` ในโฟลเดอร์นั้น
manage_users.py  สร้าง/เปลี่ยนรหัสบัญชี, `admin <ชื่อ> [--off]`; backup_db.py (backup รายวัน); runpod_watchdog.py (ปลุก worker ที่ค้าง)
requirements.txt / requirements-server.txt   dev / ที่เซิร์ฟเวอร์ติดตั้ง (pin ทุกตัว)
tests/           unit tests 240 ตัว (~6 วิ, TestClient + db ชั่วคราว, ไม่ใช้ GPU/LLM จริง) + e2e_ui.py (Playwright, รันแยก)
```

API หลัก: `/api/auth/*`, `/api/health` (public: db/index/llm/version), `/api/generate{,_naive,_advanced,_modular}`
(การ์ด 4 ใบ: Non RAG / Naive / Advanced / **Advanced RAG + Decomposition** — ชื่อเดิม "Modular RAG" เปลี่ยนแค่ชื่อที่แสดงใน v2.2.2,
key `mod`/endpoint/`compare_modular` คงเดิม; รับ `filters: {top_k 1-10, year_from, year_to}` (ไม่เลือก top_k = `CARD_TOP_K` 5 คดีเท่ากันทั้ง 3 การ์ด RAG ตั้งแต่ v2.2.3), `"stream": true` = NDJSON — การ์ด 3–4 ค้นผ่าน
`server.find_cases` ตัวเดียวกับแชท (เลขคดี, มาตรา, ตัด record ซ้ำ, บทสรุปย่อ); Naive = dense ล้วน ตั้งใจไม่แตะ;
แก้การค้น/prompt ของการ์ด → ขยับ `CARD_PIPELINE_VERSION` ซึ่งติดไปกับผลทุกการ์ด (`pipeline`) และคะแนนวิจัย), `/api/chats/*`, `/api/history/*`,
`/api/case/<docid>` (คดีเต็ม), `/api/cases/*` (สำนวน: อัปโหลด, ค้น, `POST .../analyze` = เทียบฎีกาแบบ NDJSON) — ทุก /api ยกเว้น
auth/health/models ต้องล็อกอิน; กด STOP = ปิด stream + ยกเลิกงาน RunPod + บันทึกคำตอบครึ่งเดียว; ทุก LLM call บันทึกลง `llm_usage`;
คำตอบยาวได้ 2048 token (เพดาน worker) ชนเพดาน = `cut_off` + ป้ายเตือน; คำค้นย่อยจาก decompose ตัดเลขมาตราที่คำถามไม่ได้ระบุ (`drop_unasked_sections`)

**คะแนนวิจัย** (หน้าเทียบ RAG, `static/js/rating.js`): ปุ่ม 0–5 ที่หัวการ์ด (แทน LIVE) → ครบ 4 การ์ด = บันทึกทันทีและล็อก
(`POST /api/history/<id>/rating`, ครั้งเดียวต่อผลเทียบ, เฉพาะผลที่ทั้ง 4 การ์ดตอบสำเร็จ) — ก่อนให้คะแนนครั้งแรกต้องกดยินยอม
(`POST /api/research/consent`); แก้ข้อความแจ้ง/เกณฑ์ (i18n.js `consent.*` / `rating.r0-5`) → ขยับ `RESEARCH_CONSENT_VERSION` /
`RATING_RUBRIC_VERSION` ใน server.py; คะแนนเก็บสำเนาคำถาม+คำตอบเอง ลบประวัติแล้วไม่หาย — **ห้ามลบ/แก้ `compare_ratings` = ข้อมูลวิจัย**;
`/api/admin/*` (ratings, ratings/<id>, export csv|json, usage) ต้องเป็น admin

รัน local: `python server.py` → http://127.0.0.1:8000/ — ตั้งค่าทั้งหมดผ่าน env หรือ `.env` ที่ root (ตัวอย่างใน `.env.example`, env จริงชนะ)

**ก่อน deploy**: `python -m unittest discover -s tests` ใน `rag_webapp/` และ `rag_pipeline/` (deploy.sh รันให้อยู่แล้ว)
+ `python tests/e2e_ui.py` เมื่อแก้หน้าเว็บ (`--shots DIR` เก็บภาพไว้เทียบก่อน/หลัง)
**หลัง deploy**: `python deploy/smoke.py --cases` (+ `--ocr` เมื่อแตะส่วน OCR) — ยิงเว็บจริงด้วยบัญชีสำรอง **user0009**
(ไม่ได้แจกใคร): หน้าเว็บ, ล็อกอิน, การ์ด 4 ใบพร้อมกัน, stream, แชท, ดูคดี, สำนวน (อัป → ค้น → เทียบฎีกา), OCR; ลบของที่สร้างเอง;
worker เย็นการ์ดแรกรอ ~3.5 นาที, OCR worker เย็นรอ ~7 นาที

## Production — Hetzner + RunPod (ประวัติ — เซิร์ฟเวอร์ถูกลบ 2026-12-21)

> ไม่มีเซิร์ฟเวอร์แล้ว: ห้ามรัน `deploy.sh` / `smoke.py` / ssh ไป IP เดิม — กลับมาทำต่อ = ตั้งเครื่องใหม่ตาม `deploy/server-setup.md`
> (IP และ URL ใหม่) แล้วอัป backup `app.db` ล่าสุดขึ้นไป; RunPod endpoint ยังอยู่ (min workers 0 ไม่มีงาน = ไม่เสียเงิน)
> ข้อมูลด้านล่างคือสภาพตอนที่ยัง LIVE

- **เว็บ**: Hetzner CAX31 `thai-legal-rag` (Arm64, 16GB), IP `<server-ip>` — `ssh -i ~/.ssh/id_ed25519_hetzner rag@<server-ip>`
  (key นี้มีอยู่แล้ว อย่าสร้างใหม่); ssh ด้วย key เท่านั้น แต่ root ยังเข้าด้วย key ได้ (`PermitRootLogin without-password`)
- **GPU**: RunPod Serverless 2 endpoint — `embed-rerank-typhoon4b` (`k0jjrbvbbg4vxw`: encoder + reranker + LLM typhoon2.5-qwen3-4b)
  และ `typhoon-ocr` (`zzhweym1niotep`) — ค่าทุกช่อง, การ build worker image, เวอร์ชันแอป↔worker: **`deploy/runpod.md`**
- **โครงบนเครื่อง**: `~/releases/vX.Y.Z/` (โค้ด + `.venv` + `VERSION`), `~/shared/` (ข้อมูล + `app.db` + `.env`) symlink เข้าทุก release,
  `~/app` → release ที่รันอยู่; เก็บแค่ current + previous — ตั้งเครื่องใหม่ตั้งแต่ศูนย์: **`deploy/server-setup.md`**
- **deploy** (Git Bash ในเครื่อง): `deploy/deploy.sh vX.Y.Z` = tests ของ tag → อัป → `.venv` → backup app.db → สลับ → รอ
  `/api/health` (ไม่ขึ้น = ถอยกลับเอง) → ขยับ branch `live`; `deploy.sh rollback` (~12 วิ), `deploy.sh status`,
  `deploy.sh config-diff` (เทียบ `deploy/systemd/*` + `deploy/Caddyfile` กับบนเซิร์ฟเวอร์ — แก้ฝั่งไหนให้ก๊อปอีกฝั่งด้วย)
- **services**: `rag-webapp` (127.0.0.1:8000, MemoryMax 13G, RAM ~6.5GB), Caddy (HTTPS sslip.io, `flush_interval -1` สำหรับ stream),
  `rag-db-backup.timer` (03:30 ทุกวัน, เก็บ 14 ไฟล์ใน `~/shared/rag_webapp/data/backups/`; deploy/rollback เก็บเพิ่มใน `pre-deploy/`),
  `rag-runpod-watchdog.timer` (ทุก 5 นาที: งานค้างคิว ≥15 นาทีโดยไม่มี worker running → max workers 0 → คืนค่าเดิม, ≤2 ครั้ง/ชม.;
  แจ้งผ่าน ntfy topic `<ntfy-topic>` + `journalctl -u rag-runpod-watchdog`; ต้องใช้ API key ที่แถว graphql = Read/Write)
- **env production**: `deploy/env.production.example` (ปิดสมัครสมาชิก, secure cookie, trust proxy, rate limit)
- **บัญชี**: `manage_users.py` บนเซิร์ฟเวอร์ — user0001–user0010, โพยที่ `Desktop/RAG webapp accounts.txt` (นอก repo)
- **ก่อนลบเครื่อง**: Hetzner Backups หายไปพร้อมเครื่อง → ดึง backup db มาก่อน:
  `scp -i ~/.ssh/id_ed25519_hetzner "rag@<server-ip>:shared/rag_webapp/data/backups/app-*.db.gz" ~/Desktop/thai-legal-rag-db-backups/`

## Git

- repo เดียวที่โฟลเดอร์บนสุด, **ไม่มี remote** — track แค่ 3 โฟลเดอร์โค้ด + `deploy/`, `CLAUDE.md`, `CHANGELOG.md`, `.env.example`,
  `.gitignore`/`.gitattributes` (allowlist); ไม่ track `judgments_json/`, `*/data/`, `rag_pipeline/embeddings/`, `.env`, `app.db`
- **ปล่อยเวอร์ชัน**: งานใหม่บน `feat/...` → merge เข้า `main` → อัปเดต `CHANGELOG.md` → commit `Release version X.Y.Z` + annotated tag
  `vX.Y.Z` (semver) → `deploy/deploy.sh vX.Y.Z` → `smoke.py`; branch `live` = ตัวที่รันบนเซิร์ฟเวอร์ (deploy.sh ขยับให้)
- `git archive` ข้าม tests/frontend/design/worker/deploy/CLAUDE.md (`.gitattributes` export-ignore) — เซิร์ฟเวอร์ได้แค่ที่ต้องรัน
- สำรองนอกเครื่อง: `git bundle create <ไฟล์> --all` หลังปล่อยเวอร์ชัน (ผู้ใช้เก็บไฟล์เอง); กู้ด้วย `git clone <ไฟล์>`

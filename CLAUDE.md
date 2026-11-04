# CLAUDE.md — ภาพรวมโปรเจกต์นี้

โฟลเดอร์นี้ไม่ใช่โปรเจกต์เดียว แต่เป็น **dataset ดิบ 1 ชุด + โปรเจกต์ที่ต่อยอดกันเป็นชั้น ๆ 3 โปรเจกต์**
ทั้งหมดหมุนรอบข้อมูลเดียวกัน: **คำพิพากษาศาลฎีกาไทย (Thai Supreme Court / "ฎีกา")**

```
judgments_json/                    (dataset ดิบ, 113,842 คดี — ชุดใหม่ ต.ค. 2026)
        │
        ▼
embedding_index/                    (เดิม embedding_project/) corpus.jsonl
        │                           + models_config.py (เดิมเป็นโปรเจกต์เทียบ embedding 5 แบบ)
        ▼  (reuse แบบ read-only ผ่าน ../embedding_index)
rag_pipeline/                       โปรเจกต์ 2: RAG pipeline กลาง (ModuleConfig:
        │                           chunking → hybrid sparse+dense → rerank → query-rewrite)
        │                           (เดิมชื่อ rag_eval/, เปลี่ยนชื่อ 2026-10-05)
        └──▶ rag_webapp/            (เดิม rag_chatbot_webui/) เว็บแดชบอร์ดเทียบ RAG
                                    4 แบบสด ๆ ผ่าน Ollama (reuse retrieval code
                                    ของ rag_pipeline)

(rag_production_bundle/ ถูกลบแล้ว 2026-10-20 — สำเนา stale ของ embeddings/judgments/hf_cache;
 ตอน deploy ให้ sync จากโฟลเดอร์ตัวจริงโดยตรง)
```

**เปลี่ยนชื่อโฟลเดอร์ 2026-10-07**: `embedding_project/` → `embedding_index/`,
`rag_chatbot_webui/` → `rag_webapp/` (ตัวแปรใน config เป็น
`EMBEDDING_INDEX_DIR`/`EMBEDDING_INDEX_SRC`)

ลำดับเวลาโดยประมาณ: `embedding_project` (ปลาย ก.ค. 2026) → `rag_eval` (ต้น–กลาง ส.ค.) →
Colab bigger-model (8–11 ส.ค.) → `rag_chatbot_webui` (17–20 ส.ค.) → re-chunk ตามโครงสร้างคำพิพากษา + จัดระเบียบ (ต.ค. 2026).

**ทำความสะอาดแล้วเมื่อ 2026-09-09**: ลบ `legal_datasets/` ทิ้ง (เป็น dataset ที่โหลดมาเช็คว่า
join กับ `judgments_json/` ได้ไหม แล้วพบว่าไม่ได้ใช้จริง) และลบไฟล์ขยะ `__pycache__/`, `*.pyc`,
log ค้าง (`judge4_run.log`, `judge5_run.log`, `tier4_run.log`, `tier5_run.log`,
`server.err.log`, `server.out.log`) ทั่วโปรเจกต์ — ไฟล์เหล่านี้ regenerate ได้เองเวลารันใหม่
ไม่ต้องเสียดาย

**ลบบันทึกการทดลองเก่าทั้งหมดแล้วเมื่อ 2026-10-13** (ผู้ใช้สั่ง): `rag_pipeline/results/` (archive_crfcut_chunks,
bigger_models_colab, sparse_experiment), `PROGRESS_NOTES.md`, `src/eval/` + `data/eval_questions.jsonl`,
`embedding_index/evaluation_results.json` + `qualitative_example_*.txt` — เหลือแค่โค้ดที่ระบบใช้จริง + สคริปต์ build index

---

## `judgments_json/` — dataset ดิบ (จำเป็น, ห้ามลบ)

**นี่คือฐานข้อมูลหลักที่ทุกโปรเจกต์พึ่งพา** — ห้ามแก้ไข/ลบเด็ดขาด

- **เปลี่ยนเป็นชุดใหม่เมื่อ 2026-10**: 113,842 records, layout `<ปี>/<เลขคดี>-<ปี>[-<docid>].json`
  + `index.csv` (docid,year,case_number,file — ใช้ map docid→ไฟล์เสมอ เพราะเลขคดีซ้ำกันได้)
  + `judgments.jsonl` (ทุก record ในไฟล์เดียว) — `judgments_txt/` ถูกลบไปแล้ว
  (ผู้ใช้เคยวางเข้ามาในชื่อ `judgement_json/` แล้วเปลี่ยนกลับเป็นชื่อเดิมเมื่อ 2026-10-05)
- แต่ละ record มี field: `docid`, `year`, `case_number`, `sections.law` (มาตราที่อ้าง),
  `sections.short_text` (สาระบัญญัติ/headnote), `sections.long_text` (เนื้อคำพิพากษาเต็ม), ฯลฯ
- คดีตั้งแต่ปี พ.ศ. ~2464–2569; มี 1,165 ไฟล์ที่เป็น placeholder เปล่า (ปี 0) — ถูก drop ออกตอนสร้าง corpus
- encoding เป็น UTF-8 ทุกไฟล์จริง ๆ — ถ้าเห็นภาษาไทยเพี้ยนตอนดูใน terminal บน Windows
  (cp874) ให้เข้าใจว่าเป็นปัญหา console codepage ไม่ใช่ตัวไฟล์ (ดูรายละเอียดใน
  `embedding_index/README.md` หัวข้อ "Encoding gotcha")

## `embedding_index/` (เดิม `embedding_project/`) — corpus (จำเป็น)

เดิมเป็นโปรเจกต์เทียบวิธี embed 5 แบบ — ของเก่าลบหมดแล้ว ตอนนี้เหลือหน้าที่เป็นแหล่ง corpus +
`models_config.py` ให้ `rag_pipeline/`

```
README.md                    อธิบาย corpus + Encoding gotcha
data/corpus.jsonl             corpus ที่ clean แล้ว (embed_text = law + short_text) — ไม่อยู่ใน git
src/build_corpus.py           สร้าง corpus.jsonl จาก judgments_json/
src/models_config.py          registry ของโมเดล embedding (hf_name, query prefix) — rag_pipeline import ใช้
```

**`rag_pipeline/` ใช้โฟลเดอร์นี้แบบ read-only** ผ่าน path `../embedding_index` (ดู `rag_pipeline/config.py`)
— dense retriever หลักคือ `bge-m3-nitibench` (fix ไว้ที่ `config.DENSE_MODEL_KEY`)

## `rag_pipeline/` (เดิม `rag_eval/`) — โปรเจกต์ 2: RAG pipeline กลาง (จำเป็น)

โค้ด retrieval/generation กลางที่ `rag_webapp/` import ไปใช้ — path ถูกเลือกด้วย `ModuleConfig`
(`src/rag_modules.py`: chunking / hybrid (`lexical="sparse"` เป็น default) / rerank / query_rewrite)

**ยกเลิกการวัดผลเป็น tier/level ทั้งหมดแล้ว (2026-10-09)**: ลบโค้ด ladder (`tier_configs.py`, `run_tier.py`,
`judge.py`, `judge_sanity_check.py`, `compute_retrieval_metrics.py`, `compare_report.py`, `sparse_experiment.py`,
`iterative.py`) + `results/tier_*` + BM25 ทิ้งแล้ว — ผู้ใช้จะไม่วัดฝั่ง generation, ไม่รัน tier, ไม่เพิ่มคำถาม eval,
ไม่ทำ Level 6 — **อย่าเสนองานเหล่านี้กลับมาอีก**

```
README.md                    โครงสร้าง module + วิธี rebuild index
config.py                    รวม path ไปยัง judgments_json/ และ embedding_index/ (sibling reuse)
src/rag_modules.py           ModuleConfig = flag ของแต่ละ module — rag_webapp ใช้ตัวนี้
src/pipeline.py              retrieve()/generate() spine กลาง
src/retrieval/               dense.py, chunk_dense.py, sparse.py, hybrid_fusion.py, rerank.py, query_rewrite.py
                             + remote_models.py (client เรียก query encoder + reranker + LLM บน GPU endpoint, RemoteOCR บน endpoint OCR)
                             + case_files.py (chunk + ค้น hybrid ในสำนวนที่ผู้ใช้อัปโหลด — เก็บใน SQLite ไม่ใช้ FAISS)
                             + สคริปต์ build: chunk_builder.py, build_chunk_embeddings.py, merge_chunk_embeddings.py, build_doc_sparse.py
src/generation/              generate_answer.py, prompts.py
                             + case_analysis.py (2026-10-27): เทียบสำนวนกับฎีกา — สรุปสำนวนแบบ map-reduce (ช่วงละ ~6,000 ตัวอักษร,
                               map ขนาน 4, สำนวนสั้นข้าม map, ยาวเกิน 16 ช่วงอ่านแค่ส่วนต้น) → ประเด็น ≤4 + ข้อเท็จจริงเป็นคำค้น →
                               interleave ผลค้นทีละประเด็น (ไม่งั้นประเด็นเดียวกินทุกที่ เพราะคะแนน rerank ~1.0 เท่ากันหมด) →
                               เขียนเทียบ 2 call (รายฎีกา แล้ว แนวโน้ม+ข้อเท็จจริงที่ควรตรวจ) เพราะ worker จำกัด 2048 token/call
worker/                      RunPod Serverless worker ตัวเดียวรวม 3 อย่าง (handler.py + llm.py + Dockerfile):
                             query encoder (dense+sparse) + reranker + LLM (vLLM 0.31, streaming) — cold start ครั้งเดียว
                             — เปิดใช้ด้วย env `RAG_MODEL_ENDPOINT` + `RUNPOD_API_KEY` (+ `RAG_LLM_BACKEND=runpod`); index ยังอยู่ local เสมอ
                             (ทดสอบ 2026-10-17: ผลค้น local vs remote ตรงกัน 100%, ฝั่ง server ไม่ import torch, RAM ~5–8GB)
tests/test_remote_models.py  RunPod client/polling/streaming/cancel, encoder cache, worker input validation, OCR
tests/test_case_analysis.py  map-reduce สรุปสำนวน, คำค้น, interleave, prompt เทียบฎีกา (รวมทั้งโฟลเดอร์ 47 tests)
data/                        judgment_chunks.jsonl (535,398 chunks, ตัดตามโครงสร้างคำพิพากษา), docid_index.json — ไม่อยู่ใน git
embeddings/judgment_chunks_bge-m3-nitibench/   chunk-level embeddings (~5.4GB; ก้อนใหญ่สุดในโฟลเดอร์นี้)
embeddings/doc_sparse_bge-m3-nitibench/doc_sparse.npz   sparse head ระดับเอกสาร 58MB — ฝั่ง lexical ของ hybrid (แทน BM25)
```

**ผลสรุปที่เคยวัดไว้ (ไฟล์ผลลบแล้ว เหลือแค่ข้อสรุป)**: rerank ให้ retrieval ดีขึ้นสุด; query rewriting ไม่ช่วย retrieval แต่คำตอบดีสุด;
sparse ชนะ BM25 ทุก tier (tier 4 strict Hit@5 .56→.58, Hit@20 .64→.73)

**LLM มี 2 backend** (`RAG_LLM_BACKEND`): `ollama` (default, local — ต้อง `ollama serve` +
`scb10x/typhoon2.5-qwen3-4b`) หรือ `runpod` (vLLM ใน worker ข้างล่าง)

### RunPod deploy (2026-10-20)

- **Image**: `<dockerhub-user>/thai-legal-rag-worker:1.0.0` (Docker Hub, public; digest `sha256:47f1087a…`; endpoint pin ด้วย digest; tag แบบ semver -- build ใหม่ให้ขึ้นเลขเวอร์ชัน)
  — base `vllm/vllm-openai:v0.31.0` (CUDA 13 → endpoint ต้อง minCuda 13.0); encoder+reranker bake อยู่ใน image,
  **LLM ไม่อยู่ใน image** — เลือกด้วย env `LLM_MODEL` + ช่อง **Model** ของ endpoint (RunPod model cache, ตั้งใน console เท่านั้น)
  — Dockerfile: runpod==1.10.0 (1.11+ ชน fastapi ของ vLLM), sentence-transformers ลงแบบ `--no-deps`
  (ไม่งั้น pip ดาวน์เกรด NCCL ของ vLLM), build fail ถ้า `pip check` แย่กว่า base image
- **Endpoint** `embed-rerank-typhoon4b` = `k0jjrbvbbg4vxw` (`https://api.runpod.ai/v2/k0jjrbvbbg4vxw`):
  LLM `typhoon-ai/typhoon2.5-qwen3-4b`, GPU pool AMPERE_24 ($0.69/ชม.) + ADA_24 สำรอง, workers 0/1, idle 30 นาที, FlashBoot
  — `LLM_GPU_MEMORY_UTILIZATION=0.70` (0.85 พังบนการ์ด 24GB: encoder+reranker กินก่อน ~4.7GB)
  — ทดสอบแล้ว: encode 0.4 วิ, generate ~40 token/วิ; cold start ครั้งแรก ~4 นาที (pull image) + โหลด/compile LLM ~2.5 นาที
  — เปลี่ยน env/Model แล้ว worker เก่า (`isStale`) ยังรับ job ต่อ → ตั้ง max workers 0 แล้วกลับเป็น 1 เพื่อบังคับเปลี่ยน
- **OCR endpoint** `typhoon-ocr` = `zzhweym1niotep` (สร้าง 2026-10-26, สำหรับไฟล์สแกนใน Case files): image RunPod สำเร็จรูป `runpod/worker-v1-vllm:v2.28.0`
  (vLLM 0.30.0, CUDA 13) + `MODEL_NAME=typhoon-ai/typhoon-ocr1.5-2b` (ชื่อเดิม scb10x/… redirect มาที่นี่), `MAX_MODEL_LEN=16384`,
  `LIMIT_MM_PER_PROMPT={"image":1}` (ต้องเป็น JSON — `image=1` ทำ vLLM ไม่ยอมเริ่ม); GPU AMPERE_16 ($0.58/ชม.) + AMPERE_24 สำรอง, workers 0/1, idle 120 วิ, FlashBoot
  — ทดสอบแล้ว: cold start ~3 นาที (โหลด+compile), อ่านภาพไทย 1 บรรทัดได้ตรงทุกตัวใน ~1 วิ; เปิดใช้ด้วย `RAG_OCR_ENDPOINT` ใน `.env`
  — API key ใน `.env` ต้องได้สิทธิ์ทั้งสอง endpoint (เพิ่มสิทธิ์แล้ว 2026-10-27; ก่อนเพิ่มได้ 403, เพิ่มแล้วรอสักครู่กว่าจะมีผล)
  — ทดสอบผ่านเว็บแล้ว (2026-10-27): PDF สแกน 2 หน้า → OCR → embed → ค้นในคดี ~10 วิ ตอน worker อุ่น (ตอนเย็นรอปลุก encoder ~3 นาที)
- **ตั้งค่า server**: `.env` ที่ root (git-ignore; template = `.env.example`) — `server.py` อ่านเองตอนเริ่ม
- ทดสอบ server.py → endpoint จริงแล้ว (2026-10-20): `/api/health` 200, การ์ดทั้ง 4 ตอบได้ + อ้างคดีถูก, streaming (`GET /stream`)
  token แรก ~5 วิ, ยิง 4 request พร้อมกันผ่านหมด (~31 วิ), `llm_usage` บันทึกครบ — ตอน worker เย็น request แรกรอ ~3 นาที
  (worker สถานะ `INITIALIZING` ที่ RunPod เปิดเผื่อไว้เองไม่คิดเงิน คิดเฉพาะตัวที่ handler รันอยู่ — ดู `list-endpoint-workers`)

### Hetzner deploy (LIVE 2026-10-21) — https://<server-ip-dashed>.sslip.io

- **เครื่อง** `thai-legal-rag` = **CAX31** (Arm64, 8 vCPU/16GB/160GB, €20.99/เดือน + IPv4 + Backups), Nuremberg, Ubuntu 24.04, IP `<server-ip>`
  (CX43 x86 หมดทุก location ตอนสร้าง) — firewall `rag-fw` เปิดแค่ 22/80/443; SSH: `ssh -i ~/.ssh/id_ed25519_hetzner rag@<server-ip>`
  (key นี้มีอยู่แล้ว อย่าสร้างใหม่); ssh ด้วย key เท่านั้น (PasswordAuthentication no) แต่ root ยังเข้าด้วย key ได้ (PermitRootLogin without-password), fail2ban, swap 4GB
- **โครงบนเครื่อง (release folders, ตั้งแต่ v2.0.1)**: `~/releases/vX.Y.Z/` = โค้ดของ tag นั้น (`git archive`; `.gitattributes` export-ignore
  tests/frontend/design/worker/CLAUDE.md) + `.venv` ของตัวเอง (จาก `rag_webapp/requirements-server.txt` ที่ pin ไว้ — ไม่มี torch เพราะ
  encoder/reranker/LLM อยู่บน RunPod) + `VERSION` (แสดงใน `/api/health` เป็น `version`) — `~/shared/` = ข้อมูลที่ทุก release ใช้ร่วม
  (judgments_json, embedding_index/data, rag_pipeline/data, rag_pipeline/embeddings, rag_webapp/data = app.db + backups, `.env` chmod 600)
  symlink เข้าแต่ละ release — `~/app` = symlink ไป release ที่รันอยู่ (systemd/Caddy/timer รู้จักแค่ `~/app`, ExecStart = `~/app/.venv/bin/python`),
  `~/releases/.previous` = release ก่อนหน้า; เก็บไว้แค่ current + previous (เก่ากว่านั้นเอาจาก git tag)
- **deploy** (จากเครื่อง local, Git Bash): `deploy/deploy.sh vX.Y.Z` = รัน tests ของ tag ใน worktree สะอาด → อัป `git archive` ไป `~/releases/<tag>`
  (ไม่เขียนทับ release ที่เสร็จแล้ว — แก้แล้วให้ออก tag ใหม่) → link shared → สร้าง .venv → backup app.db (`data/backups/pre-deploy/`) → สลับ `~/app`
  → restart → รอ `/api/health` (db + index ok + version ตรง) ไม่ขึ้นใน ~2 นาที = ถอยกลับเองอัตโนมัติ → ลบ release เก่า → ขยับ branch `live`
  — `deploy/deploy.sh rollback` = กลับไป release ก่อนหน้า (~10 วิ), `deploy/deploy.sh status` = ดูว่ารันอะไร + health,
  `deploy/smoke.py` = smoke test เว็บจริงหลัง deploy (ดูหัวข้อ rag_webapp "ก่อน deploy ใช้จริง");
  `deploy/` ยังมี: `server-setup.md` (ตั้งเครื่องใหม่ตั้งแต่ศูนย์), `runpod.md` (ค่าทุกช่องของ 2 endpoint + เวอร์ชันแอป↔worker image),
  `systemd/` + `Caddyfile` (สำเนาตรงกับบนเซิร์ฟเวอร์ — `deploy.sh config-diff` เทียบให้; แก้ฝั่งไหนให้ก๊อปอีกฝั่งด้วย), `env.production.example`;
  restart โหลด index ~10 วิ, RAM ~6.5GB; ข้อมูลใหญ่ใน `~/shared` อัปครั้งเดียวด้วย tar ผ่าน ssh (judgments_json ไม่รวม judgments.jsonl)
- **service** `rag-webapp` (systemd, `MemoryMax=13G`) ฟัง 127.0.0.1:8000; **Caddy** (`/etc/caddy/Caddyfile`) ทำ HTTPS ให้ sslip.io อัตโนมัติ,
  `flush_interval -1` สำหรับ streaming, http://IP redirect ไป https
- **env สำหรับ production** (ปิดหมดเป็น default ตอนรัน local): `RAG_REGISTRATION_CLOSED=1` (ปุ่มสมัครเป็นสีเทา, register → 403),
  `RAG_SECURE_COOKIE=1`, `RAG_TRUST_PROXY=1` (IP จาก X-Forwarded-For — ใช้ทั้ง rate limit และ log), `RAG_AUTH_RATE_LIMIT=10`,
  `RAG_LLM_RATE_LIMIT=60`, `RAG_RATE_WINDOW=600` (ตัวนับอยู่ใน RAM — restart = ล้าง)
- **บัญชี**: สร้างด้วย `rag_webapp/manage_users.py` (add/passwd/list) บนเซิร์ฟเวอร์ — user0001–user0010 รหัสสุ่ม 6 หลัก,
  โพยอยู่ที่ `Desktop/RAG webapp accounts.txt` (นอก repo) — `app.db` บนเซิร์ฟเวอร์เป็นคนละไฟล์กับในเครื่อง ห้ามอัปทับ
- **backup `app.db`** (2026-10-26): `rag_webapp/backup_db.py` (SQLite online-backup API → `PRAGMA integrity_check` → gzip, เก็บ 14 ไฟล์ล่าสุด)
  รันทุกวัน 03:30 (เวลาไทย) ด้วย systemd `rag-db-backup.timer` → `~/app/rag_webapp/data/backups/` (chmod 700/600; อยู่ใน `~/shared/rag_webapp/data/` จึงไม่ขึ้นกับ release)
  + Hetzner Backups (snapshot ทั้งเครื่อง) — **ลบเครื่องแล้ว backup ของ Hetzner หายด้วย** → ดึงสำเนามาเครื่อง local ก่อน:
  `scp -i ~/.ssh/id_ed25519_hetzner "rag@<server-ip>:app/rag_webapp/data/backups/app-*.db.gz" ~/Desktop/thai-legal-rag-db-backups/`
  กู้คืน: `sudo systemctl stop rag-webapp` → `gunzip -c <ไฟล์> > data/app.db` → `sudo systemctl start rag-webapp`
- **RunPod watchdog** (2026-10-29, หลัง worker ค้าง INITIALIZING "model pending download" 2 วันเมื่อ 26–28 ต.ค.): `rag_webapp/runpod_watchdog.py`
  รันทุก 5 นาทีด้วย systemd `rag-runpod-watchdog.timer` (อ่าน `~/app/.env` ผ่าน `EnvironmentFile`) — มีงานในคิวแต่ไม่มี worker running ≥15 นาที
  (cold start ปกติ ≤~7 นาที) → max workers 0 → รอ worker เก่าหาย (≤2 นาที) → คืนค่าเดิม; ≤2 ครั้ง/ชม./endpoint แล้วแจ้งอย่างเดียว;
  max workers = 0 (RunPod ปิดเองเมื่อไม่มีงาน 7 วัน) → แจ้ง ไม่แตะ — แจ้งผ่าน ntfy (`RAG_WATCHDOG_NTFY` ใน `.env` เซิร์ฟเวอร์, topic
  `<ntfy-topic>`) + `journalctl -u rag-runpod-watchdog`; state ใน `data/watchdog_state.json`; เฝ้า `RAG_MODEL_ENDPOINT` + `RAG_OCR_ENDPOINT`
  — ใช้ `RUNPOD_API_KEY` ตัวเดิม (Restricted แต่แถว graphql = Read/Write ซึ่งจำเป็นต่อการแก้ max workers — **อย่าลดเป็น None**)
- **tests ไม่อ่าน `.env`** (ตั้ง `RAG_ENV_FILE=os.devnull`) — เคยอ่านแล้วไปปลุก RunPod จริงตอนรัน test
- smoke test ผ่าน HTTPS (2026-10-21): การ์ด 4 ใบ 200 พร้อมกัน ~28 วิ (worker อุ่น), stream token แรก 1.3 วิ, ดูคดีเต็ม, แชท route→retrieval→token→done

## ผลทดลองโมเดลใหญ่บน Colab (ลบไฟล์ผลแล้ว 2026-10-13)

เคยเทียบ generation model ใหญ่บน Colab (gemma2-27b, qwen2.5-32b-instruct, typhoon2.5-qwen3-30b)
— สรุป: มีแค่ qwen2.5-32b ที่ชนะ baseline typhoon 4B

## `rag_webapp/` (เดิม `rag_chatbot_webui/`) — เว็บแดชบอร์ดเทียบ RAG สด (จำเป็น, สถานะ: LIVE บน Hetzner ตั้งแต่ 2026-10-21)

Dashboard สำหรับรันเทียบ 4 โหมด RAG (Non-RAG / Naive RAG / Advanced RAG / Modular RAG)
สด ๆ ผ่าน Ollama ในเบราว์เซอร์ — **reuse retrieval code จาก `rag_pipeline/` โดยตรง** (import
`pipeline.retrieve()` ข้ามโฟลเดอร์ ไม่ได้ก็อปโค้ดมาใหม่)

```
DESIGN.md            design tokens/theme ของหน้าเว็บ
design/ui_mockup.html mockup UI (ก่อนโค้ดจริง)
screenshot.png       screenshot หน้าจอ
index.html            โครง HTML ล้วน — หน้าล็อกอิน + 3 โหมด: เทียบ RAG (#compare) / แชท (#chat) / สำนวนคดี (cases)
static/js/            JS เป็น ES modules (2026-10-26, เดิมเป็นก้อนเดียวใน index.html): index.html โหลด main.js ตัวเดียว →
                        util, api, notices, prompt, cards, case-viewer, status, filters, exporter, history, settings,
                        auth, mode, compare, chat.js (หน้าแชท), cases.js (สำนวน: อัปโหลด/ค้น), case-analysis.js (เทียบฎีกา)
                        — i18n.js (window.I18N) ยังเป็น classic script โหลดก่อน
cases.py              สำนวนคดี: ตรวจชนิดไฟล์จากเนื้อไฟล์, อ่าน PDF/DOCX/TXT, ภาพสแกน → OCR, chunk + embed เป็นงานเบื้องหลัง,
                        **ลบไฟล์ต้นฉบับทันทีหลังอ่าน** เก็บแค่ข้อความ/chunk/vector
static/app.css        CSS ที่ build แล้ว (commit ไว้; เซิร์ฟเวอร์ไม่ต้องมี Node) + static/vendor/ (marked, DOMPurify)
frontend/             ซอร์สของ build: tailwind.config.js, src/app.css (สี --c-*/ธีมมืด/markdown), package.json
                        (Tailwind 3.4.17 + plugins เวอร์ชันเดียวกับ CDN เดิม) — แก้ class/CSS แล้วรัน `npm run build` ในโฟลเดอร์นี้
chat.py               logic แชท: LLM router ตัดสินใจว่าต้องค้นไหม + เขียนคำค้นใหม่จากบทสนทนา,
                        โมดูลเปิด/ปิดได้ (router / decompose / hybrid / rerank; preset Naive/Advanced/Modular)
db.py                 SQLite (data/app.db): users (PBKDF2), sessions (cookie HttpOnly), compare_runs, chats, chat_messages,
                        cases, case_documents, case_chunks, case_analyses (ผลเทียบฎีกาล่าสุดต่อสำนวน)
data/app.db           **ข้อมูลผู้ใช้จริง (บัญชี + ประวัติ + แชท) — ห้ามลบ**; สร้างเองตอนรันครั้งแรก
server.py             FastAPI app (รันด้วย uvicorn ใน `main()`; เดิมเป็น stdlib http.server จนถึง v1.0.1): เสิร์ฟ index.html + proxy ไปยัง LLM
                        - route เป็น `def` ธรรมดา → FastAPI รันบน thread pool; NDJSON stream = generator ที่ `_ndjson_lines` ปิดเสมอ
                          (เบราว์เซอร์กด STOP → ปิด LLM stream/ยกเลิกงาน RunPod + บันทึกคำตอบแชทครึ่งเดียวเป็น stopped)
                        - error ทุกตัวเป็น JSON `{"error": ...}` (`ApiError`), ปิด /docs /openapi.json, log `[server] <ip> "GET /x HTTP/1.1" 200 -` แบบเดิม
                        - dependencies: `requirements.txt` (fastapi/starlette/uvicorn pin เวอร์ชัน + httpx สำหรับ tests)
                        - /api/auth/{register,login,logout,me}; ทุก /api/* ยกเว้น auth กับ /api/models ต้องล็อกอิน
                        - /api/history (+ /import, /<id>) = ประวัติหน้าเทียบ ต่อบัญชี
                        - /api/chats, /api/chats/<id>, POST /api/chats/<id>/messages = แชท (NDJSON:
                          user_message → route → retrieval? → token… → done/error)
                        - /api/generate_naive     = dense search บน chunk index (module: chunking)
                        - /api/generate_advanced  = chunking + hybrid (sparse+dense) + rerank (ModuleConfig)
                        - /api/generate_modular   = query decomposition + per-sub-issue retrieval
                        - การ์ด RAG ทั้ง 3 รับ `filters: {top_k 1-10, year_from, year_to}` (ปี พ.ศ.)
                          กรองปีตั้งแต่ตอนค้น ผ่าน `year_range` ของ rag_pipeline (retrieval/year_filter.py)
                        - /api/case/<docid>       = คดีเต็มจาก judgments_json/ (หน้าต่างดูคดี)
                        - /api/cases (+ /<id>, /<id>/documents, /<id>/search) = สำนวนของผู้ใช้ (อัปโหลด multipart, ค้นในสำนวน)
                        - POST /api/cases/<id>/analyze = เทียบสำนวนกับฎีกา (NDJSON: stage(summarize n/total) → summary →
                          stage(search) → retrieval → stage(compare) → token… → done/error) — บันทึกเมื่อได้สรุปแล้ว แม้กด STOP;
                          ล้มก่อนได้สรุป = ผลเดิมไม่หาย; 409 ถ้ายังอ่านเอกสารไม่เสร็จ
                        - ส่ง `"stream": true` แล้วได้ NDJSON (meta → token… → done)
tests/test_server.py  unit tests (mock Ollama, ไม่ต้องมี GPU/embeddings) — ครอบคลุม JSON-parsing
                        retry, query decomposition, dedup, streaming, filters, error→HTTP-status mapping
tests/test_accounts_chat.py  บัญชี/session, History ต่อบัญชี, router + โมดูลแชท, chat streaming + การบันทึก
                        (ใช้ฐานข้อมูลชั่วคราวเสมอ ไม่แตะ data/app.db)
tests/test_llm_backend.py  backend ollama/runpod, การบันทึก llm_usage, /api/warmup, ตัวอ่าน .env
tests/e2e_ui.py       เดินทั้งหน้าใน Chromium (Playwright) กับ app จริง + LLM/การค้นปลอม: ล็อกอิน, แชท, ดูคดี, การ์ด 4 ใบ,
                        ตัวกรอง, export, ประวัติ, STOP, ธีม/ภาษา, มือถือ, session หมดอายุ — ไม่อยู่ใน unittest discover;
                        `--shots DIR` เก็บภาพไว้เทียบก่อน/หลังแก้หน้าเว็บ (ใช้ยืนยันว่าย้าย CSS/JS แล้วหน้าตาเหมือนเดิมทุกพิกเซล)
```

หน้าเว็บ (index.html, เพิ่ม 2026-10-12): streaming + ปุ่ม STOP, ดูคดีเต็ม, History (ต่อบัญชี)/Filters (แยกค่าหน้าเทียบกับแชท),
ไฮไลต์คดีที่หลายการ์ดค้นเจอตรงกัน, ตัวอย่างคำถาม, Export Markdown/JSON, คำเตือนกฎหมายที่ footer,
รองรับมือถือ (เมนู ☰), ธีมมืด (สีเป็น CSS variables `--c-*` ใน `frontend/src/app.css` สลับด้วย `html.dark`)

รันด้วย `python server.py` แล้วเปิด `http://127.0.0.1:8000/` — **ต้องมี `ollama serve` รันอยู่**
ตั้งค่าผ่าน env ได้ (2026-10-14): `RAG_HOST`, `RAG_PORT`, `OLLAMA_HOST`, `OLLAMA_NUM_CTX` (default 16384 —
ทุก call ส่ง num_ctx เท่ากัน ไม่งั้น Ollama reload โมเดล; ถ้าไม่ตั้ง Ollama ใช้ 4K แล้วตัด prompt ทิ้งเงียบ ๆ)
+ (2026-10-17) `RAG_DB_PATH`, `RAG_RETRIEVAL_DEVICE` (cpu|cuda), `RAG_MODEL_ENDPOINT`/`RUNPOD_API_KEY` (ย้าย encoder+reranker
ไป GPU endpoint; ปลุก endpoint เบื้องหลังตอนล็อกอิน/เปิดหน้า) — `GET /api/health` (public) = สถานะ db/index/llm, 200 หรือ 503
+ (2026-10-20) `RAG_LLM_BACKEND` (ollama|runpod), `RAG_LLM_MODEL`; ทุก env อ่านจาก `.env` ที่ root ได้ (env จริงชนะ);
POST /api/warmup + หน้าเว็บส่ง warmup ทุก 5 นาทีขณะแท็บเปิดและผู้ใช้ active (≤30 นาที); ทุก LLM call บันทึกลงตาราง `llm_usage`
สถานะ: การ์ดทั้ง 4 + แชท ใช้งานจริงแล้ว — production อยู่บน Hetzner + RunPod (ดูหัวข้อ "Hetzner deploy")
รัน local ใช้ Ollama เป็น default หรือตั้ง `RAG_LLM_BACKEND=runpod` ใน `.env`

**ก่อน deploy ใช้จริง**: รัน `python -m unittest discover -s tests -v` จากในโฟลเดอร์นี้ก่อนเสมอ
(179 tests, ~7 วินาที, HTTP tests ใช้ FastAPI TestClient + session cookie จริงบน db ชั่วคราว, ไม่พึ่ง Ollama/GPU — คุม regression ของ business logic เช่น JSON-fence
stripping, sub-query truncation, case_number dedup, error→HTTP-status mapping) แล้วต่อด้วย smoke test
กับ LLM จริงบน **RunPod** (`.env` ในเครื่องตั้ง `RAG_LLM_BACKEND=runpod` อยู่แล้ว — ไม่ต้องใช้ Ollama): หลัง deploy รัน
`python deploy/smoke.py --cases` (+ `--ocr` เมื่อแตะส่วน OCR; สร้าง PDF สแกนทดสอบเอง, รหัสอ่านจากโพยบน Desktop, ลบแชท/สำนวนที่สร้างทิ้งเอง)
ยิงผ่าน HTTPS ด้วยบัญชีสำรอง **user0009** (ไม่ได้แจกใคร): หน้าแรก/static, /docs = 404, login ผิด/ถูก, การ์ด 4 ใบพร้อมกัน, stream, แชท (เช็คว่าบันทึกลง
`chat_messages`), ดูคดี, logout + โหมดสำนวน (อัป TXT → ค้นในสำนวน → เทียบฎีกา, PDF สแกน → OCR) — ตอน worker เย็นการ์ดแรกรอ ~3.5 นาที
(2026-11-04 deploy v2.0.1 ด้วย deploy.sh 52 วิ: ผ่านทั้งหมด, การ์ด 4 ใบ ~30 วิ, stream token แรก 2.2 วิ, เทียบฎีกา 80 วิ, PDF สแกน 2 หน้า OCR ครบ
414 วิตอน OCR worker เย็น, rollback ไป-กลับรอบละ ~12 วิ, RAM anon 6.3GB)
deploy/ย้อนกลับ: `deploy/deploy.sh vX.Y.Z` / `deploy/deploy.sh rollback` (ดูหัวข้อ "Hetzner deploy")

## `.claude/` — โฟลเดอร์ config ของ Claude Code (โฟลเดอร์ระบบ)

ปัจจุบัน**ว่างเปล่า** (ลิงก์เก่าไปยัง `.claude/plans/rag-wondrous-coral.md` ถูกลบออกจากเอกสารแล้ว 2026-10-07)

---

## Git (เริ่ม 2026-10-13)

**การปล่อยเวอร์ชัน (ตกลง 2026-10-26)**: ทุกครั้งที่ถือว่าเวอร์ชันไหนปล่อยให้ใช้แล้ว → อัปเดต `CHANGELOG.md` แล้ว commit ชื่อ
`Release version X.Y.Z` + annotated tag `vX.Y.Z` ที่ commit นั้น (semver: แก้เล็ก = PATCH, ฟีเจอร์/โครงใหม่ที่ผู้ใช้เดิมใช้ได้เหมือนเดิม = MINOR,
เปลี่ยนใหญ่ = MAJOR) — งานใหม่ทำบน branch `feat/...` แล้ว merge กลับ `main` ตอนจะปล่อย; ไม่มี remote (ดูประวัติด้วย `git log --graph --all` หรือ `gitk --all`)
แผนอัปเกรด: 1.1.0 = backend FastAPI, 1.2.0 = แยก JS เป็นโมดูล + build Tailwind, 2.0.0 = อัปโหลดสำนวน + RAG เทียบฎีกา

repo เดียวที่โฟลเดอร์บนสุด (branch `main`) — first commit = สถานะ ณ 2026-10-13 ไม่เก็บประวัติก่อนหน้า
track แค่ `embedding_index/`, `rag_pipeline/`, `rag_webapp/` + `CLAUDE.md`, `CHANGELOG.md` (allowlist ใน `.gitignore`) — ไม่ track:
`judgments_json/`, ข้อมูลใหญ่ที่สร้างใหม่ได้ (`*/data/`, `rag_pipeline/embeddings/`),
`rag_webapp/data/app.db` (ข้อมูลผู้ใช้จริง — ห้าม commit เด็ดขาด)

## ข้อควรรู้ก่อนแก้ไข/รันโค้ดในโปรเจกต์นี้

- **Path เชื่อมกันแบบ relative เป็น sibling folder** (`../embedding_index`, `../judgments_json`
  ใน `rag_pipeline/config.py`) — **ห้ามย้าย/เปลี่ยนชื่อโฟลเดอร์ระดับบนสุด** เพราะจะพังทุกโปรเจกต์ที่อ้างถึง
- งานหนัก (build embeddings) ทุกตัวถูกออกแบบให้ **checkpoint/resumable**
  เจตนา — ถ้า process ถูก kill กลางทาง ให้รันคำสั่งเดิมซ้ำ มันจะข้ามงานที่เสร็จแล้วเอง
- เครื่อง local มี GPU 6GB (RTX 2060) — เวลารัน retrieval + Ollama generation พร้อมกัน
  ให้ย้าย retrieval ไปรันบน CPU (ดู `config.RETRIEVAL_DEVICE` ใน `rag_pipeline/`) ไม่งั้น VRAM ชนกัน
- Windows + locale ไทย (cp874): เขียนภาษาไทยลง stdout/ไฟล์ ต้อง
  `sys.stdout.reconfigure(encoding="utf-8")` ไม่งั้นได้ mojibake แบบไม่มี error เตือน
- โมเดลที่ใช้ทั้งหมดรันผ่าน **Ollama local** (`http://localhost:11434`) — เช็คก่อนว่า
  `ollama serve` รันอยู่ ก่อนจะรัน webapp หรือสคริปต์ generation ใด ๆ

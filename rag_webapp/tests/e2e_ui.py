"""
Browser walk-through of the whole page against the real FastAPI app, with
the LLM, retrieval and case store faked -- no GPU, Ollama, RunPod or index
files, and a throwaway database. Drives Chromium through login, chat (with
a source opened in the case viewer), the comparison dashboard (filters, four
streamed cards, export, history, STOP), dark theme, English and the phone
layout, and fails on any JavaScript error or console error.

Not part of `unittest discover` (needs Playwright + its Chromium):
    pip install playwright && python -m playwright install chromium
    python tests/e2e_ui.py                 # checks only
    python tests/e2e_ui.py --shots DIR     # also saves screenshots (compare before/after a UI change)
"""
import argparse
import io
import json
import os
import sys
import tempfile
import threading
import time
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
_tmp = tempfile.TemporaryDirectory()
os.environ["RAG_ENV_FILE"] = os.devnull
os.environ["RAG_DB_PATH"] = str(Path(_tmp.name) / "app.db")
os.environ["RAG_LLM_BACKEND"] = "ollama"
os.environ.pop("RAG_MODEL_ENDPOINT", None)

import uvicorn  # noqa: E402
from playwright.sync_api import expect, sync_playwright  # noqa: E402

import server  # noqa: E402

PORT = 8765
BASE = f"http://127.0.0.1:{PORT}"
MODEL = "typhoon-test:4b"
QUESTION = "ลูกจ้างถูกเลิกจ้างโดยไม่มีความผิด ทำงานมา 10 ปี ได้ค่าชดเชยเท่าไร"
CUT_QUESTION = "คำถามที่คำตอบยาวเกินเพดาน"
SLOW_QUESTION = "คำถามช้า สำหรับทดสอบปุ่มหยุด"


# ---------------------------------------------------------------- fake backend
def passages(n=3):
    return [{"docid": str(1001 + i), "case_number": f"คำพิพากษาศาลฎีกาที่ {100 + i}/2560", "year": 2560,
             "law": "พ.ร.บ.คุ้มครองแรงงาน มาตรา 118", "text": f"ข้อความที่ตรงกับคำถาม ชิ้นที่ {i + 1}",
             "score": 0.9 - i / 10} for i in range(n)]


class FakeStream:
    """Ollama-style NDJSON stream; `closed` tells whether the server hung up."""

    def __init__(self, prompt):
        slow = SLOW_QUESTION in prompt
        words = ["คำตอบ", "จำลอง", " ตาม", "คำพิพากษา", " [1]", " และ [2, 9]"] * (12 if slow else 1)
        self.lines = [json.dumps({"response": w}).encode() + b"\n" for w in words]
        self.lines.append(json.dumps({"done": True, "eval_count": server.GEN_OPTIONS["num_predict"] if CUT_QUESTION in prompt else len(words), "eval_duration": 10**9,
                                      "prompt_eval_count": 100}).encode() + b"\n")
        self.delay = 0.25 if slow else 0.02
        self.closed = False

    def __iter__(self):
        for line in self.lines:
            if self.closed:
                return
            time.sleep(self.delay)
            yield line

    def close(self):
        self.closed = True

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()


def fake_ollama_request(path, payload=None, timeout=120):
    if path == "/api/tags":
        return {"models": [{"name": MODEL, "size": 2_500_000_000}]}
    if path == "/api/ps":
        return {"models": []}
    raise AssertionError(f"unexpected Ollama call {path}")


CASE_SUMMARY = {"case_type": "แพ่ง - เช่าทรัพย์", "facts": "จำเลยเช่าที่ดินของโจทก์และค้างชำระค่าเช่า",
                "issues": ["ผู้เช่าค้างชำระค่าเช่า ผู้ให้เช่าบอกเลิกสัญญาเช่าได้หรือไม่"], "laws": ["ป.พ.พ. มาตรา 560"]}


def fake_generate_json(model, prompt, retries=2, timeout=120, usage=None, max_tokens=None):
    if '"case_type"' in prompt:  # the case summary
        return CASE_SUMMARY
    if '"claims"' in prompt:  # a map call over part of a case
        return {"facts": ["ค้างชำระค่าเช่า"], "claims": [], "issues": [], "laws": []}
    if "sub_queries" in prompt:
        return {"sub_queries": ["ค่าชดเชยตามอายุงาน", "การเลิกจ้างที่ไม่เป็นธรรม"]}
    return {"need_retrieval": True, "query": "ค่าชดเชยลูกจ้างทำงาน 10 ปี", "reason": "ถามข้อกฎหมาย"}


def fake_retrieve_and_build_prompt(question, gen_model, filters=server.NO_FILTERS):
    return f"prompt: {question}", passages(filters["top_k"] or 3), {}


def fake_case(docid):
    return {"docid": docid, "case_number": f"คำพิพากษาศาลฎีกาที่ {int(docid) - 901}/2560", "year": 2560,
            "title": "", "law": "พ.ร.บ.คุ้มครองแรงงาน มาตรา 118", "short_text": "ย่อสั้นของคดีจำลอง",
            "long_text": "เนื้อหาคำพิพากษาฉบับเต็มของคดีจำลอง " * 20, "judge": "", "source": ""}


def fake_encode(texts, on_done=None):
    """Bag-of-words stand-in for the encoder: dense = hashed word counts, sparse = {hash(word): 1}."""
    import hashlib
    import numpy as np
    out = []
    for i, text in enumerate(texts, 1):
        ids = [int(hashlib.md5(w.encode()).hexdigest(), 16) % 1000 for w in text.split()]
        dense = np.zeros(64, dtype=np.float32)
        for t in ids:
            dense[t % 64] += 1
        dense /= np.linalg.norm(dense) or 1
        out.append((dense, {t: 1.0 for t in ids}))
        if on_done:
            on_done(i)
    return out


class FakeReranker:
    def score(self, query, texts):
        import numpy as np
        q = set(query.split())
        return np.array([len(q & set(t.split())) for t in texts], dtype=np.float32)


class FakeOCR:
    def page_text(self, png_bytes, max_tokens=8000):
        time.sleep(0.3)
        return "สำเนา โฉนด ที่ดิน เลขที่ 1234 ผู้ถือ กรรมสิทธิ์ นาย ก"


def start_fake_backend():
    patches = [
        patch("server.encode_passages", fake_encode),
        patch("server.get_ocr", lambda: FakeOCR()),
        patch.object(server.retrieval_models, "reranker", FakeReranker()),
        patch("server.UPLOAD_DIR", Path(_tmp.name) / "uploads"),
        patch("server.ollama_request", fake_ollama_request),
        patch("server.ollama_generate_json", fake_generate_json),
        patch("server.ollama_open_stream", lambda model, prompt, timeout=300, max_tokens=None: (FakeStream(prompt), time.time())),
        patch("server.index_files", lambda: {k: True for k in ("chunks", "docid_index", "chunk_embeddings",
                                                               "doc_sparse", "judgments_index")}),
        patch("server.case_store.get", fake_case),
        patch("chat.retrieve", lambda queries, modules, top_k, year_range, models, citations=(): passages(top_k)),
        patch("server.print", lambda *a, **k: None, create=True),  # quiet the access log
        patch("server.REGISTRATION_CLOSED", True),  # as on the public server
    ]
    for rag in (server.naive_rag, server.advanced_rag, server.modular_rag):
        patches.append(patch.object(rag, "retrieve_and_build_prompt", fake_retrieve_and_build_prompt))
    for p in patches:
        p.start()
    server.get_store().create_user("e2e", "e2e-pass1")
    server.get_store().set_admin("e2e")  # for the research report at /admin
    srv = uvicorn.Server(uvicorn.Config(server.app, host="127.0.0.1", port=PORT, log_level="warning"))
    threading.Thread(target=srv.run, daemon=True).start()
    while not srv.started:
        time.sleep(0.05)
    return srv


# ---------------------------------------------------------------- walk-through
class Run:
    def __init__(self, page, shots):
        self.page, self.shots, self.step = page, shots, 0
        self.problems = []
        page.on("pageerror", lambda e: self.problems.append(f"page error: {e}"))
        page.on("console", self._console)

    def _console(self, msg):
        # 401s are expected: the page asks /api/auth/me before login, a wrong password, after logout
        if msg.type == "error" and "status of 401" not in msg.text:
            self.problems.append(f"console error: {msg.text}")

    def shot(self, name):
        self.step += 1
        if self.shots:
            self.page.screenshot(path=str(Path(self.shots) / f"{self.step:02d}-{name}.png"),
                                 animations="disabled", caret="hide")
        print(f"  ok  {name}")


def walk(page, shots):
    run = Run(page, shots)
    p = page

    p.goto(BASE + "/")
    expect(p.locator("#auth-screen")).to_be_visible()
    expect(p.locator("#auth-fields")).to_be_visible()
    run.shot("login")

    p.fill("#auth-username", "e2e")
    p.fill("#auth-password", "wrong-pass")
    p.click("#auth-submit")
    expect(p.locator("#auth-error")).to_be_visible()
    p.fill("#auth-password", "e2e-pass1")
    p.click("#auth-submit")
    expect(p.locator("#auth-screen")).to_be_hidden()
    expect(p.locator("#user-name")).to_have_text("e2e")
    expect(p.locator("body")).to_have_attribute("data-mode", "chat")
    expect(p.locator("#chat-model-select")).to_have_value(MODEL)
    run.shot("chat-empty")

    # ---- chat: one turn that searches, then a source in the case viewer
    p.fill("#chat-input", QUESTION)
    p.press("#chat-input", "Enter")
    expect(p.locator("#chat-messages")).to_contain_text("คำตอบจำลอง ตามคำพิพากษา [1]")
    expect(p.locator("#chat-messages [data-src-idx]").first).to_be_visible()
    expect(p.locator("#chat-list")).to_contain_text("ลูกจ้างถูกเลิกจ้าง")
    run.shot("chat-answer")
    p.locator("#chat-messages [data-src-idx]").first.click()
    expect(p.locator("#case-overlay")).to_be_visible()
    expect(p.locator("#case-body")).to_contain_text("เนื้อหาคำพิพากษาฉบับเต็ม")
    run.shot("case-viewer")
    p.click("#case-close")
    expect(p.locator("#case-overlay")).to_be_hidden()
    # the answer's [n] opens source n; a number no source has stays text
    expect(p.locator("#chat-messages [data-src-idx]").nth(1)).to_contain_text("[2] ")
    expect(p.locator("#chat-messages [data-cite]")).to_have_count(2)
    expect(p.locator("#chat-messages")).to_contain_text("[2, 9]")
    p.locator('#chat-messages [data-cite="2"]').click()
    expect(p.locator("#case-title")).to_have_text("คำพิพากษาศาลฎีกาที่ 101/2560")
    p.click("#case-close")
    print("  ok  citations open their source (chat)")
    expect(p.locator("#chat-messages")).not_to_contain_text("ส่วนท้ายจึงถูกตัด")
    p.fill("#chat-input", CUT_QUESTION)
    p.press("#chat-input", "Enter")
    expect(p.locator("#chat-messages")).to_contain_text("ส่วนท้ายจึงถูกตัด")
    print("  ok  an answer at the length limit says so (chat)")

    # ---- comparison dashboard
    p.locator('#sidenav [data-mode-tab="compare"]').click()
    expect(p.locator("body")).to_have_attribute("data-mode", "compare")
    expect(p.locator("#examples")).to_be_visible()
    expect(p.locator("#model-select")).to_have_value(MODEL)
    run.shot("compare-empty")

    p.click('[data-filters-toggle="compare"]')
    expect(p.locator("#filters-panel")).to_be_visible()
    p.select_option("#filter-top-k", "2")
    p.fill("#filter-year-from", "2550")
    run.shot("filters")
    p.click("#filters-done")
    expect(p.locator("#filters-panel")).to_be_hidden()

    p.fill("#global-prompt", QUESTION)
    p.click("#submit-btn")
    expect(p.locator("#export-bar")).to_be_visible(timeout=15000)
    for key in ("nonrag", "naiverag", "advrag", "modrag"):
        expect(p.locator(f"#card-{key}-body")).to_contain_text("คำตอบจำลอง")
    expect(p.locator("#card-naiverag-body")).to_contain_text("[1] คำพิพากษาศาลฎีกาที่ 100/2560")
    expect(p.locator("#card-nonrag-body [data-cite]")).to_have_count(0)  # no sources to open
    expect(p.locator("#card-advrag-body [data-cite]")).to_have_count(2)
    p.locator('#card-advrag-body [data-cite="2"]').click()
    expect(p.locator("#case-title")).to_have_text("คำพิพากษาศาลฎีกาที่ 101/2560")
    p.click("#case-close")
    expect(p.locator("#history-list [data-history-id]")).to_have_count(1)
    run.shot("compare-results")

    with p.expect_download() as dl:
        p.click("#export-md")
    md = Path(dl.value.path()).read_text(encoding="utf-8")
    assert QUESTION in md and "คำตอบจำลอง" in md, "Markdown export misses the run"
    with p.expect_download() as dl:
        p.click("#export-json")
    exported = json.loads(Path(dl.value.path()).read_text(encoding="utf-8"))
    assert exported["prompt"] == QUESTION, "JSON export misses the run"
    print("  ok  export markdown + json")

    p.click("#new-compare-btn")
    expect(p.locator("#global-prompt")).to_have_value("")
    expect(p.locator("#export-bar")).to_be_hidden()
    p.locator("#history-list [data-history-open]").first.click()
    expect(p.locator("#global-prompt")).to_have_value(QUESTION)
    expect(p.locator("#card-advrag-body")).to_contain_text("คำตอบจำลอง")
    print("  ok  new comparison + restore from history")

    # ---- research scoring of the run on screen: guide, consent, four scores -> saved and locked
    expect(p.locator("#rating-bar")).to_be_visible()
    expect(p.locator('[data-score-card="adv"] [data-score]')).to_have_count(6)
    run.shot("rating-open")
    p.click("#rating-rubric-btn")
    expect(p.locator("#rubric-overlay")).to_be_visible()
    expect(p.locator("#rubric-list li")).to_have_count(6)
    run.shot("rating-rubric")
    p.keyboard.press("Escape")
    expect(p.locator("#rubric-overlay")).to_be_hidden()
    p.locator('[data-score-card="nonrag"] [data-score="2"]').click()
    expect(p.locator("#consent-overlay")).to_be_visible()
    run.shot("rating-consent")
    p.click("#consent-decline")
    expect(p.locator("#consent-overlay")).to_be_hidden()
    expect(p.locator('[data-score-card="nonrag"] [data-score="2"]')).to_have_attribute("aria-pressed", "false")
    p.locator('[data-score-card="nonrag"] [data-score="2"]').click()
    p.click("#consent-accept")
    expect(p.locator("#consent-overlay")).to_be_hidden()
    expect(p.locator('[data-score-card="nonrag"] [data-score="2"]')).to_have_attribute("aria-pressed", "true")
    p.locator('[data-score-card="nonrag"] [data-score="1"]').click()  # still changeable before the fourth
    expect(p.locator('[data-score-card="nonrag"] [data-score="1"]')).to_have_attribute("aria-pressed", "true")
    p.locator('[data-score-card="naive"] [data-score="3"]').click()
    p.locator('[data-score-card="adv"] [data-score="5"]').click()
    expect(p.locator("#rating-status")).to_contain_text("3/4")
    p.locator('[data-score-card="mod"] [data-score="4"]').click()
    expect(p.locator('[data-score-card="adv"]')).to_contain_text("5/5")
    expect(p.locator('[data-score-card="adv"] [data-score]')).to_have_count(0)
    expect(p.locator("#rating-status")).to_contain_text("บันทึกคะแนนแล้ว")
    expect(p.locator('#history-list [aria-label="ให้คะแนนแล้ว"]')).to_have_count(1)
    run.shot("rating-locked")
    p.reload()
    p.locator("#history-list [data-history-open]").first.click()
    expect(p.locator('[data-score-card="nonrag"]')).to_contain_text("1/5")  # stored, still locked
    print("  ok  scoring: guide, consent, 4 scores saved + locked")

    # STOP while the cards stream
    p.fill("#global-prompt", SLOW_QUESTION)
    p.click("#submit-btn")
    expect(p.locator("#card-nonrag-body")).to_contain_text("คำตอบ", timeout=10000)
    p.click("#submit-btn")  # now the STOP button
    expect(p.locator("#history-list [data-history-id]")).to_have_count(2, timeout=10000)
    expect(p.locator("#submit-btn")).to_be_enabled()
    expect(p.locator("#rating-status")).to_contain_text("ให้คะแนนไม่ได้")  # a stopped card has no full answer
    run.shot("compare-stopped")

    # ---- the research report (admins only)
    p.click("#settings-btn")
    expect(p.locator("#admin-link")).to_be_visible()
    p.mouse.click(5, 5)
    p.goto(BASE + "/admin")
    expect(p.locator("#admin-content")).to_be_visible()
    expect(p.locator("#tiles")).to_contain_text("ผลเทียบที่ให้คะแนน")
    expect(p.locator("#stats-table")).to_contain_text("Advanced RAG")
    expect(p.locator("#mean-chart svg")).to_be_visible()
    expect(p.locator("#ratings-table [data-rating-id]")).to_have_count(1)
    run.shot("admin-report")
    p.locator("#ratings-table [data-rating-id]").first.click()
    expect(p.locator("#detail-overlay")).to_be_visible()
    expect(p.locator("#detail-body")).to_contain_text("คำตอบจำลอง")
    run.shot("admin-detail")
    p.keyboard.press("Escape")
    expect(p.locator("#detail-overlay")).to_be_hidden()
    with p.expect_download() as dl:
        p.click("#export-csv")
    csv_text = Path(dl.value.path()).read_text(encoding="utf-8-sig")
    assert QUESTION in csv_text and csv_text.strip().endswith("1,3,5,4"), "CSV export misses the rating"
    p.evaluate("localStorage.setItem('rag_webapp.theme', 'dark')")
    p.reload()
    expect(p.locator("#mean-chart svg")).to_be_visible()
    run.shot("admin-dark")
    p.evaluate("localStorage.setItem('rag_webapp.theme', 'light')")
    p.goto(BASE + "/#compare")
    expect(p.locator("body")).to_have_attribute("data-mode", "compare")
    print("  ok  research report: stats, detail, CSV, dark")

    # ---- settings: dark theme, English
    p.click("#settings-btn")
    expect(p.locator("#settings-menu")).to_be_visible()
    p.click('[data-theme-choice="dark"]')
    expect(p.locator("html")).to_have_class("dark")
    p.click('[data-lang-choice="en"]')
    expect(p.locator("html")).to_have_attribute("lang", "en")
    p.keyboard.press("Escape")
    p.mouse.click(5, 5)
    run.shot("compare-dark-en")
    p.locator('#sidenav [data-mode-tab="chat"]').click()
    run.shot("chat-dark-en")
    p.click("#settings-btn")
    p.click('[data-theme-choice="light"]')
    p.click('[data-lang-choice="th"]')
    p.mouse.click(5, 5)

    # ---- phone layout
    p.set_viewport_size({"width": 390, "height": 844})
    p.reload()
    expect(p.locator("#nav-open")).to_be_visible()
    run.shot("phone-chat")
    p.click("#nav-open")
    expect(p.locator("#sidenav")).to_be_in_viewport()
    run.shot("phone-nav")
    p.click("#nav-close")

    # ---- smaller controls (no screenshots, so the set above stays comparable)
    p.set_viewport_size({"width": 1366, "height": 900})
    p.locator("#chat-list [data-chat-open]").first.click()  # a reload lands on a new, empty chat
    p.locator("#chat-messages [data-src-idx]").first.click()
    expect(p.locator("#case-overlay")).to_be_visible()
    p.keyboard.press("Escape")
    expect(p.locator("#case-overlay")).to_be_hidden()
    p.click('[data-filters-toggle="chat"]')
    expect(p.locator("#filters-panel")).to_be_visible()
    p.keyboard.press("Escape")
    expect(p.locator("#filters-panel")).to_be_hidden()
    print("  ok  Escape closes the case viewer and the filters")

    p.locator('#sidenav [data-mode-tab="compare"]').click()
    expect(p.locator('[data-filters-toggle="compare"]')).to_contain_text("2550")  # kept across the reload
    p.click("#new-compare-btn")
    p.locator("#examples [data-example]").first.click()
    expect(p.locator("#global-prompt")).not_to_have_value("")
    expect(p.locator("#examples")).to_be_hidden()
    p.locator("#history-list [data-history-delete]").first.click()
    expect(p.locator("#history-list [data-history-id]")).to_have_count(1)
    p.reload()
    expect(p.locator("#history-list [data-history-id]")).to_have_count(1)  # the delete reached the server
    print("  ok  example question, delete one comparison")

    p.locator('#sidenav [data-mode-tab="chat"]').click()
    p.locator("#chat-list [data-chat-delete]").first.click()
    expect(p.locator("#chat-list [data-chat-id]")).to_have_count(0)
    print("  ok  delete a chat")

    p.context.clear_cookies()  # the session ends while the page is open
    p.fill("#chat-input", QUESTION)
    p.press("#chat-input", "Enter")
    expect(p.locator("#auth-screen")).to_be_visible()
    expect(p.locator("#auth-error")).to_contain_text("หมดอายุ")
    expect(p.locator("#auth-register-tab")).to_be_disabled()  # sign-up closed on the server
    p.fill("#auth-username", "e2e")
    p.fill("#auth-password", "e2e-pass1")
    p.click("#auth-submit")
    expect(p.locator("#auth-screen")).to_be_hidden()
    print("  ok  expired session -> login screen -> back in")

    # ---- case files: create, rename, upload (text + a scan through OCR), search, delete
    p.locator('#sidenav [data-mode-tab="cases"]').click()
    expect(p.locator("body")).to_have_attribute("data-mode", "cases")
    expect(p.locator("#case-empty")).to_be_visible()
    run.shot("cases-empty")
    p.click("#case-empty-new")
    expect(p.locator("#case-detail")).to_be_visible()
    expect(p.locator("#case-title-input")).to_have_value("สำนวนใหม่")
    p.fill("#case-title-input", "คดีเช่าที่ดิน")
    p.press("#case-title-input", "Enter")
    expect(p.locator("#case-list")).to_contain_text("คดีเช่าที่ดิน")
    expect(p.locator("#case-ocr-off")).to_be_hidden()  # OCR is on (faked)

    files = Path(_tmp.name) / "e2e-files"
    files.mkdir(exist_ok=True)
    (files / "คำฟ้อง.txt").write_text("\n\n".join(["โจทก์ ให้ จำเลย เช่า ที่ดิน ค่าเช่า เดือน ละ 5,000 บาท จำเลย ค้างชำระ ค่าเช่า"] * 20),
                                      encoding="utf-8")
    from PIL import Image
    Image.new("RGB", (600, 800), "white").save(files / "โฉนด.png")
    (files / "virus.exe").write_bytes(b"MZ")
    p.set_input_files("#case-file", [str(files / "คำฟ้อง.txt"), str(files / "โฉนด.png"), str(files / "virus.exe")])
    expect(p.locator("#case-error")).to_contain_text("virus.exe")
    expect(p.locator("#case-docs [data-doc-id]")).to_have_count(2, timeout=15000)
    expect(p.locator("#case-docs [data-doc-status]").nth(0)).to_have_text("พร้อมใช้", timeout=15000)
    expect(p.locator("#case-docs [data-doc-status]").nth(1)).to_have_text("พร้อมใช้", timeout=15000)
    expect(p.locator("#case-docs")).to_contain_text("OCR 1 หน้า")
    expect(p.locator("#case-list")).to_contain_text("(2)")
    run.shot("cases-docs")

    p.fill("#case-search-input", "จำเลย ค้างชำระ ค่าเช่า")
    p.click("#case-search-btn")
    expect(p.locator("#case-search-results")).to_contain_text("คำฟ้อง.txt")
    p.fill("#case-search-input", "โฉนด ที่ดิน กรรมสิทธิ์")
    p.click("#case-search-btn")
    expect(p.locator("#case-search-results > div").first).to_contain_text("โฉนด.png")
    run.shot("cases-search")

    # compare the case with precedents: summary, the judgments found, the streamed comparison; kept per case
    expect(p.locator("#case-analyze-btn")).to_be_enabled()
    expect(p.locator("#case-analyze-btn")).to_have_text("balanceวิเคราะห์สำนวน")
    p.click("#case-analyze-btn")
    expect(p.locator("#case-analysis")).to_contain_text("สรุปสำนวน")
    expect(p.locator("#case-analysis")).to_contain_text(CASE_SUMMARY["issues"][0])
    expect(p.locator("#case-analysis [data-precedent]")).to_have_count(server.CASE_ANALYSIS_TOP_K)
    expect(p.locator("#case-analysis [data-analysis-answer]")).to_contain_text("คำตอบจำลอง")
    expect(p.locator("#case-analysis [data-analysis-answer] [data-cite]").first).to_be_visible()
    expect(p.locator("#case-analysis")).to_contain_text("ไม่ใช่ความเห็นทางกฎหมาย")
    expect(p.locator("#case-analyze-btn")).to_contain_text("วิเคราะห์ใหม่")
    expect(p.locator("#case-analysis-stale")).to_be_hidden()
    run.shot("cases-analysis")
    p.locator("#case-analysis [data-precedent]").first.click()
    expect(p.locator("#case-overlay")).to_be_visible()
    expect(p.locator("#case-title")).to_have_text("คำพิพากษาศาลฎีกาที่ 100/2560")
    p.click("#case-close")
    p.reload()
    p.locator('#sidenav [data-mode-tab="cases"]').click()
    p.locator("#case-list [data-case-open]").first.click()
    expect(p.locator("#case-analysis [data-analysis-answer]")).to_contain_text("คำตอบจำลอง")
    print("  ok  case vs precedents: summary, judgments, comparison, kept after reload")

    p.locator("#case-docs [data-doc-delete]").first.click()
    expect(p.locator("#case-docs [data-doc-id]")).to_have_count(1)
    expect(p.locator("#case-analysis-stale")).to_be_visible()  # the analysis read a document that's gone
    p.click("#case-delete")
    expect(p.locator("#case-empty")).to_be_visible()
    expect(p.locator("#case-list [data-case-id]")).to_have_count(0)
    p.reload()
    p.locator('#sidenav [data-mode-tab="cases"]').click()
    expect(p.locator("#case-count")).to_have_text("0")  # the deletes reached the server
    assert not any((Path(_tmp.name) / "uploads").glob("*")), "an upload was left on disk"
    print("  ok  case files: upload, OCR, search, delete")

    # ---- log out
    p.click("#settings-btn")
    p.click("#logout-btn")
    expect(p.locator("#auth-screen")).to_be_visible()
    print("  ok  logout")
    return run.problems


def main():
    parser = argparse.ArgumentParser(description=__doc__.strip().splitlines()[0])
    parser.add_argument("--shots", help="directory for screenshots")
    parser.add_argument("--headed", action="store_true", help="show the browser")
    args = parser.parse_args()
    if args.shots:
        Path(args.shots).mkdir(parents=True, exist_ok=True)
    sys.stdout.reconfigure(encoding="utf-8")
    srv = start_fake_backend()
    try:
        with sync_playwright() as pw:
            browser = pw.chromium.launch(headless=not args.headed)
            page = browser.new_page(viewport={"width": 1366, "height": 900}, accept_downloads=True,
                                    locale="th-TH", color_scheme="light")
            problems = walk(page, args.shots)
            browser.close()
    finally:
        srv.should_exit = True
    if problems:
        print("FAILED:\n  " + "\n  ".join(problems))
        return 1
    print("all UI checks passed")
    return 0


if __name__ == "__main__":
    sys.exit(main())

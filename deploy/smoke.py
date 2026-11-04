"""Smoke test of the live site after a deploy: walks what a user does, over
HTTPS, as the spare account user0009, and prints PASS/FAIL per step.

    python deploy/smoke.py              site, login, 4 cards at once, stream, chat, case viewer, logout
    python deploy/smoke.py --cases      + case files: upload a TXT, search in it, compare with precedents
    python deploy/smoke.py --ocr [PDF]  + upload a scanned PDF and check OCR read it (no PDF = make a
                                          2-page image-only Thai one; needs Pillow + Tahoma)
    python deploy/smoke.py --quick      skip the cards/stream/chat part (e.g. only --ocr)

It costs a little RunPod time (LLM, and the OCR endpoint with --ocr); with cold
workers the first card waits ~3.5 min and the first OCR page ~7 min. Everything
it creates (chat, case) is deleted again. Exit code 1 if any step failed.

Settings (environment): RAG_SMOKE_URL (default the production site),
RAG_SMOKE_USER (user0009), RAG_SMOKE_PASSWORD, or else the password is read
from RAG_SMOKE_ACCOUNTS (default ~/Desktop/RAG webapp accounts.txt, lines of
"<user> <password>"; it lives outside the repo).
"""
import concurrent.futures as cf
import json
import os
import random
import re
import sys
import tempfile
import time
from pathlib import Path

import requests

sys.stdout.reconfigure(encoding="utf-8")
BASE = os.environ.get("RAG_SMOKE_URL", "https://<server-ip-dashed>.sslip.io").rstrip("/")
USER = os.environ.get("RAG_SMOKE_USER", "user0009")
ACCOUNTS = Path(os.environ.get("RAG_SMOKE_ACCOUNTS", Path.home() / "Desktop" / "RAG webapp accounts.txt"))
QUESTION = "ผู้เช่าซื้อผิดนัดชำระค่าเช่าซื้อ ผู้ให้เช่าซื้อบอกเลิกสัญญาและเรียกค่าขาดประโยชน์ได้หรือไม่"
CASE_TEXT = ("คำฟ้อง โจทก์เป็นผู้ให้เช่าซื้อรถยนต์ จำเลยที่ 1 เป็นผู้เช่าซื้อ จำเลยที่ 2 เป็นผู้ค้ำประกัน "
             "จำเลยที่ 1 ผิดนัดชำระค่าเช่าซื้อ 3 งวดติดต่อกัน โจทก์บอกเลิกสัญญาและยึดรถคืน "
             "นำรถออกขายทอดตลาดได้ราคาต่ำกว่าราคาเช่าซื้อที่ค้างชำระ โจทก์จึงขอให้จำเลยทั้งสองร่วมกันชำระ "
             "ค่าขาดราคา ค่าขาดประโยชน์ พร้อมดอกเบี้ย จำเลยให้การว่าค่าเสียหายสูงเกินส่วนและผู้ค้ำประกันหลุดพ้น\n") * 3
SCAN_PAGES = [
    ["คำให้การจำเลยที่ 2", "ข้าพเจ้าเป็นผู้ค้ำประกันสัญญาเช่าซื้อรถยนต์คันพิพาท",
     "โจทก์ไม่ได้มีหนังสือบอกกล่าวไปยังผู้ค้ำประกันภายใน 60 วัน",
     "นับแต่วันที่ลูกหนี้ผิดนัด ผู้ค้ำประกันจึงหลุดพ้นจากความรับผิด",
     "ในดอกเบี้ยและค่าสินไหมทดแทนที่เกิดขึ้นภายหลังพ้นกำหนดดังกล่าว"],
    ["บันทึกถ้อยคำพยาน", "นายสมชาย ใจดี พนักงานติดตามทวงถามของโจทก์ เบิกความว่า",
     "รถยนต์ถูกยึดคืนเมื่อวันที่ 5 มีนาคม 2567 และขายทอดตลาด",
     "ได้เงิน 210,000 บาท ต่ำกว่ายอดค้างชำระ 145,000 บาท",
     "จำเลยที่ 1 ค้างชำระค่าเช่าซื้อตั้งแต่งวดที่ 14 ถึงงวดที่ 16"],
]

fails = []
s = requests.Session()


def check(name, ok, info=""):
    print(("PASS " if ok else "FAIL ") + name + (f"  ({info})" if info != "" else ""), flush=True)
    if not ok:
        fails.append(name)
    return ok


def ndjson(resp):
    for line in resp.iter_lines(decode_unicode=True):
        if line.strip():
            yield json.loads(line)


def password():
    if os.environ.get("RAG_SMOKE_PASSWORD"):
        return os.environ["RAG_SMOKE_PASSWORD"]
    found = re.search(rf"^{re.escape(USER)}\s+(\S+)", ACCOUNTS.read_text(encoding="utf-8"), re.M)
    if not found:
        sys.exit(f"no password for {USER} in {ACCOUNTS} (or set RAG_SMOKE_PASSWORD)")
    return found.group(1)


def make_scan_pdf(path):
    """A 2-page PDF that is only images (no text layer), slightly blurred,
    rotated and speckled like a scan, so the server has to OCR it."""
    from PIL import Image, ImageDraw, ImageFilter, ImageFont
    font = ImageFont.truetype(os.environ.get("RAG_SMOKE_FONT", "C:/Windows/Fonts/tahoma.ttf"), 34)
    pages = []
    for lines in SCAN_PAGES:
        im = Image.new("L", (1240, 1754), 250)  # A4 at 150 dpi
        draw = ImageDraw.Draw(im)
        for i, line in enumerate(lines):
            draw.text((120, 160 + 70 * i), line, font=font, fill=20)
        im = im.rotate(0.6, fillcolor=250).filter(ImageFilter.GaussianBlur(0.6))
        px = im.load()
        for _ in range(20000):
            px[random.randrange(1240), random.randrange(1754)] = random.randrange(180, 250)
        pages.append(im.convert("RGB"))
    pages[0].save(path, save_all=True, append_images=pages[1:], resolution=150)
    return path


def site_and_login():
    r = s.get(BASE + "/")
    check("home page", r.status_code == 200 and "<html" in r.text.lower(), r.status_code)
    check("static css", s.get(BASE + "/static/app.css").status_code == 200)
    check("/docs is 404", s.get(BASE + "/docs").status_code == 404)
    h = s.get(BASE + "/api/health").json()
    check("health", h.get("ok") is True,
          {k: (v.get("ok") if isinstance(v, dict) else v) for k, v in h.items() if k != "ok"})
    r = s.post(BASE + "/api/auth/login", json={"username": USER, "password": "wrong-password"})
    check("wrong password rejected", r.status_code in (401, 403), r.status_code)
    r = s.post(BASE + "/api/auth/login", json={"username": USER, "password": password()})
    if not check("login", r.status_code == 200, r.status_code):
        sys.exit("\nRESULT: cannot log in, stopping")
    s.post(BASE + "/api/warmup")
    model = s.get(BASE + "/api/models").json()["models"][0]
    return model["name"] if isinstance(model, dict) else model


def card(model, path):
    t = time.time()
    r = s.post(BASE + path, json={"model": model, "prompt": QUESTION, "filters": {"top_k": 5}}, timeout=900)
    body = r.json() if r.headers.get("content-type", "").startswith("application/json") else {}
    return path, r.status_code, time.time() - t, body


def compare_and_chat(model):
    docid = None
    paths = ["/api/generate", "/api/generate_naive", "/api/generate_advanced", "/api/generate_modular"]
    with cf.ThreadPoolExecutor(len(paths)) as ex:  # all 4 at once, like the compare page
        for path, code, sec, body in ex.map(lambda p: card(model, p), paths):
            found = body.get("retrieved") or []
            check(f"card {path}", code == 200 and bool(body.get("response")), f"{code}, {sec:.0f}s, {len(found)} cases")
            docid = docid or next((c.get("docid") for c in found if c.get("docid")), None)

    t, first, tokens, done = time.time(), None, 0, False
    with s.post(BASE + "/api/generate_advanced", json={"model": model, "prompt": QUESTION, "stream": True},
                stream=True, timeout=900) as r:
        for ev in ndjson(r):
            if ev["type"] == "token":
                tokens += 1
                first = first or time.time() - t
            done = done or ev["type"] == "done"
    check("stream", done and tokens > 0, f"first token {first and round(first, 1)}s, {tokens} tokens")

    chat_id = s.post(BASE + "/api/chats", json={}).json()["chat"]["id"]
    try:
        events = []
        with s.post(BASE + f"/api/chats/{chat_id}/messages", json={"model": model, "content": QUESTION},
                    stream=True, timeout=900) as r:
            for ev in ndjson(r):
                if not events or events[-1] != ev["type"]:
                    events.append(ev["type"])
        saved = s.get(BASE + f"/api/chats/{chat_id}").json()["chat"].get("messages", [])
        check("chat", "done" in events and len(saved) >= 2, f"events {events}, saved {len(saved)} messages")
    finally:
        s.delete(BASE + f"/api/chats/{chat_id}")

    if check("a card found a case to open", docid is not None):
        r = s.get(BASE + f"/api/case/{docid}")
        check("case viewer", r.status_code == 200, f"{docid} -> {r.status_code}")


def wait_documents(case_id, minutes):
    end = time.time() + minutes * 60
    while True:
        docs = s.get(BASE + f"/api/cases/{case_id}").json()["case"]["documents"]
        if all(d["status"] in ("ready", "error") for d in docs) or time.time() > end:
            return docs
        time.sleep(5)


def case_text(case_id, model):
    t = time.time()
    r = s.post(BASE + f"/api/cases/{case_id}/documents",
               files={"file": ("คำฟ้อง.txt", CASE_TEXT.encode("utf-8"), "text/plain")})
    check("upload txt", r.status_code == 200, r.status_code)
    docs = wait_documents(case_id, 10)
    check("txt read + indexed", all(d["status"] == "ready" for d in docs),
          f"{[(d['status'], d.get('error')) for d in docs]}, {time.time() - t:.0f}s")
    r = s.post(BASE + f"/api/cases/{case_id}/search", json={"query": "ผู้ค้ำประกันหลุดพ้น"})
    check("search in case", r.status_code == 200 and bool(r.json().get("results")), r.status_code)
    t, stages, tokens, last = time.time(), [], 0, None
    with s.post(BASE + f"/api/cases/{case_id}/analyze", json={"model": model}, stream=True, timeout=1800) as r:
        for ev in ndjson(r):
            if ev["type"] == "token":
                tokens += 1
            elif not stages or stages[-1] != ev["type"]:
                stages.append(ev["type"])
            last = ev
    check("compare with precedents", bool(last) and last["type"] == "done",
          f"{stages}, {tokens} tokens, {time.time() - t:.0f}s" + (f", error {last.get('error')}" if last and last["type"] == "error" else ""))


def case_ocr(case_id, pdf):
    t = time.time()
    r = s.post(BASE + f"/api/cases/{case_id}/documents", files={"file": (pdf.name, pdf.read_bytes(), "application/pdf")})
    check("upload scanned pdf", r.status_code == 200, r.status_code)
    d = wait_documents(case_id, 20)[-1]
    check("ocr read it", d["status"] == "ready" and (d.get("ocr_pages") or 0) > 0,
          f"{d['status']}, pages {d.get('pages')}, ocr_pages {d.get('ocr_pages')}, chars {d.get('chars')}, "
          f"error {d.get('error')}, {time.time() - t:.0f}s")
    res = s.post(BASE + f"/api/cases/{case_id}/search", json={"query": "ผู้ค้ำประกัน"}).json().get("results") or []
    if check("search ocr text", bool(res)):
        print("     first hit:", " / ".join(res[0].get("text", "").splitlines()[:3]))


def main(args):
    unknown = [a for a in args if a.startswith("-") and a not in ("--cases", "--ocr", "--quick")]
    if unknown:
        sys.exit(__doc__)
    print(f"smoke test {BASE} as {USER}")
    model = site_and_login()
    if "--quick" not in args:
        compare_and_chat(model)
    if "--cases" in args or "--ocr" in args:
        case_id = s.post(BASE + "/api/cases", json={"title": "smoke test (ลบได้)"}).json()["case"]["id"]
        try:
            if "--cases" in args:
                case_text(case_id, model)
            if "--ocr" in args:
                i = args.index("--ocr")
                given = args[i + 1] if i + 1 < len(args) and not args[i + 1].startswith("-") else None
                with tempfile.TemporaryDirectory() as tmp:
                    case_ocr(case_id, Path(given) if given else make_scan_pdf(Path(tmp) / "scan_test.pdf"))
        finally:
            check("delete smoke case", s.delete(BASE + f"/api/cases/{case_id}").status_code == 200)
    check("logout", s.post(BASE + "/api/auth/logout").status_code == 200)
    check("logged out", s.get(BASE + "/api/auth/me").status_code == 401)
    print("\nRESULT:", "ALL PASS" if not fails else f"FAILED: {fails}")
    return 1 if fails else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))

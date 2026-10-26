"""
Unit tests for case files: rag_pipeline's chunking + hybrid search of a
case (retrieval/case_files.py), reading uploads (cases.py: TXT, DOCX, PDF
text layer, scans through OCR), the background job (progress, the upload
always deleted, deletion mid-way), and the /api/cases routes.

The encoder, reranker and OCR are faked; uses throwaway databases and files.

Run from rag_webapp/:
    python -m unittest discover -s tests -v
"""
import hashlib
import io
import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))
os.environ["RAG_ENV_FILE"] = os.devnull
import server  # noqa: E402  (puts rag_pipeline/src on sys.path)
import cases  # noqa: E402
import db  # noqa: E402
from retrieval.case_files import chunk_pages, search_chunks  # noqa: E402
from generation.case_analysis import COMPARE_MAX_TOKENS  # noqa: E402
from test_server import api  # noqa: E402


def fake_encode(texts, on_done=None):
    """Bag-of-words stand-in for bge-m3: dense = hashed word counts
    (normalized), sparse = {hash(word): 1}."""
    out = []
    for i, text in enumerate(texts, 1):
        words = text.split()
        ids = [int(hashlib.md5(w.encode()).hexdigest(), 16) % 1000 for w in words]
        dense = np.zeros(64, dtype=np.float32)
        for t in ids:
            dense[t % 64] += 1
        dense /= np.linalg.norm(dense) or 1
        out.append((dense, {t: 1.0 for t in ids}))
        if on_done:
            on_done(i)
    return out


def minimal_pdf(pages):
    """A tiny valid PDF; each page shows its ASCII text in Helvetica (None = a blank page, like a scan)."""
    objs = ["<< /Type /Catalog /Pages 2 0 R >>", None, "<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>"]
    kids = []
    for text in pages:
        stream = f"BT /F1 12 Tf 72 720 Td ({text}) Tj ET" if text else ""
        objs.append(f"<< /Length {len(stream)} >>\nstream\n{stream}\nendstream")
        objs.append(f"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Contents {len(objs)} 0 R "
                    f"/Resources << /Font << /F1 3 0 R >> >> >>")
        kids.append(f"{len(objs)} 0 R")
    objs[1] = f"<< /Type /Pages /Kids [{' '.join(kids)}] /Count {len(kids)} >>"
    out, offsets = io.BytesIO(), []
    out.write(b"%PDF-1.4\n")
    for i, body in enumerate(objs, 1):
        offsets.append(out.tell())
        out.write(f"{i} 0 obj\n{body}\nendobj\n".encode("latin-1"))
    xref = out.tell()
    out.write(f"xref\n0 {len(objs) + 1}\n0000000000 65535 f \n".encode())
    for off in offsets:
        out.write(f"{off:010d} 00000 n \n".encode())
    out.write(f"trailer\n<< /Size {len(objs) + 1} /Root 1 0 R >>\nstartxref\n{xref}\n%%EOF\n".encode())
    return out.getvalue()


class TempDirTestCase(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.tmp = Path(self._tmp.name)

    def file(self, name, data):
        path = self.tmp / name
        path.write_bytes(data)
        return path


# ---------------------------------------------------------------- chunking + search

class ChunkPagesTests(unittest.TestCase):
    def test_packs_paragraphs_with_overlap_and_pages(self):
        para = "ข้อความ " * 40  # ~320 chars
        chunks = chunk_pages([(1, f"{para}\n\n{para}"), (2, f"{para}\n\n{para}")], char_target=700, char_overlap=100)
        self.assertGreater(len(chunks), 1)
        self.assertTrue(all(len(c["text"]) <= 700 + 100 for c in chunks))
        self.assertEqual([c["seq"] for c in chunks], list(range(len(chunks))))
        self.assertEqual(chunks[0]["page"], 1)
        self.assertEqual(chunks[-1]["page"], 2)
        self.assertTrue(chunks[1]["text"].startswith(chunks[0]["text"][-90:].split(" ", 1)[-1][:20]))  # overlap

    def test_long_paragraph_is_split_at_spaces(self):
        chunks = chunk_pages([(None, " ".join(f"คำที่{i}" for i in range(400)))], char_target=500, char_overlap=50)
        self.assertTrue(all(len(c["text"]) <= 560 for c in chunks))
        self.assertIn("คำที่399", chunks[-1]["text"])

    def test_empty(self):
        self.assertEqual(chunk_pages([(1, ""), (2, "  \n ")]), [])


class SearchChunksTests(unittest.TestCase):
    def test_hybrid_ranks_the_matching_chunk_first(self):
        texts = ["สัญญาเช่า ที่ดิน ค่าเช่า", "ค่าชดเชย เลิกจ้าง ลูกจ้าง", "มรดก พินัยกรรม ทายาท"]
        chunks = [{"dense": d.tobytes(), "sparse": s, "text": t} for t, (d, s) in zip(texts, fake_encode(texts))]
        (qd, qs), = fake_encode(["ลูกจ้าง ถูก เลิกจ้าง ค่าชดเชย"])
        ranked = search_chunks(chunks, qd, qs, k=2)
        self.assertEqual(ranked[0][0]["text"], texts[1])
        self.assertEqual(len(ranked), 2)
        self.assertEqual(search_chunks([], qd, qs), [])


# ---------------------------------------------------------------- reading uploads

class DetectKindTests(unittest.TestCase):
    def test_extension_must_match_content(self):
        self.assertEqual(cases.detect_kind("คำฟ้อง.PDF", b"%PDF-1.7"), "pdf")
        self.assertEqual(cases.detect_kind("a.docx", b"PK\x03\x04xx"), "docx")
        self.assertEqual(cases.detect_kind("scan.jpg", b"\xff\xd8\xff\xe0"), "image")
        self.assertEqual(cases.detect_kind("note.txt", "ข้อความ".encode()), "txt")
        for name, head in (("a.exe", b"MZ"), ("fake.pdf", b"PK\x03\x04"), ("x.png", b"%PDF"), ("b.txt", b"\x00\x01"),
                           ("noext", b"%PDF")):
            with self.subTest(name=name), self.assertRaises(ValueError):
                cases.detect_kind(name, head)


class ExtractPagesTests(TempDirTestCase):
    def test_txt_utf8_and_windows_thai(self):
        self.assertEqual(cases.extract_pages(self.file("a.txt", "โจทก์ฟ้อง".encode()), "txt"), [(None, "โจทก์ฟ้อง", False)])
        self.assertEqual(cases.extract_pages(self.file("b.txt", "จำเลยให้การ".encode("cp874")), "txt")[0][1], "จำเลยให้การ")

    def test_docx_paragraphs_and_tables(self):
        import docx
        d = docx.Document()
        d.add_paragraph("คำฟ้องคดีแพ่ง")
        table = d.add_table(rows=1, cols=2)
        table.rows[0].cells[0].text, table.rows[0].cells[1].text = "ค่าเสียหาย", "100,000 บาท"
        d.add_paragraph("ขอศาลพิพากษา")
        path = self.tmp / "a.docx"
        d.save(path)
        text = cases.extract_pages(path, "docx")[0][1]
        self.assertLess(text.index("คำฟ้องคดีแพ่ง"), text.index("ค่าเสียหาย | 100,000 บาท"))
        self.assertLess(text.index("100,000"), text.index("ขอศาลพิพากษา"))

    def test_pdf_text_layer_and_scanned_page(self):
        path = self.file("a.pdf", minimal_pdf(["The plaintiff sued the defendant for unpaid rent", None]))
        ocr = MagicMock()
        ocr.page_text.return_value = "ข้อความจาก OCR"
        progress = []
        pages = cases.extract_pages(path, "pdf", ocr=ocr, on_page=lambda *a: progress.append(a))
        self.assertIn("plaintiff sued", pages[0][1])
        self.assertEqual(pages[0][2], False)
        self.assertEqual(pages[1], (2, "ข้อความจาก OCR", True))  # blank page -> OCR
        png = ocr.page_text.call_args.args[0]
        self.assertTrue(png.startswith(b"\x89PNG"))
        from PIL import Image
        self.assertEqual(max(Image.open(io.BytesIO(png)).size), 1800)
        self.assertEqual(progress, [(1, 2, 0), (2, 2, 1)])

    def test_pdf_force_ocr_and_no_ocr(self):
        path = self.file("a.pdf", minimal_pdf(["Readable text layer here, long enough", None]))
        ocr = MagicMock()
        ocr.page_text.return_value = "ocr"
        self.assertEqual([p[2] for p in cases.extract_pages(path, "pdf", ocr=ocr, force_ocr=True)], [True, True])
        self.assertEqual([p[2] for p in cases.extract_pages(path, "pdf", ocr=None)], [False, False])

    def test_cancel_from_progress_callback(self):
        path = self.file("a.pdf", minimal_pdf(["one page of text here, long enough", "two"]))
        with self.assertRaises(cases.Cancelled):
            cases.extract_pages(path, "pdf", on_page=lambda *a: False)

    def test_broken_files_are_document_errors(self):
        for name, kind in (("a.pdf", "pdf"), ("a.docx", "docx")):
            with self.subTest(kind=kind), self.assertRaises(cases.DocumentError):
                cases.extract_pages(self.file(name, b"PK\x03\x04 not really"), kind)
        with self.assertRaises(cases.DocumentError):
            cases.extract_pages(self.file("s.png", b"\x89PNG"), "image", ocr=None)  # images need OCR


# ---------------------------------------------------------------- background job

class DocumentJobTests(TempDirTestCase):
    def setUp(self):
        super().setUp()
        fast_hash = patch("db.PBKDF2_ITERATIONS", 1000)
        fast_hash.start()
        self.addCleanup(fast_hash.stop)
        self.store = db.Store(self.tmp / "app.db")
        self.user = self.store.create_user("alice", "secret1")
        self.case = self.store.create_case(self.user["id"], "คดีเช่า")
        self.ocr = None
        self.jobs = cases.DocumentJobs(lambda: self.store, fake_encode, lambda: self.ocr, workers=1)

    def doc(self, name, data, kind):
        d = self.store.add_document(self.case["id"], name, kind, len(data))
        return d, self.file("upload-" + name, data)

    def test_txt_becomes_ready_chunks_and_upload_is_deleted(self):
        d, path = self.doc("a.txt", ("ผู้เช่าค้างค่าเช่า " * 200).encode(), "txt")
        self.jobs.run(d["id"], self.case["id"], str(path), "txt")
        row = self.store.get_case(self.user["id"], self.case["id"])["documents"][0]
        self.assertEqual((row["status"], row["progress"], row["error"]), ("ready", 1.0, None))
        self.assertGreater(row["chars"], 3000)
        chunks = self.store.case_chunks(self.user["id"], self.case["id"])
        self.assertGreater(len(chunks), 2)
        self.assertEqual(len(np.frombuffer(chunks[0]["dense"], dtype=np.float32)), 64)
        self.assertFalse(path.exists())

    def test_scan_without_ocr_is_an_error_and_still_deleted(self):
        d, path = self.doc("scan.pdf", minimal_pdf([None, None]), "pdf")
        self.jobs.run(d["id"], self.case["id"], str(path), "pdf")
        row = self.store.get_case(self.user["id"], self.case["id"])["documents"][0]
        self.assertEqual(row["status"], "error")
        self.assertIn("OCR", row["error"])
        self.assertFalse(path.exists())

    def test_scan_with_ocr(self):
        self.ocr = MagicMock()
        self.ocr.page_text.return_value = "สำเนาโฉนดที่ดิน เลขที่ 1234 " * 10
        d, path = self.doc("scan.pdf", minimal_pdf([None]), "pdf")
        self.jobs.run(d["id"], self.case["id"], str(path), "pdf")
        row = self.store.get_case(self.user["id"], self.case["id"])["documents"][0]
        self.assertEqual((row["status"], row["pages"], row["ocr_pages"]), ("ready", 1, 1))
        self.assertEqual(self.store.case_chunks(self.user["id"], self.case["id"])[0]["page"], 1)

    def test_deleted_while_processing_stops_quietly(self):
        d, path = self.doc("a.txt", "ข้อความ ".encode() * 300, "txt")

        def encode_then_delete(texts, on_done=None):
            self.store.delete_document(self.user["id"], self.case["id"], d["id"])
            return fake_encode(texts, on_done)

        jobs = cases.DocumentJobs(lambda: self.store, encode_then_delete, lambda: None, workers=1)
        jobs.run(d["id"], self.case["id"], str(path), "txt")
        self.assertEqual(self.store.get_case(self.user["id"], self.case["id"])["documents"], [])
        self.assertEqual(self.store.case_chunks(self.user["id"], self.case["id"]), [])
        self.assertFalse(path.exists())

    def test_unexpected_failure_is_shown_on_the_row(self):
        d, path = self.doc("a.txt", "ข้อความ".encode(), "txt")
        jobs = cases.DocumentJobs(lambda: self.store, MagicMock(side_effect=RuntimeError("endpoint down")),
                                  lambda: None, workers=1)
        with patch("traceback.print_exc"):
            jobs.run(d["id"], self.case["id"], str(path), "txt")
        row = self.store.get_case(self.user["id"], self.case["id"])["documents"][0]
        self.assertEqual(row["status"], "error")
        self.assertIn("endpoint down", row["error"])

    def test_restart_fails_unfinished_documents(self):
        d, _ = self.doc("a.txt", b"x", "txt")
        self.store.update_document(d["id"], status="embedding")
        self.assertEqual(self.store.fail_unfinished_documents(cases.INTERRUPTED), 1)
        self.assertEqual(self.store.get_case(self.user["id"], self.case["id"])["documents"][0]["status"], "error")


# ---------------------------------------------------------------- API

class CaseApiBase(TempDirTestCase):
    def setUp(self):
        super().setUp()
        fast_hash = patch("db.PBKDF2_ITERATIONS", 1000)
        fast_hash.start()
        self.addCleanup(fast_hash.stop)
        self.store = db.Store(self.tmp / "app.db")
        old, server._store = server._store, self.store
        self.addCleanup(setattr, server, "_store", old)
        self.alice = self.store.create_user("alice", "secret1")
        self.bob = self.store.create_user("bob", "secret2")
        # jobs run inline with the fake encoder; uploads land in the temp dir
        jobs = cases.DocumentJobs(lambda: self.store, fake_encode, lambda: None, workers=1)
        jobs.submit = lambda *a, **kw: jobs.run(*a, **kw)
        for p in (patch("server._document_jobs", jobs), patch("server.UPLOAD_DIR", self.tmp / "uploads"),
                  patch("server.encode_passages", fake_encode)):
            p.start()
            self.addCleanup(p.stop)
        reranker = MagicMock()
        reranker.score.side_effect = lambda q, texts: np.array([len(set(q.split()) & set(t.split())) for t in texts],
                                                                dtype=np.float32)
        p = patch.object(server.retrieval_models, "reranker", reranker)
        p.start()
        self.addCleanup(p.stop)

    def upload(self, case_id, name, data, user=None, **form):
        return api(user or self.alice).post(f"/api/cases/{case_id}/documents", files={"file": (name, data)},
                                            data={k: str(v).lower() for k, v in form.items()})


class CaseApiTests(CaseApiBase):
    def test_create_list_rename_delete_and_ownership(self):
        cid = api(self.alice).post("/api/cases", json={}).json()["case"]["id"]
        listed = api(self.alice).get("/api/cases").json()
        self.assertEqual([c["title"] for c in listed["cases"]], [server.NEW_CASE_TITLE])
        self.assertIn("ocr", listed)
        self.assertEqual(api(self.alice).patch(f"/api/cases/{cid}", json={"title": " คดีเช่าที่ดิน "}).status_code, 200)
        self.assertEqual(api(self.alice).get(f"/api/cases/{cid}").json()["case"]["title"], "คดีเช่าที่ดิน")
        for method in ("get", "delete"):
            self.assertEqual(getattr(api(self.bob), method)(f"/api/cases/{cid}").status_code, 404)
        self.assertEqual(self.upload(cid, "a.txt", "x".encode(), user=self.bob).status_code, 404)
        self.assertEqual(api(None).get("/api/cases").status_code, 401)
        self.assertEqual(api(self.alice).delete(f"/api/cases/{cid}").status_code, 200)
        self.assertEqual(api(self.alice).get("/api/cases").json()["cases"], [])

    def test_upload_processes_text_and_search_finds_it(self):
        cid = self.store.create_case(self.alice["id"], "คดี")["id"]
        lease = "\n\n".join(["ผู้เช่า ค้างชำระ ค่าเช่า สาม เดือน ผู้ให้เช่า บอกเลิก สัญญาเช่า"] * 30)
        labor = "\n\n".join(["ลูกจ้าง ถูก เลิกจ้าง โดย ไม่มี ความผิด เรียก ค่าชดเชย"] * 30)
        r1 = self.upload(cid, "คำฟ้องเช่า.txt", lease.encode())
        r2 = self.upload(cid, "แรงงาน.txt", labor.encode())
        self.assertEqual((r1.status_code, r2.status_code), (200, 200))
        docs = api(self.alice).get(f"/api/cases/{cid}").json()["case"]["documents"]
        self.assertEqual([(d["filename"], d["status"]) for d in docs], [("คำฟ้องเช่า.txt", "ready"), ("แรงงาน.txt", "ready")])
        self.assertEqual(list((self.tmp / "uploads").iterdir()), [])  # uploads never stay
        res = api(self.alice).post(f"/api/cases/{cid}/search", json={"query": "ลูกจ้าง เลิกจ้าง ค่าชดเชย"}).json()["results"]
        self.assertEqual(res[0]["filename"], "แรงงาน.txt")
        self.assertLessEqual(len(res), server.CASE_SEARCH_K)
        self.assertEqual(api(self.bob).post(f"/api/cases/{cid}/search", json={"query": "x"}).status_code, 404)
        did = docs[1]["id"]
        self.assertEqual(api(self.alice).delete(f"/api/cases/{cid}/documents/{did}").status_code, 200)
        res = api(self.alice).post(f"/api/cases/{cid}/search", json={"query": "ลูกจ้าง เลิกจ้าง"}).json()["results"]
        self.assertTrue(all(r["filename"] == "คำฟ้องเช่า.txt" for r in res))

    def test_upload_validation(self):
        cid = self.store.create_case(self.alice["id"], "คดี")["id"]
        self.assertEqual(self.upload(cid, "virus.exe", b"MZ....").status_code, 400)
        self.assertEqual(self.upload(cid, "fake.pdf", b"not a pdf").status_code, 400)
        self.assertEqual(self.upload(cid, "empty.txt", b"").status_code, 400)
        with patch("cases.MAX_UPLOAD_BYTES", 100):
            self.assertEqual(self.upload(cid, "big.txt", b"x" * 5000).status_code, 413)
        r = api(self.alice).post(f"/api/cases/{cid}/documents", data={"x": "1"})  # no file part
        self.assertEqual(r.status_code, 422)
        self.assertEqual(self.store.get_case(self.alice["id"], cid)["documents"], [])
        self.assertFalse(any((self.tmp / "uploads").glob("*")) if (self.tmp / "uploads").exists() else False)

    def test_filename_is_only_a_label(self):
        cid = self.store.create_case(self.alice["id"], "คดี")["id"]
        r = self.upload(cid, "../../server.py.txt", "ข้อความ".encode())
        self.assertEqual(r.json()["document"]["filename"], "server.py.txt")


# ---------------------------------------------------------------- case vs precedents

SUMMARY = {"case_type": "แพ่ง - เช่า", "facts": "ผู้เช่าค้างค่าเช่าสามเดือน ผู้ให้เช่าบอกเลิกสัญญา",
           "issues": ["ผู้เช่าค้างค่าเช่าสามเดือน ผู้ให้เช่าบอกเลิกสัญญาเช่าได้หรือไม่"], "laws": ["ป.พ.พ. มาตรา 560"]}


def fake_llm_json(model, prompt, source, max_tokens=None):
    if source == "case_map":
        return {"facts": ["ค้างค่าเช่า"], "claims": [], "issues": ["บอกเลิกสัญญา"], "laws": []}
    return SUMMARY


def fake_precedents(queries, modules, top_k, year_range, models):
    return [{"docid": "11", "case_number": "1234/2560", "year": 2560, "law": "มาตรา 560", "text": "ค้างค่าเช่า",
             "score": 0.9, "query": queries[0]},
            {"docid": "13", "case_number": "1234/2560", "year": 2560, "law": "มาตรา 560", "text": "ค้างค่าเช่า",
             "score": 0.8, "query": queries[0]},  # the same judgment again under another docid
            {"docid": "12", "case_number": "77/2555", "year": 2555, "law": "", "text": "บอกเลิก", "score": 0.5,
             "query": queries[-1]}][:top_k]


class FakeStream:
    def __init__(self, prompt):
        self.prompt = prompt

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False


def fake_tokens(resp, model, t0, source):
    for piece in ("## ฎีกาที่ใกล้เคียง\n", "### [1] ฎีกาที่ 1234/2560"):
        yield "token", piece
    yield "done", {"elapsed_sec": 1.0, "tokens_per_sec": 30.0, "eval_count": 12}


def events_of(response):
    import json
    return [json.loads(line) for line in response.text.splitlines() if line.strip()]


class CaseAnalysisTests(CaseApiBase):
    def setUp(self):
        super().setUp()
        self.prompts = []

        def open_stream(model, prompt, max_tokens=None):
            self.prompts.append((prompt, max_tokens))
            return FakeStream(prompt), 0.0

        for p in (patch("server.llm_generate_json", side_effect=fake_llm_json),
                  patch("server.llm_open_stream", side_effect=open_stream),
                  patch("server.iter_llm_stream", side_effect=fake_tokens),
                  patch("chat.retrieve", side_effect=fake_precedents),
                  patch.object(server.case_store, "get", side_effect=lambda docid: {"short_text": f"หลักของคดี {docid}"})):
            p.start()
            self.addCleanup(p.stop)
        self.cid = self.store.create_case(self.alice["id"], "คดีเช่า")["id"]

    def add_text(self, text="ผู้เช่า ค้างชำระ ค่าเช่า สาม เดือน"):
        r = self.upload(self.cid, "คำฟ้อง.txt", text.encode())
        self.assertEqual(r.status_code, 200)
        return r.json()["document"]["id"]

    def analyze(self, user=None, **body):
        return api(user or self.alice).post(f"/api/cases/{self.cid}/analyze", json={"model": "m", **body})

    def test_streams_summary_precedents_comparison_and_saves_it(self):
        doc_id = self.add_text()
        r = self.analyze()
        self.assertEqual(r.status_code, 200)
        evs = events_of(r)
        self.assertEqual([e["type"] for e in evs],
                         ["stage", "summary", "stage", "retrieval", "stage"] + ["token"] * 5 + ["done"])
        self.assertEqual(evs[0], {"type": "stage", "stage": "summarize", "done": 0, "total": 1, "truncated": False})
        self.assertEqual(evs[1]["summary"], SUMMARY)
        self.assertEqual([x["case_number"] for x in evs[3]["retrieved"]], ["1234/2560", "77/2555"])
        self.assertEqual(evs[3]["retrieved"][0]["query"], SUMMARY["issues"][0])
        self.assertEqual(evs[3]["queries"][0], SUMMARY["issues"][0])
        saved = evs[-1]["analysis"]
        part = "## ฎีกาที่ใกล้เคียง\n### [1] ฎีกาที่ 1234/2560"
        self.assertEqual(saved["content"], part + "\n\n" + part)  # the precedents call, then the outlook call
        self.assertEqual(saved["meta"]["documents"], [doc_id])
        self.assertEqual(saved["meta"]["summary"], SUMMARY)
        self.assertEqual(len(self.prompts), 2)
        self.assertIn(part, self.prompts[1][0])  # the outlook call reads the comparison written before it
        self.assertEqual([c.args[3] for c in server.iter_llm_stream.call_args_list], ["case_compare", "case_outlook"])
        self.assertEqual(saved["meta"]["eval_count"], 24)
        prompt, max_tokens = self.prompts[0]
        self.assertIn(SUMMARY["facts"], prompt)
        self.assertIn("สาระสำคัญ: หลักของคดี 11", prompt)
        self.assertEqual(prompt.count("1234/2560"), 1)  # a duplicate judgment is compared once
        self.assertIn("[2] คำพิพากษาศาลฎีกาที่ 77/2555", prompt)
        self.assertFalse(saved["meta"]["cut_off"])
        self.assertEqual(max_tokens, COMPARE_MAX_TOKENS)
        got = api(self.alice).get(f"/api/cases/{self.cid}").json()
        self.assertEqual(got["analysis"]["content"], saved["content"])
        self.assertIsNone(api(self.alice).get(f"/api/cases/{self.store.create_case(self.alice['id'], 'x')['id']}")
                          .json()["analysis"])

    def test_an_answer_that_hits_the_token_cap_is_marked_cut_off(self):
        self.add_text()

        def capped(resp, model, t0, source):
            yield "token", "ยาวมาก"
            yield "done", {"elapsed_sec": 1.0, "tokens_per_sec": 30.0, "eval_count": COMPARE_MAX_TOKENS}

        with patch("server.iter_llm_stream", side_effect=capped):
            evs = events_of(self.analyze())
        self.assertTrue(evs[-1]["analysis"]["meta"]["cut_off"])

    def test_top_k_and_years_reach_the_search(self):
        self.add_text()
        with patch("chat.retrieve", side_effect=fake_precedents) as retrieve:
            evs = events_of(self.analyze(filters={"top_k": 1, "year_from": 2550, "year_to": 2560}))
        queries = evs[3]["queries"]
        self.assertEqual([c.args[0] for c in retrieve.call_args_list], [[q] for q in queries])  # one search per query
        _queries, modules, top_k, year_range, _models = retrieve.call_args.args
        self.assertEqual((top_k, year_range), (1, (2550, 2560)))
        self.assertEqual(modules, server.CASE_ANALYSIS_MODULES)
        self.assertEqual(len(evs[3]["retrieved"]), 1)

    def test_long_case_is_mapped_in_parts(self):
        long = "\n\n".join(["ผู้เช่า ค้างชำระ ค่าเช่า " * 20] * 40)  # well over one map batch
        self.add_text(long)
        evs = events_of(self.analyze())
        stages = [e for e in evs if e["type"] == "stage" and e["stage"] == "summarize"]
        self.assertGreater(stages[0]["total"], 1)
        self.assertEqual(stages[-1]["done"], stages[-1]["total"])
        sources = [c.args[2] for c in server.llm_generate_json.call_args_list]
        self.assertEqual(sources.count("case_map"), stages[0]["total"])
        self.assertEqual(sources[-1], "case_summary")

    def test_validation_and_ownership(self):
        self.assertEqual(self.analyze().status_code, 400)  # nothing readable yet
        self.add_text()
        self.assertEqual(self.analyze(user=self.bob).status_code, 404)
        self.assertEqual(api(self.alice).post(f"/api/cases/{self.cid}/analyze", json={}).status_code, 400)
        self.assertEqual(self.analyze(filters={"top_k": 99}).status_code, 400)
        self.store.add_document(self.cid, "ยังอ่านอยู่.pdf", "pdf", 10)  # queued, never processed
        self.assertEqual(self.analyze().status_code, 409)

    def test_failing_before_a_summary_keeps_the_previous_analysis(self):
        self.add_text()
        self.store.save_case_analysis(self.cid, "ผลเดิม", {"summary": SUMMARY})
        with patch("server.llm_generate_json", side_effect=RuntimeError("LLM down")):
            evs = events_of(self.analyze())
        self.assertEqual(evs[-1]["type"], "error")
        self.assertIn("LLM down", evs[-1]["error"])
        self.assertIsNone(evs[-1]["analysis"])
        self.assertEqual(self.store.get_case_analysis(self.alice["id"], self.cid)["content"], "ผลเดิม")

    def test_no_precedents_found_says_so_without_the_llm(self):
        self.add_text()
        with patch("chat.retrieve", return_value=[]):
            evs = events_of(self.analyze())
        self.assertEqual(evs[-1]["type"], "done")
        self.assertIn("ไม่พบคำพิพากษา", evs[-1]["analysis"]["content"])
        self.assertEqual(self.prompts, [])

    def test_stop_mid_comparison_saves_what_was_written(self):
        self.add_text()
        chunks = self.store.case_texts(self.alice["id"], self.cid)
        events = server.case_analysis_events(self.alice["id"], self.cid, chunks, "m", server.NO_FILTERS)
        for ev in events:
            if ev["type"] == "token":
                break
        events.close()  # what the server does when the browser stops reading
        saved = self.store.get_case_analysis(self.alice["id"], self.cid)
        self.assertEqual(saved["content"], "## ฎีกาที่ใกล้เคียง\n")
        self.assertTrue(saved["meta"]["stopped"])

    def test_store_scopes_and_cascades(self):
        self.store.save_case_analysis(self.cid, "ผล", {})
        self.assertIsNone(self.store.get_case_analysis(self.bob["id"], self.cid))
        self.store.save_case_analysis(self.cid, "ผลใหม่", {})
        self.assertEqual(self.store.get_case_analysis(self.alice["id"], self.cid)["content"], "ผลใหม่")
        self.store.delete_case(self.alice["id"], self.cid)
        self.assertFalse(self.store.save_case_analysis(self.cid, "หลังลบ", {}))
        self.assertIsNone(self.store.get_case_analysis(self.alice["id"], self.cid))


if __name__ == "__main__":
    unittest.main()

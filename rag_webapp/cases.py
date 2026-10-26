"""
Case files: documents a user uploads (pleadings, evidence, a whole case
file) turned into text that chat and precedent search can use.

An upload is saved to a temporary file, a background job reads its text
(PDF text layer, DOCX, TXT; scanned pages and images through OCR), and the
file is deleted the moment its text is out -- only the text, its chunks and
their embeddings are kept (db: case_documents / case_chunks). Progress goes
to the document's row, which the page polls.

    detect_kind(name, head)            -> "pdf" | "docx" | "txt" | "image", or ValueError
    extract_pages(path, kind, ...)     -> [(page number or None, text, used_ocr)]
    DocumentJobs(...).submit(...)      -> runs extract -> chunk -> embed in the background
"""
import io
import os
import traceback
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

MAX_UPLOAD_BYTES = int(os.environ.get("RAG_MAX_UPLOAD_MB", "25")) * 1024 * 1024
MAX_PAGES = 500
MAX_OCR_PAGES = int(os.environ.get("RAG_OCR_MAX_PAGES", "200"))  # GPU time per document
OCR_MIN_CHARS = 30  # a PDF page with less text than this is treated as a scan
EXTENSIONS = {".pdf": "pdf", ".docx": "docx", ".txt": "txt", ".png": "image", ".jpg": "image", ".jpeg": "image"}
INTERRUPTED = "ระบบเริ่มทำงานใหม่ระหว่างประมวลผล กรุณาอัปโหลดไฟล์นี้อีกครั้ง"


class DocumentError(Exception):
    """A problem with the document itself; the message is shown to the user."""


class Cancelled(Exception):
    """The document (or its case) was deleted while it was being processed."""


def detect_kind(filename, head):
    """The document kind from its extension, checked against its first
    bytes, so a renamed file can't pass as another type."""
    kind = EXTENSIONS.get(Path(filename or "").suffix.lower())
    if kind is None:
        raise ValueError("รองรับเฉพาะไฟล์ PDF, DOCX, TXT, PNG และ JPG")
    ok = {"pdf": head.startswith(b"%PDF"),
          "docx": head.startswith(b"PK\x03\x04"),
          "image": head.startswith(b"\x89PNG") or head.startswith(b"\xff\xd8\xff"),
          "txt": b"\x00" not in head}[kind]
    if not ok:
        raise ValueError(f"เนื้อไฟล์ไม่ตรงกับนามสกุล {Path(filename).suffix}")
    return kind


def _scaled_png(image):
    """A PIL image as PNG with its longer side at the OCR model's 1800 px."""
    from retrieval.remote_models import OCR_IMAGE_SIDE
    image = image.convert("RGB")
    w, h = image.size
    if max(w, h) != OCR_IMAGE_SIDE:
        scale = OCR_IMAGE_SIDE / max(w, h)
        from PIL import Image
        image = image.resize((max(1, round(w * scale)), max(1, round(h * scale))), Image.Resampling.LANCZOS)
    buf = io.BytesIO()
    image.save(buf, format="PNG", optimize=True)
    return buf.getvalue()


def _decode_text(raw):
    for enc in ("utf-8-sig", "cp874"):  # cp874 = Windows Thai, still common in old .txt files
        try:
            return raw.decode(enc)
        except UnicodeDecodeError:
            continue
    raise DocumentError("อ่านไฟล์ข้อความไม่ได้ (ต้องเป็น UTF-8 หรือ Windows-874)")


def _docx_text(path):
    """Paragraphs and table rows in document order."""
    import docx
    document = docx.Document(path)
    parts = []
    for block in document.element.body.iterchildren():
        tag = block.tag.rsplit("}", 1)[-1]
        if tag == "p":
            text = "".join(node.text or "" for node in block.iter() if node.tag.endswith("}t"))
            parts.append(text)
        elif tag == "tbl":
            for row in block.iter():
                if row.tag.endswith("}tr"):
                    cells = ["".join(n.text or "" for n in cell.iter() if n.tag.endswith("}t"))
                             for cell in row if cell.tag.endswith("}tc")]
                    parts.append(" | ".join(c.strip() for c in cells))
            parts.append("")
    return "\n".join(parts)


def extract_pages(path, kind, ocr=None, force_ocr=False, on_page=None):
    """[(page, text, used_ocr)] for a document. PDF pages with (almost) no
    text layer -- or every page with force_ocr, for PDFs whose Thai text
    layer comes out garbled -- go through `ocr` (RemoteOCR or None).
    on_page(done, total, ocr_used_so_far) reports progress; returning False
    from it stops the work (Cancelled)."""
    def report(done, total, ocr_count):
        if on_page and on_page(done, total, ocr_count) is False:
            raise Cancelled()

    if kind == "txt":
        return [(None, _decode_text(Path(path).read_bytes()), False)]
    if kind == "docx":
        try:
            return [(None, _docx_text(path), False)]
        except Exception as e:  # noqa: BLE001 -- a broken file is the user's to fix
            raise DocumentError(f"เปิดไฟล์ DOCX ไม่ได้: {e}") from None
    if kind == "image":
        if ocr is None:
            raise DocumentError("ไฟล์รูปภาพต้องใช้ OCR แต่ระบบยังไม่ได้เปิด OCR")
        from PIL import Image
        try:
            with Image.open(path) as img:
                png = _scaled_png(img)
        except Exception as e:  # noqa: BLE001
            raise DocumentError(f"เปิดไฟล์รูปไม่ได้: {e}") from None
        report(0, 1, 0)
        text = ocr.page_text(png)
        report(1, 1, 1)
        return [(1, text, True)]

    import pypdfium2 as pdfium
    try:
        pdf = pdfium.PdfDocument(path)
    except Exception as e:  # noqa: BLE001
        raise DocumentError(f"เปิดไฟล์ PDF ไม่ได้ (ไฟล์เสียหรือมีรหัสผ่าน): {e}") from None
    try:
        total = len(pdf)
        if total > MAX_PAGES:
            raise DocumentError(f"PDF ยาว {total} หน้า เกินขีดจำกัด {MAX_PAGES} หน้า")
        pages, ocr_count = [], 0
        for i in range(total):
            page = pdf[i]
            text = page.get_textpage().get_text_range() or ""
            needs_ocr = force_ocr or len("".join(text.split())) < OCR_MIN_CHARS
            used = False
            if needs_ocr and ocr is not None and ocr_count < MAX_OCR_PAGES:
                scale = 1800 / max(page.get_size())  # points -> the OCR model's 1800 px
                png = _scaled_png(page.render(scale=scale).to_pil())
                text, used = ocr.page_text(png), True
                ocr_count += 1
            pages.append((i + 1, text.replace("\r\n", "\n").replace("\r", "\n"), used))
            report(i + 1, total, ocr_count)
        return pages
    finally:
        pdf.close()


class DocumentJobs:
    """Background processing of uploads, a couple at a time. Each job owns
    its temporary upload and always deletes it."""

    def __init__(self, get_store, encode_many, get_ocr, workers=2):
        """get_store() -> db.Store; encode_many(texts, on_done) -> [(dense, sparse)];
        get_ocr() -> RemoteOCR or None (no OCR endpoint configured)."""
        self.get_store = get_store
        self.encode_many = encode_many
        self.get_ocr = get_ocr
        self._pool = ThreadPoolExecutor(max_workers=workers, thread_name_prefix="case-doc")

    def submit(self, doc_id, case_id, path, kind, force_ocr=False):
        return self._pool.submit(self.run, doc_id, case_id, path, kind, force_ocr)

    def _update(self, doc_id, **fields):
        if not self.get_store().update_document(doc_id, **fields):
            raise Cancelled()

    def run(self, doc_id, case_id, path, kind, force_ocr=False):
        from retrieval.case_files import chunk_pages
        store = self.get_store()
        try:
            self._update(doc_id, status="extracting", progress=0.02, detail=None)
            ocr = self.get_ocr()

            def on_page(done, total, ocr_count):
                status = "ocr" if ocr_count else "extracting"
                return store.update_document(doc_id, status=status, progress=round(0.02 + 0.58 * done / total, 3),
                                             detail=f"{done}/{total}", pages=total, ocr_pages=ocr_count)

            try:
                pages = extract_pages(path, kind, ocr=ocr, force_ocr=force_ocr, on_page=on_page)
            finally:
                Path(path).unlink(missing_ok=True)  # only the text is kept, never the upload

            text_pages = [(p, t) for p, t, _ in pages if t.strip()]
            ocr_pages = sum(1 for *_, used in pages if used)
            chars = sum(len(t) for _, t in text_pages)
            if not text_pages:
                raise DocumentError("ไม่พบข้อความในเอกสาร" + ("" if ocr else " (ถ้าเป็นภาพสแกน ต้องเปิด OCR ก่อน)"))
            skipped = [p for p, t, used in pages if not used and len("".join(t.split())) < OCR_MIN_CHARS]
            chunks = chunk_pages(text_pages)
            self._update(doc_id, status="embedding", progress=0.6, detail=f"0/{len(chunks)}",
                         pages=len(pages) if kind == "pdf" else None, ocr_pages=ocr_pages, chars=chars)

            def on_done(n):
                store.update_document(doc_id, progress=round(0.6 + 0.4 * n / len(chunks), 3),
                                      detail=f"{n}/{len(chunks)}")

            vectors = self.encode_many([c["text"] for c in chunks], on_done)
            for c, (dense, sparse) in zip(chunks, vectors):
                c["dense"] = np.asarray(dense, dtype=np.float32).reshape(-1).tobytes()
                c["sparse"] = {int(t): float(w) for t, w in sparse.items()}
            if not store.add_chunks(doc_id, case_id, chunks):
                raise Cancelled()
            note = None
            if kind == "pdf" and skipped and not ocr:
                note = f"ข้ามหน้าที่เป็นภาพสแกน {len(skipped)} หน้า (ยังไม่ได้เปิด OCR)"
            elif kind == "pdf" and ocr_pages >= MAX_OCR_PAGES:
                note = f"OCR ได้สูงสุด {MAX_OCR_PAGES} หน้าต่อไฟล์"
            self._update(doc_id, status="ready", progress=1.0, detail=note)
        except Cancelled:
            pass  # deleted meanwhile; its rows are gone already
        except DocumentError as e:
            store.update_document(doc_id, status="error", error=str(e))
        except Exception as e:  # noqa: BLE001 -- shown on the document row instead of lost in a thread
            traceback.print_exc()
            store.update_document(doc_id, status="error", error=f"ประมวลผลไม่สำเร็จ: {e}")
        finally:
            Path(path).unlink(missing_ok=True)

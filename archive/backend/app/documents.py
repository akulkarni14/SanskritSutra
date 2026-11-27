"""PDF extraction runs in a short-lived process with a hard wall-clock deadline."""
import io
import multiprocessing
import time
from .schemas import DocumentPage

MAX_BYTES = 8 * 1024 * 1024
MAX_TEXT = 100_000


def _extract_pdf(raw, sender):
    try:
        from pypdf import PdfReader
        reader = PdfReader(io.BytesIO(raw), strict=True)
        if reader.is_encrypted or len(reader.pages) > 50:
            raise ValueError("Encrypted PDFs and PDFs over 50 pages are unsupported")
        pages, length = [], 0
        for index, page in enumerate(reader.pages, 1):
            text = page.extract_text() or ""
            length += len(text)
            if length > MAX_TEXT:
                raise ValueError("Extracted text exceeds 100,000 characters")
            pages.append({"page": index, "text": text})
        sender.send({"pages": pages})
    except Exception:
        sender.send({"error": "PDF could not be extracted. Use an unencrypted text PDF of at most 50 pages and 100,000 characters."})
    finally:
        sender.close()


def extract_pdf(raw: bytes, filename: str, content_type: str):
    if len(raw) > MAX_BYTES:
        raise ValueError("PDF exceeds the 8 MiB limit")
    if not filename.lower().endswith(".pdf") or content_type != "application/pdf" or not raw.startswith(b"%PDF-"):
        raise ValueError("Upload a PDF with a valid PDF signature and MIME type")
    context = multiprocessing.get_context("spawn")
    receiver, sender = context.Pipe(duplex=False)
    process = context.Process(target=_extract_pdf, args=(raw, sender), daemon=True)
    process.start()
    sender.close()
    try:
        deadline = time.monotonic() + 15
        while time.monotonic() < deadline:
            if receiver.poll(0.1):
                try:
                    result = receiver.recv()
                except EOFError as exc:
                    raise ValueError("PDF extraction failed") from exc
                if "error" in result:
                    raise ValueError(result["error"])
                pages = [DocumentPage(**page) for page in result["pages"]]
                if not any(page.text.strip() for page in pages):
                    raise ValueError("No selectable text found. Scanned PDF OCR is not supported.")
                return pages
            if not process.is_alive():
                raise ValueError("PDF extraction failed")
        raise ValueError("PDF extraction exceeded the 15-second limit")
    finally:
        if process.is_alive():
            process.terminate()
        process.join(timeout=2)
        receiver.close()

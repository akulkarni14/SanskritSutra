"""Constrained text-PDF extraction for the temporary document explorer."""
from __future__ import annotations

import io

MAX_BYTES = 8 * 1024 * 1024
MAX_TEXT = 100_000


def extract_pdf(raw: bytes, filename: str, content_type: str) -> list[dict]:
    if len(raw) > MAX_BYTES:
        raise ValueError("PDF exceeds the 8 MiB limit")
    if not filename.lower().endswith(".pdf") or content_type != "application/pdf" or not raw.startswith(b"%PDF-"):
        raise ValueError("Upload a PDF with a valid PDF signature and MIME type")
    try:
        from pypdf import PdfReader
        reader = PdfReader(io.BytesIO(raw), strict=True)
        if reader.is_encrypted or len(reader.pages) > 50:
            raise ValueError("Encrypted PDFs and PDFs over 50 pages are unsupported")
        pages, total = [], 0
        for number, page in enumerate(reader.pages, 1):
            text = page.extract_text() or ""
            total += len(text)
            if total > MAX_TEXT:
                raise ValueError("Extracted text exceeds 100,000 characters")
            pages.append({"page": number, "text": text})
    except ValueError:
        raise
    except Exception as exc:
        raise ValueError("PDF could not be extracted. Use an unencrypted text PDF.") from exc
    if not any(page["text"].strip() for page in pages):
        raise ValueError("No selectable text was found. Scanned-PDF OCR is not part of this release.")
    return pages

"""Safe PDF text extraction with strict 2MB upload size enforcement."""

import io
from fastapi import UploadFile
from pypdf import PdfReader
from pypdf.errors import PdfReadError

MAX_PDF_SIZE_BYTES = 2 * 1024 * 1024  # 2 MB
CHUNK_SIZE_BYTES = 64 * 1024


class PDFValidationError(Exception):
    """Raised when an uploaded PDF fails size, format, or text extraction checks."""

    def __init__(self, message: str, status_code: int = 400) -> None:
        super().__init__(message)
        self.message = message
        self.status_code = status_code


def extract_text_from_pdf_bytes(pdf_bytes: bytes) -> str:
    """Validate raw PDF bytes and extract normalized text."""
    if not pdf_bytes:
        raise PDFValidationError("Uploaded PDF file is empty.", status_code=400)

    if len(pdf_bytes) > MAX_PDF_SIZE_BYTES:
        raise PDFValidationError(
            "PDF file exceeds the 2 MB size limit.", status_code=413
        )

    if not pdf_bytes.lstrip().startswith(b"%PDF-"):
        raise PDFValidationError(
            "Uploaded file does not appear to be a valid PDF document.",
            status_code=400,
        )

    try:
        reader = PdfReader(io.BytesIO(pdf_bytes))
    except PdfReadError as exc:
        raise PDFValidationError(
            f"Unable to read PDF file: {exc}", status_code=400
        ) from exc
    except Exception as exc:
        raise PDFValidationError(
            "Corrupted or unsupported PDF file.", status_code=400
        ) from exc

    if reader.is_encrypted:
        raise PDFValidationError(
            "Encrypted or password-protected PDFs are not supported. Please upload an unlocked PDF or paste your resume text.",
            status_code=400,
        )

    pages_text: list[str] = []
    for page in reader.pages:
        try:
            text = page.extract_text() or ""
        except Exception:
            text = ""
        cleaned = text.strip()
        if cleaned:
            pages_text.append(cleaned)

    full_text = "\n\n".join(pages_text).strip()
    if not full_text:
        raise PDFValidationError(
            "No selectable text could be extracted from the PDF (it may be a scanned image). Please paste your resume text instead.",
            status_code=400,
        )

    return full_text


async def extract_text_from_upload(upload_file: UploadFile) -> str:
    """Read an uploaded PDF in chunks up to 2MB and extract its text."""
    filename = (upload_file.filename or "").lower()
    content_type = (upload_file.content_type or "").lower()
    if filename and not filename.endswith(".pdf") and "pdf" not in content_type:
        raise PDFValidationError(
            "Only PDF files (.pdf) are supported for file uploads.", status_code=400
        )

    chunks: list[bytes] = []
    total_bytes = 0

    while True:
        chunk = await upload_file.read(CHUNK_SIZE_BYTES)
        if not chunk:
            break
        total_bytes += len(chunk)
        if total_bytes > MAX_PDF_SIZE_BYTES:
            raise PDFValidationError(
                "PDF file exceeds the 2 MB size limit.", status_code=413
            )
        chunks.append(chunk)

    return extract_text_from_pdf_bytes(b"".join(chunks))

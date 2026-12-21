from __future__ import annotations

from io import BytesIO
from pathlib import Path
from typing import Any

from pypdf import PdfReader


MAX_FILE_SIZE_BYTES = 5 * 1024 * 1024

SUPPORTED_EXTENSIONS = {
    ".pdf",
    ".txt",
    ".md",
}


class DocumentLoadError(Exception):
    """Raised when a document cannot be safely loaded."""


class DocumentLoader:
    """Validate and extract text from supported document formats."""

    def load(self, filename: str, content: bytes) -> dict[str, Any]:
        if not filename or not filename.strip():
            raise DocumentLoadError("A filename is required.")

        if not isinstance(content, bytes):
            raise DocumentLoadError("Document content must be bytes.")

        extension = Path(filename).suffix.lower()

        if extension not in SUPPORTED_EXTENSIONS:
            raise DocumentLoadError(
                f"Unsupported file type: {extension or 'unknown'}."
            )

        if not content:
            raise DocumentLoadError("The uploaded document is empty.")

        if len(content) > MAX_FILE_SIZE_BYTES:
            raise DocumentLoadError(
                "Document exceeds the 5 MB upload limit."
            )

        if extension == ".pdf":
            text, page_count = self._extract_pdf(content)
        else:
            text = self._decode_text(content)
            page_count = None

        text = text.strip()

        if not text:
            raise DocumentLoadError(
                "No readable text was found. Scanned PDFs require OCR."
            )

        return {
            "filename": Path(filename).name,
            "file_type": extension.lstrip("."),
            "text": text,
            "char_count": len(text),
            "page_count": page_count,
        }

    @staticmethod
    def _decode_text(content: bytes) -> str:
        try:
            return content.decode("utf-8-sig")
        except UnicodeDecodeError:
            try:
                return content.decode("cp1252")
            except UnicodeDecodeError as exc:
                raise DocumentLoadError(
                    "Text file encoding is not supported."
                ) from exc

    @staticmethod
    def _extract_pdf(content: bytes) -> tuple[str, int]:
        try:
            reader = PdfReader(BytesIO(content), strict=True)

            if reader.is_encrypted:
                raise DocumentLoadError(
                    "Password-protected PDFs are not supported."
                )

            pages = []
            for page in reader.pages:
                pages.append(page.extract_text() or "")

            return "\n\n".join(pages), len(reader.pages)

        except DocumentLoadError:
            raise
        except Exception as exc:
            raise DocumentLoadError(
                "Unable to read this PDF document."
            ) from exc


document_loader = DocumentLoader()

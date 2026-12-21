
from app.ingestion.document_loader import (
    DocumentLoader,
    DocumentLoadError,
)


def test_load_txt_document():
    loader = DocumentLoader()

    result = loader.load(
        "sample.txt",
        b"Enterprise AI knowledge platform"
    )

    assert result["filename"] == "sample.txt"
    assert result["file_type"] == "txt"
    assert result["text"] == "Enterprise AI knowledge platform"
    assert result["page_count"] is None


def test_load_markdown_document():
    loader = DocumentLoader()

    result = loader.load(
        "guide.md",
        b"# Enterprise AI\nDocument ingestion guide."
    )

    assert result["file_type"] == "md"
    assert "# Enterprise AI" in result["text"]


def test_reject_unsupported_extension():
    loader = DocumentLoader()

    try:
        loader.load("sample.exe", b"not supported")
        assert False, "Expected DocumentLoadError"
    except DocumentLoadError as exc:
        assert "Unsupported file type" in str(exc)


def test_reject_empty_document():
    loader = DocumentLoader()

    try:
        loader.load("empty.txt", b"")
        assert False, "Expected DocumentLoadError"
    except DocumentLoadError as exc:
        assert "empty" in str(exc).lower()


def test_reject_oversized_document():
    loader = DocumentLoader()

    content = b"A" * (5 * 1024 * 1024 + 1)

    try:
        loader.load("large.txt", content)
        assert False, "Expected DocumentLoadError"
    except DocumentLoadError as exc:
        assert "5 MB" in str(exc)


def test_extract_pdf_text_with_mocked_reader(monkeypatch):
    import app.ingestion.document_loader as module

    class FakePage:
        def extract_text(self):
            return "Enterprise AI PDF content"

    class FakeReader:
        def __init__(self, stream, strict=True):
            self.is_encrypted = False
            self.pages = [FakePage()]

    monkeypatch.setattr(module, "PdfReader", FakeReader)

    loader = DocumentLoader()
    result = loader.load("guide.pdf", b"mock PDF content")

    assert result["file_type"] == "pdf"
    assert result["text"] == "Enterprise AI PDF content"
    assert result["page_count"] == 1

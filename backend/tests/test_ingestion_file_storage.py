from app.ingestion.service import DocumentIngestionService
from app.rag.document_file_store import DocumentFileStore
from app.rag.sqlite_document_store import SQLiteDocumentStore


class FailingStore:
    def add_document(self, **kwargs):
        raise RuntimeError("Simulated database failure")


def test_ingestion_saves_original_file_and_sqlite_record(tmp_path):
    database = SQLiteDocumentStore(tmp_path / "documents.db")
    files = DocumentFileStore(tmp_path / "uploads")

    service = DocumentIngestionService(
        store=database,
        file_store=files,
    )

    content = b"Enterprise AI original document storage integration test."

    result = service.ingest("guide.txt", content)
    document_hash = result["document"]["document_hash"]

    stored = database.get_document(document_hash)
    original = files.get_path(document_hash, "txt")

    assert stored is not None
    assert original is not None
    assert original.read_bytes() == content
    assert result["original_file"]["duplicate"] is False


def test_duplicate_ingestion_does_not_create_another_file(tmp_path):
    database = SQLiteDocumentStore(tmp_path / "documents.db")
    files = DocumentFileStore(tmp_path / "uploads")

    service = DocumentIngestionService(
        store=database,
        file_store=files,
    )

    content = b"Enterprise AI duplicate integration test."

    first = service.ingest("guide.txt", content)
    second = service.ingest("guide.txt", content)

    assert (
        first["document"]["document_hash"]
        == second["document"]["document_hash"]
    )
    assert first["original_file"]["duplicate"] is False
    assert second["original_file"]["duplicate"] is True
    assert len(list((tmp_path / "uploads").glob("*.txt"))) == 1


def test_database_failure_rolls_back_new_original_file(tmp_path):
    files = DocumentFileStore(tmp_path / "uploads")

    service = DocumentIngestionService(
        store=FailingStore(),
        file_store=files,
    )

    content = b"Enterprise AI rollback integration test."

    import hashlib
    document_hash = hashlib.sha256(content).hexdigest()

    try:
        service.ingest("rollback.txt", content)
        assert False, "Expected database failure."
    except RuntimeError as exc:
        assert "Simulated database failure" in str(exc)

    assert files.get_path(document_hash, "txt") is None


def test_database_failure_preserves_preexisting_file(tmp_path):
    files = DocumentFileStore(tmp_path / "uploads")
    content = b"Preserve an existing original file."

    saved = files.save("guide.txt", content)

    service = DocumentIngestionService(
        store=FailingStore(),
        file_store=files,
    )

    try:
        service.ingest("guide.txt", content)
        assert False, "Expected database failure."
    except RuntimeError as exc:
        assert "Simulated database failure" in str(exc)

    original = files.get_path(saved["document_hash"], "txt")

    assert original is not None
    assert original.read_bytes() == content

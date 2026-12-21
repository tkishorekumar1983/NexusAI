from app.ingestion.service import DocumentIngestionService
from app.rag.document_store import DocumentStore


def test_ingestion_processes_text_document():
    store = DocumentStore()
    service = DocumentIngestionService(store=store)

    result = service.ingest(
        "guide.txt",
        b"Enterprise AI knowledge platform. " * 100,
    )

    assert result["document"]["filename"] == "guide.txt"
    assert result["document"]["file_type"] == "txt"
    assert result["document"]["chunk_count"] > 0
    assert result["chunks"]


def test_ingestion_hash_is_reproducible():
    store = DocumentStore()
    service = DocumentIngestionService(store=store)
    content = b"Enterprise AI document."

    first = service.ingest("guide.txt", content)
    second = service.ingest("guide.txt", content)

    assert (
        first["document"]["document_hash"]
        == second["document"]["document_hash"]
    )


def test_ingestion_rejects_unsupported_document():
    service = DocumentIngestionService(store=DocumentStore())

    try:
        service.ingest("guide.exe", b"not supported")
        assert False, "Expected an unsupported file error."
    except Exception as exc:
        assert "Unsupported file type" in str(exc)


def test_ingestion_saves_document_chunks_to_store():
    store = DocumentStore()
    service = DocumentIngestionService(store=store)

    content = (
        b"Enterprise AI knowledge platform. "
        b"Document retrieval and workflow automation."
    )

    result = service.ingest("enterprise-guide.txt", content)

    document_hash = result["document"]["document_hash"]
    stored_document = store.get_document(document_hash)

    assert stored_document is not None
    assert stored_document["metadata"]["filename"] == "enterprise-guide.txt"
    assert stored_document["metadata"]["chunk_count"] == len(result["chunks"])
    assert len(stored_document["chunks"]) == len(result["chunks"])
    assert stored_document["chunks"][0]["text"] == result["chunks"][0]["text"]

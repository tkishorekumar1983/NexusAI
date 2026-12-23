
from app.ingestion.service import DocumentIngestionService
from app.rag.retriever import DocumentRetriever
from app.rag.search_service import DocumentSearchService
from app.rag.sqlite_document_store import SQLiteDocumentStore


def create_services(tmp_path):
    store = SQLiteDocumentStore(
        tmp_path / "test_search.db"
    )

    ingestion = DocumentIngestionService(store=store)

    search = DocumentSearchService(
        store=store,
        retriever=DocumentRetriever(),
    )

    return store, ingestion, search


def test_search_finds_ingested_document(tmp_path):
    store, ingestion, search = create_services(tmp_path)

    ingestion.ingest(
        "ai-guide.txt",
        b"Enterprise AI knowledge management and document retrieval.",
        owner_id="user-a",
    )

    results = search.search(
        "knowledge management",
        user_id="user-a",
    )

    assert results
    assert results[0]["filename"] == "ai-guide.txt"
    assert results[0]["relevance_score"] > 0


def test_search_across_multiple_documents(tmp_path):
    store, ingestion, search = create_services(tmp_path)

    ingestion.ingest(
        "ai-guide.txt",
        b"Enterprise AI knowledge management platform.",
        owner_id="user-a",
    )

    ingestion.ingest(
        "automation-guide.txt",
        b"Business workflow automation and process management.",
        owner_id="user-a",
    )

    results = search.search(
        "automation workflow",
        user_id="user-a",
    )

    assert results
    assert results[0]["filename"] == "automation-guide.txt"


def test_search_returns_empty_when_no_documents_exist(tmp_path):
    store, ingestion, search = create_services(tmp_path)

    assert search.search(
        "enterprise AI",
        user_id="user-a",
    ) == []


def test_search_does_not_return_another_users_documents(tmp_path):
    store, ingestion, search = create_services(tmp_path)

    ingestion.ingest(
        "private-guide.txt",
        b"Confidential enterprise financial information.",
        owner_id="user-a",
    )

    results = search.search(
        "confidential financial information",
        user_id="user-b",
    )

    assert results == []


def test_search_requires_authenticated_user_id(tmp_path):
    store, ingestion, search = create_services(tmp_path)

    ingestion.ingest(
        "ai-guide.txt",
        b"Enterprise AI knowledge management.",
        owner_id="user-a",
    )

    import pytest

    with pytest.raises(
        ValueError,
        match="Authenticated user ID is required",
    ):
        search.search("knowledge management")

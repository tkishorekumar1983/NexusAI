from app.ingestion.service import DocumentIngestionService
from app.rag.document_store import DocumentStore
from app.rag.retriever import DocumentRetriever
from app.rag.search_service import DocumentSearchService


def test_search_finds_ingested_document():
    store = DocumentStore()
    ingestion = DocumentIngestionService(store=store)
    search = DocumentSearchService(
        store=store,
        retriever=DocumentRetriever(),
    )

    ingestion.ingest(
        "ai-guide.txt",
        b"Enterprise AI knowledge management and document retrieval.",
    )

    results = search.search("knowledge management")

    assert results
    assert results[0]["filename"] == "ai-guide.txt"
    assert results[0]["relevance_score"] > 0


def test_search_across_multiple_documents():
    store = DocumentStore()
    ingestion = DocumentIngestionService(store=store)
    search = DocumentSearchService(
        store=store,
        retriever=DocumentRetriever(),
    )

    ingestion.ingest(
        "ai-guide.txt",
        b"Enterprise AI knowledge management platform.",
    )

    ingestion.ingest(
        "automation-guide.txt",
        b"Business workflow automation and process management.",
    )

    results = search.search("automation workflow")

    assert results
    assert results[0]["filename"] == "automation-guide.txt"


def test_search_returns_empty_when_no_documents_exist():
    store = DocumentStore()
    search = DocumentSearchService(
        store=store,
        retriever=DocumentRetriever(),
    )

    assert search.search("enterprise AI") == []

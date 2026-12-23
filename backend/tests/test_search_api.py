import pytest
from fastapi.testclient import TestClient

from app.main import app
from app.ingestion.service import document_ingestion_service
from app.rag.search_service import document_search_service
from app.rag.sqlite_document_store import SQLiteDocumentStore


client = TestClient(app)


@pytest.fixture(autouse=True)
def isolated_document_store(tmp_path, monkeypatch):
    """Give each API test its own temporary SQLite database."""
    store = SQLiteDocumentStore(tmp_path / "test_documents.db")

    monkeypatch.setattr(document_ingestion_service, "store", store)
    monkeypatch.setattr(document_search_service, "store", store)

    return store


def test_search_api_returns_relevant_document():
    document_ingestion_service.ingest(
        "ai-guide.txt",
        b"Enterprise AI knowledge management and document retrieval.",
        owner_id="test-user-001",
    )

    response = client.post(
        "/documents/search",
        json={
            "query": "knowledge management",
            "top_k": 5,
        },
    )

    assert response.status_code == 200

    payload = response.json()
    assert payload["status"] == "success"
    assert payload["result_count"] > 0
    assert payload["results"][0]["filename"] == "ai-guide.txt"
    assert payload["results"][0]["relevance_score"] > 0


def test_search_api_returns_empty_results_when_store_is_empty():
    response = client.post(
        "/documents/search",
        json={"query": "enterprise AI"},
    )

    assert response.status_code == 200

    payload = response.json()
    assert payload["status"] == "success"
    assert payload["result_count"] == 0
    assert payload["results"] == []


def test_search_api_rejects_short_query():
    response = client.post(
        "/documents/search",
        json={"query": "A"},
    )

    assert response.status_code == 422


def test_search_api_rejects_top_k_above_limit():
    response = client.post(
        "/documents/search",
        json={
            "query": "enterprise AI",
            "top_k": 21,
        },
    )

    assert response.status_code == 422

from fastapi.testclient import TestClient

from app.main import app
from app.ingestion.service import document_ingestion_service
from app.rag.document_store import document_store


client = TestClient(app)


def test_search_api_returns_relevant_document():
    document_store.clear()

    try:
        document_ingestion_service.ingest(
            "ai-guide.txt",
            b"Enterprise AI knowledge management and document retrieval.",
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

    finally:
        document_store.clear()


def test_search_api_returns_empty_results_when_store_is_empty():
    document_store.clear()

    try:
        response = client.post(
            "/documents/search",
            json={"query": "enterprise AI"},
        )

        assert response.status_code == 200

        payload = response.json()
        assert payload["status"] == "success"
        assert payload["result_count"] == 0
        assert payload["results"] == []

    finally:
        document_store.clear()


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

import pytest
from fastapi.testclient import TestClient

from app.main import app
from app.ingestion.service import document_ingestion_service
from app.rag.document_file_store import DocumentFileStore
from app.rag.search_service import document_search_service
from app.rag.sqlite_document_store import SQLiteDocumentStore


client = TestClient(app)


@pytest.fixture(autouse=True)
def isolated_document_services(tmp_path, monkeypatch):
    """Keep document API tests isolated from persistent application storage."""
    store = SQLiteDocumentStore(tmp_path / "test_documents.db")
    file_store = DocumentFileStore(tmp_path / "uploads")

    monkeypatch.setattr(document_ingestion_service, "store", store)
    monkeypatch.setattr(document_ingestion_service, "file_store", file_store)
    monkeypatch.setattr(document_search_service, "store", store)

    return store, file_store


def ingest_sample():
    content = b"Enterprise AI document management test content."
    response = client.post(
        "/documents/ingest",
        files={"file": ("guide.txt", content, "text/plain")},
    )
    assert response.status_code == 200
    return response.json()["document"]["document_hash"], content


def test_list_documents_returns_empty_list():
    response = client.get("/documents")

    assert response.status_code == 200
    assert response.json()["documents"] == []
    assert response.json()["total"] == 0


def test_list_documents_returns_ingested_document():
    document_hash, _ = ingest_sample()

    response = client.get("/documents")

    assert response.status_code == 200
    payload = response.json()
    assert payload["total"] == 1
    assert payload["documents"][0]["document_hash"] == document_hash
    assert payload["documents"][0]["filename"] == "guide.txt"


def test_list_documents_validates_pagination():
    assert client.get("/documents?limit=0").status_code == 422
    assert client.get("/documents?limit=101").status_code == 422
    assert client.get("/documents?offset=-1").status_code == 422


def test_get_document_returns_metadata_and_chunks():
    document_hash, _ = ingest_sample()

    response = client.get(f"/documents/{document_hash}")

    assert response.status_code == 200
    payload = response.json()
    assert payload["document"]["document_hash"] == document_hash
    assert len(payload["chunks"]) > 0


def test_get_document_returns_404_for_missing_document():
    response = client.get(f"/documents/{'a' * 64}")

    assert response.status_code == 404


def test_get_document_rejects_invalid_hash():
    response = client.get("/documents/not-a-valid-hash")

    assert response.status_code == 400


def test_download_returns_original_file():
    document_hash, content = ingest_sample()

    response = client.get(f"/documents/{document_hash}/download")

    assert response.status_code == 200
    assert response.content == content
    assert "guide.txt" in response.headers.get("content-disposition", "")


def test_download_returns_404_when_original_file_is_missing(
    isolated_document_services,
):
    store, _ = isolated_document_services
    document_hash, _ = ingest_sample()

    # Remove only the original file to simulate missing storage.
    document = store.get_document(document_hash)
    file_path = document_ingestion_service.file_store.get_path(
        document_hash,
        document["metadata"]["file_type"],
    )
    file_path.unlink()

    response = client.get(f"/documents/{document_hash}/download")

    assert response.status_code == 404



def test_delete_requires_explicit_confirmation():
    document_hash, _ = ingest_sample()

    response = client.delete(f"/documents/{document_hash}")

    assert response.status_code == 409
    assert client.get(f"/documents/{document_hash}").status_code == 200
    assert client.get(f"/documents/{document_hash}/download").status_code == 200


def test_confirmed_delete_removes_document_chunks_and_original_file():
    document_hash, _ = ingest_sample()

    response = client.delete(
        f"/documents/{document_hash}?confirm=true"
    )

    assert response.status_code == 200
    assert response.json()["status"] == "deleted"

    assert client.get(f"/documents/{document_hash}").status_code == 404
    assert client.get(f"/documents/{document_hash}/download").status_code == 404


def test_delete_returns_404_for_missing_document():
    response = client.delete(
        f"/documents/{'b' * 64}?confirm=true"
    )

    assert response.status_code == 404


def test_delete_rejects_invalid_hash():
    response = client.delete("/documents/invalid-hash?confirm=true")

    assert response.status_code == 400
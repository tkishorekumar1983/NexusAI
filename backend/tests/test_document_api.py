from fastapi.testclient import TestClient

from app.main import app

client = TestClient(app)


def test_ingest_txt_document():
    content = b"Enterprise AI knowledge ingestion. " * 20

    response = client.post(
        "/documents/ingest",
        files={"file": ("guide.txt", content, "text/plain")},
    )

    assert response.status_code == 200

    payload = response.json()
    assert payload["status"] == "processed"
    assert payload["document"]["filename"] == "guide.txt"
    assert payload["document"]["file_type"] == "txt"
    assert payload["document"]["chunk_count"] == len(payload["chunks"])
    assert payload["document"]["char_count"] == len(content.decode().strip())


def test_ingest_rejects_unsupported_file():
    response = client.post(
        "/documents/ingest",
        files={"file": ("malware.exe", b"sample", "application/octet-stream")},
    )

    assert response.status_code == 400
    assert "Unsupported file type" in response.json()["detail"]


def test_ingest_rejects_empty_file():
    response = client.post(
        "/documents/ingest",
        files={"file": ("empty.txt", b"", "text/plain")},
    )

    assert response.status_code == 400
    assert "empty" in response.json()["detail"].lower()


def test_ingest_rejects_oversized_file():
    content = b"A" * (5 * 1024 * 1024 + 1)

    response = client.post(
        "/documents/ingest",
        files={"file": ("large.txt", content, "text/plain")},
    )

    assert response.status_code == 413
    assert "5 MB" in response.json()["detail"]

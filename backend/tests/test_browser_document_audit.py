import pytest
from fastapi.testclient import TestClient

import app.web as web_module
from app.main import app
from app.ingestion.service import document_ingestion_service
from app.rag.document_file_store import DocumentFileStore
from app.rag.sqlite_document_store import SQLiteDocumentStore


client = TestClient(app)


@pytest.fixture
def browser_audit_environment(tmp_path, monkeypatch):
    store = SQLiteDocumentStore(tmp_path / "browser_audit.db")
    file_store = DocumentFileStore(tmp_path / "uploads")

    monkeypatch.setattr(document_ingestion_service, "store", store)
    monkeypatch.setattr(document_ingestion_service, "file_store", file_store)
    monkeypatch.setattr(web_module, "sqlite_document_store", store)

    owner = {
        "user_id": "browser-audit-owner",
        "email": "browser-owner@example.test",
        "role": "user",
        "is_active": True,
    }

    monkeypatch.setattr(
        web_module,
        "get_web_user",
        lambda request: owner,
    )

    result = document_ingestion_service.ingest(
        filename="browser-audit-guide.txt",
        content=b"NexusAI browser audit verification document.",
        owner_id=owner["user_id"],
    )

    return {
        "store": store,
        "file_store": file_store,
        "document_hash": result["document"]["document_hash"],
        "owner": owner,
    }


def test_authorized_browser_view_records_audit_event(
    browser_audit_environment,
):
    env = browser_audit_environment

    response = client.get(
        f"/workspace/documents/view/{env['document_hash']}"
    )

    assert response.status_code == 200

    events = env["store"].list_audit_events(
        env["document_hash"],
        limit=20,
    )

    assert any(
        event["action"] == "document.viewed"
        and event["actor_user_id"] == env["owner"]["user_id"]
        for event in events
    )


def test_unauthorized_browser_view_does_not_record_event(
    browser_audit_environment,
    monkeypatch,
):
    env = browser_audit_environment

    unauthorized_user = {
        "user_id": "unrelated-browser-user",
        "email": "unrelated@example.test",
        "role": "user",
        "is_active": True,
    }

    monkeypatch.setattr(
        web_module,
        "get_web_user",
        lambda request: unauthorized_user,
    )

    response = client.get(
        f"/workspace/documents/view/{env['document_hash']}"
    )

    assert response.status_code == 404

    events = env["store"].list_audit_events(
        env["document_hash"],
        limit=20,
    )

    assert not any(
        event["action"] == "document.viewed"
        and event["actor_user_id"] == unauthorized_user["user_id"]
        for event in events
    )


def test_successful_browser_download_records_audit_event(
    browser_audit_environment,
):
    env = browser_audit_environment

    response = client.get(
        f"/workspace/documents/view/{env['document_hash']}/download"
    )

    assert response.status_code == 200
    assert response.content == b"NexusAI browser audit verification document."

    events = env["store"].list_audit_events(
        env["document_hash"],
        limit=20,
    )

    assert any(
        event["action"] == "document.downloaded"
        and event["actor_user_id"] == env["owner"]["user_id"]
        for event in events
    )


def test_admin_deletion_preserves_audit_event(
    browser_audit_environment,
):
    env = browser_audit_environment
    document_hash = env["document_hash"]

    response = client.delete(
        f"/documents/{document_hash}?confirm=true"
    )

    assert response.status_code == 200
    assert response.json()["status"] == "deleted"
    assert env["store"].get_document(document_hash) is None

    events = env["store"].list_audit_events(
        document_hash,
        limit=20,
    )

    assert any(
        event["action"] == "document.deleted"
        and event["actor_user_id"] == "test-admin-001"
        for event in events
    )


import pytest
from fastapi.testclient import TestClient

from app.main import app
from app.auth.dependencies import get_current_user
from app.auth.store import SQLiteUserStore
from app.ingestion.service import document_ingestion_service
from app.rag.document_file_store import DocumentFileStore
from app.rag.sqlite_document_store import SQLiteDocumentStore


client = TestClient(app)


@pytest.fixture
def sharing_environment(tmp_path, monkeypatch):
    """Create isolated user and document databases for sharing tests."""

    document_store = SQLiteDocumentStore(
        tmp_path / "sharing_documents.db"
    )

    file_store = DocumentFileStore(
        tmp_path / "uploads"
    )

    user_store = SQLiteUserStore(
        tmp_path / "sharing_users.db"
    )
    user_store.initialize()

    users = [
        ("owner-001", "owner@example.com", "user"),
        ("reader-001", "reader@example.com", "user"),
        ("admin-001", "admin@example.com", "admin"),
        ("inactive-001", "inactive@example.com", "user"),
    ]

    for user_id, email, role in users:
        user_store.create_user(
            user_id=user_id,
            email=email,
            password_hash="test-only-password-hash",
            role=role,
        )

    user_store.set_active("inactive-001", False)

    # The API and authentication dependency must use the same test store.
    from app.auth import dependencies
    from app.auth import store as auth_store

    monkeypatch.setattr(
        dependencies,
        "sqlite_user_store",
        user_store,
    )
    monkeypatch.setattr(
        auth_store,
        "sqlite_user_store",
        user_store,
    )

    monkeypatch.setattr(
        document_ingestion_service,
        "store",
        document_store,
    )
    monkeypatch.setattr(
        document_ingestion_service,
        "file_store",
        file_store,
    )

    current_user = {
        "user_id": "owner-001",
        "email": "owner@example.com",
        "role": "user",
        "is_active": True,
    }

    original_overrides = app.dependency_overrides.copy()

    app.dependency_overrides[get_current_user] = (
        lambda: current_user
    )

    try:
        yield {
            "store": document_store,
            "users": user_store,
            "current_user": current_user,
        }
    finally:
        app.dependency_overrides.clear()
        app.dependency_overrides.update(original_overrides)


@pytest.fixture
def owned_document(sharing_environment):
    """Create a document owned by the test owner."""

    response = client.post(
        "/documents/ingest",
        files={
            "file": (
                "sharing-guide.txt",
                b"Enterprise AI document sharing security test.",
                "text/plain",
            )
        },
    )

    assert response.status_code == 200

    return response.json()["document"]["document_hash"]


def test_owner_can_share_document_with_active_user(
    sharing_environment,
    owned_document,
):
    response = client.post(
        f"/documents/{owned_document}/share",
        json={"email": "reader@example.com"},
    )

    assert response.status_code == 200
    assert response.json()["status"] == "shared"
    assert response.json()["permission"] == "read"

    permission = sharing_environment["store"].get_document_permission(
        owned_document,
        "reader-001",
    )

    assert permission == "read"


def test_admin_can_share_document(
    sharing_environment,
    owned_document,
):
    sharing_environment["current_user"].update({
        "user_id": "admin-001",
        "email": "admin@example.com",
        "role": "admin",
    })

    response = client.post(
        f"/documents/{owned_document}/share",
        json={"email": "reader@example.com"},
    )

    assert response.status_code == 200
    assert response.json()["permission"] == "read"


def test_reader_cannot_share_document(
    sharing_environment,
    owned_document,
):
    store = sharing_environment["store"]

    store.grant_document_access(
        owned_document,
        "reader-001",
        "read",
    )

    sharing_environment["current_user"].update({
        "user_id": "reader-001",
        "email": "reader@example.com",
        "role": "user",
    })

    response = client.post(
        f"/documents/{owned_document}/share",
        json={"email": "inactive@example.com"},
    )

    assert response.status_code == 403


def test_sharing_rejects_nonexistent_user(
    sharing_environment,
    owned_document,
):
    response = client.post(
        f"/documents/{owned_document}/share",
        json={"email": "missing@example.com"},
    )

    assert response.status_code == 404


def test_sharing_rejects_inactive_user(
    sharing_environment,
    owned_document,
):
    response = client.post(
        f"/documents/{owned_document}/share",
        json={"email": "inactive@example.com"},
    )

    assert response.status_code == 409


def test_owner_can_view_document_sharing_list(
    sharing_environment,
    owned_document,
):
    sharing_environment["store"].grant_document_access(
        owned_document,
        "reader-001",
        "read",
    )

    response = client.get(
        f"/documents/{owned_document}/sharing"
    )

    assert response.status_code == 200

    payload = response.json()

    assert payload["total"] == 2

    permissions = {
        item["user_id"]: item["permission"]
        for item in payload["sharing"]
    }

    assert permissions["owner-001"] == "owner"
    assert permissions["reader-001"] == "read"


def test_reader_cannot_view_sharing_list(
    sharing_environment,
    owned_document,
):
    sharing_environment["store"].grant_document_access(
        owned_document,
        "reader-001",
        "read",
    )

    sharing_environment["current_user"].update({
        "user_id": "reader-001",
        "email": "reader@example.com",
        "role": "user",
    })

    response = client.get(
        f"/documents/{owned_document}/sharing"
    )

    assert response.status_code == 403


def test_owner_access_cannot_be_revoked(
    sharing_environment,
    owned_document,
):
    response = client.delete(
        f"/documents/{owned_document}/share/owner-001"
    )

    assert response.status_code == 409

    permission = sharing_environment["store"].get_document_permission(
        owned_document,
        "owner-001",
    )

    assert permission == "owner"


def test_owner_can_revoke_reader_access(
    sharing_environment,
    owned_document,
):
    store = sharing_environment["store"]

    store.grant_document_access(
        owned_document,
        "reader-001",
        "read",
    )

    response = client.delete(
        f"/documents/{owned_document}/share/reader-001"
    )

    assert response.status_code == 200
    assert response.json()["status"] == "revoked"

    assert store.get_document_permission(
        owned_document,
        "reader-001",
    ) is None


def test_repeated_share_does_not_change_existing_permission(
    sharing_environment,
    owned_document,
):
    first = client.post(
        f"/documents/{owned_document}/share",
        json={"email": "reader@example.com"},
    )

    second = client.post(
        f"/documents/{owned_document}/share",
        json={"email": "reader@example.com"},
    )

    assert first.status_code == 200
    assert second.status_code == 200
    assert second.json()["status"] == "already_shared"

    assert sharing_environment["store"].get_document_permission(
        owned_document,
        "reader-001",
    ) == "read"
def test_reader_cannot_become_owner_by_reuploading_same_document(
    sharing_environment,
    owned_document,
):
    store = sharing_environment["store"]

    # Give the reader read-only access.
    store.grant_document_access(
        document_hash=owned_document,
        user_id="reader-001",
        permission="read",
    )

    # Retrieve the existing document and its chunks.
    document = store.get_document(owned_document)

    # Simulate the reader uploading identical content.
    result = store.add_document(
        document_hash=owned_document,
        metadata=document["metadata"],
        chunks=document["chunks"],
        owner_id="reader-001",
    )

    # The document must remain a duplicate.
    assert result["duplicate"] is True

    # The reader must retain read-only permission.
    assert store.get_document_permission(
        document_hash=owned_document,
        user_id="reader-001",
    ) == "read"

    # The original owner must remain the owner.
    assert store.get_document_permission(
        document_hash=owned_document,
        user_id="owner-001",
    ) == "owner"


def test_owner_can_view_document_audit_history(
    sharing_environment,
    owned_document,
):
    store = sharing_environment["store"]

    store.record_audit_event(
        document_hash=owned_document,
        actor_user_id="owner-001",
        action="document.uploaded",
        details={"filename": "sharing-guide.txt"},
    )

    response = client.get(
        f"/documents/{owned_document}/audit"
    )

    assert response.status_code == 200

    payload = response.json()

    assert payload["status"] == "success"
    assert payload["document_hash"] == owned_document
    assert payload["total_returned"] >= 1

    assert any(
        event["action"] == "document.uploaded"
        for event in payload["events"]
    )


def test_admin_can_view_document_audit_history(
    sharing_environment,
    owned_document,
):
    sharing_environment["current_user"].update({
        "user_id": "admin-001",
        "email": "admin@example.com",
        "role": "admin",
    })

    response = client.get(
        f"/documents/{owned_document}/audit"
    )

    assert response.status_code == 200
    assert response.json()["status"] == "success"


def test_reader_cannot_view_document_audit_history(
    sharing_environment,
    owned_document,
):
    store = sharing_environment["store"]

    store.grant_document_access(
        owned_document,
        "reader-001",
        "read",
    )

    sharing_environment["current_user"].update({
        "user_id": "reader-001",
        "email": "reader@example.com",
        "role": "user",
    })

    response = client.get(
        f"/documents/{owned_document}/audit"
    )

    assert response.status_code == 403


def test_admin_can_view_audit_history_after_document_deletion(
    sharing_environment,
    owned_document,
):
    store = sharing_environment["store"]

    store.record_audit_event(
        document_hash=owned_document,
        actor_user_id="owner-001",
        action="document.uploaded",
        details={"filename": "sharing-guide.txt"},
    )

    deleted = store.delete_document(owned_document)

    assert deleted is not None
    assert store.get_document(owned_document) is None

    sharing_environment["current_user"].update({
        "user_id": "admin-001",
        "email": "admin@example.com",
        "role": "admin",
    })

    response = client.get(
        f"/documents/{owned_document}/audit"
    )

    assert response.status_code == 200

    events = response.json()["events"]

    assert any(
        event["action"] == "document.uploaded"
        for event in events
    )


def test_non_admin_cannot_view_deleted_document_audit_history(
    sharing_environment,
    owned_document,
):
    store = sharing_environment["store"]

    store.record_audit_event(
        document_hash=owned_document,
        actor_user_id="owner-001",
        action="document.uploaded",
    )

    store.delete_document(owned_document)

    response = client.get(
        f"/documents/{owned_document}/audit"
    )

    assert response.status_code == 404
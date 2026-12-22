
import pytest
from fastapi.testclient import TestClient

from app.main import app
from app.auth import dependencies
from app.auth.store import SQLiteUserStore
from app.auth.security import hash_password, create_access_token


@pytest.fixture
def auth_test_environment(tmp_path, monkeypatch):
    """Use an isolated database and real authentication dependencies."""

    store = SQLiteUserStore(tmp_path / "auth_test.db")
    store.initialize()

    monkeypatch.setattr(
        dependencies,
        "sqlite_user_store",
        store,
    )

    client = TestClient(app)

    return client, store


def create_test_user(
    store,
    user_id="security-user-001",
    email="security-user@example.com",
    role="user",
    is_active=True,
):
    user = store.create_user(
        user_id=user_id,
        email=email,
        password_hash=hash_password("TestPassword123!"),
        role=role,
    )

    if not is_active:
        store.set_active(user_id, False)

    return user


def test_missing_token_is_rejected(auth_test_environment):
    client, _ = auth_test_environment

    response = client.get("/auth/me")

    assert response.status_code == 401


def test_invalid_token_is_rejected(auth_test_environment):
    client, _ = auth_test_environment

    response = client.get(
        "/auth/me",
        headers={"Authorization": "Bearer invalid.token.value"},
    )

    assert response.status_code == 401


def test_valid_user_token_is_accepted(auth_test_environment):
    client, store = auth_test_environment

    create_test_user(store)

    token = create_access_token(
        subject="security-user-001",
        role="user",
    )

    response = client.get(
        "/auth/me",
        headers={"Authorization": f"Bearer {token}"},
    )

    assert response.status_code == 200
    assert response.json()["email"] == "security-user@example.com"
    assert response.json()["role"] == "user"


def test_inactive_user_is_rejected(auth_test_environment):
    client, store = auth_test_environment

    create_test_user(store, is_active=False)

    token = create_access_token(
        subject="security-user-001",
        role="user",
    )

    response = client.get(
        "/auth/me",
        headers={"Authorization": f"Bearer {token}"},
    )

    assert response.status_code == 401


def test_regular_user_cannot_access_admin_metrics(auth_test_environment):
    client, store = auth_test_environment

    create_test_user(store)

    token = create_access_token(
        subject="security-user-001",
        role="user",
    )

    response = client.get(
        "/metrics",
        headers={"Authorization": f"Bearer {token}"},
    )

    assert response.status_code == 403


def test_admin_can_access_metrics(auth_test_environment):
    client, store = auth_test_environment

    create_test_user(
        store,
        user_id="security-admin-001",
        email="security-admin@example.com",
        role="admin",
    )

    token = create_access_token(
        subject="security-admin-001",
        role="admin",
    )

    response = client.get(
        "/metrics",
        headers={"Authorization": f"Bearer {token}"},
    )

    assert response.status_code == 200
    assert "total_requests" in response.json()


def test_database_role_change_takes_effect_immediately(
    auth_test_environment,
):
    client, store = auth_test_environment

    create_test_user(
        store,
        user_id="security-admin-001",
        email="security-admin@example.com",
        role="admin",
    )

    token = create_access_token(
        subject="security-admin-001",
        role="admin",
    )

    headers = {"Authorization": f"Bearer {token}"}

    assert client.get("/metrics", headers=headers).status_code == 200

    store.update_role("security-admin-001", "user")

    response = client.get("/metrics", headers=headers)

    assert response.status_code == 403

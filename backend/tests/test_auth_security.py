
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
    # Keep another active administrator so the role-change
    # security test does not violate the last-admin safeguard.
    create_test_user(
        store,
        user_id="security-admin-002",
        email="security-admin-2@example.com",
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

# --------------------------------------------------
# ADMIN USER MANAGEMENT API TESTS
# --------------------------------------------------

def test_admin_can_create_and_list_users(auth_test_environment):
    client, store = auth_test_environment

    create_test_user(
        store,
        user_id="admin-api-001",
        email="admin-api@example.com",
        role="admin",
    )

    token = create_access_token(
        subject="admin-api-001",
        role="admin",
    )
    headers = {"Authorization": f"Bearer {token}"}

    response = client.post(
        "/admin/users",
        headers=headers,
        json={
            "email": "newuser@example.com",
            "password": "StrongTestPassword123!",
            "role": "user",
        },
    )

    assert response.status_code == 201
    assert response.json()["email"] == "newuser@example.com"
    assert response.json()["role"] == "user"
    assert "password_hash" not in response.json()

    response = client.get(
        "/admin/users",
        headers=headers,
    )

    assert response.status_code == 200
    assert len(response.json()) == 2


def test_admin_user_creation_rejects_duplicate_email(
    auth_test_environment,
):
    client, store = auth_test_environment

    create_test_user(
        store,
        user_id="admin-api-002",
        email="admin-api-2@example.com",
        role="admin",
    )

    create_test_user(
        store,
        user_id="existing-user-001",
        email="existing@example.com",
    )

    token = create_access_token(
        subject="admin-api-002",
        role="admin",
    )

    response = client.post(
        "/admin/users",
        headers={"Authorization": f"Bearer {token}"},
        json={
            "email": "EXISTING@example.com",
            "password": "StrongTestPassword123!",
            "role": "user",
        },
    )

    assert response.status_code == 409


def test_admin_can_update_user_role_and_status(
    auth_test_environment,
):
    client, store = auth_test_environment

    create_test_user(
        store,
        user_id="admin-api-003",
        email="admin-api-3@example.com",
        role="admin",
    )

    create_test_user(
        store,
        user_id="target-user-001",
        email="target@example.com",
    )

    token = create_access_token(
        subject="admin-api-003",
        role="admin",
    )
    headers = {"Authorization": f"Bearer {token}"}

    response = client.patch(
        "/admin/users/target-user-001/role",
        headers=headers,
        json={"role": "admin"},
    )

    assert response.status_code == 200
    assert response.json()["role"] == "admin"

    response = client.patch(
        "/admin/users/target-user-001/status",
        headers=headers,
        json={"is_active": False},
    )

    assert response.status_code == 200
    assert response.json()["is_active"] is False

    response = client.patch(
        "/admin/users/target-user-001/status",
        headers=headers,
        json={"is_active": True},
    )

    assert response.status_code == 200
    assert response.json()["is_active"] is True


def test_api_blocks_removal_of_last_active_admin(
    auth_test_environment,
):
    client, store = auth_test_environment

    create_test_user(
        store,
        user_id="last-admin-001",
        email="lastadmin@example.com",
        role="admin",
    )

    token = create_access_token(
        subject="last-admin-001",
        role="admin",
    )
    headers = {"Authorization": f"Bearer {token}"}

    response = client.patch(
        "/admin/users/last-admin-001/role",
        headers=headers,
        json={"role": "user"},
    )

    assert response.status_code == 409

    response = client.patch(
        "/admin/users/last-admin-001/status",
        headers=headers,
        json={"is_active": False},
    )

    assert response.status_code == 409


def test_regular_user_cannot_access_admin_user_endpoints(
    auth_test_environment,
):
    client, store = auth_test_environment

    create_test_user(
        store,
        user_id="regular-api-user",
        email="regular-api@example.com",
        role="user",
    )

    token = create_access_token(
        subject="regular-api-user",
        role="user",
    )
    headers = {"Authorization": f"Bearer {token}"}

    requests = [
        client.get("/admin/users", headers=headers),
        client.post(
            "/admin/users",
            headers=headers,
            json={
                "email": "blocked@example.com",
                "password": "StrongTestPassword123!",
                "role": "user",
            },
        ),
        client.patch(
            "/admin/users/regular-api-user/role",
            headers=headers,
            json={"role": "admin"},
        ),
        client.patch(
            "/admin/users/regular-api-user/status",
            headers=headers,
            json={"is_active": False},
        ),
    ]

    assert all(response.status_code == 403 for response in requests)


def test_unauthenticated_users_cannot_access_admin_user_endpoints(
    auth_test_environment,
):
    client, _ = auth_test_environment

    requests = [
        client.get("/admin/users"),
        client.post(
            "/admin/users",
            json={
                "email": "blocked@example.com",
                "password": "StrongTestPassword123!",
                "role": "user",
            },
        ),
        client.patch(
            "/admin/users/unknown/role",
            json={"role": "admin"},
        ),
        client.patch(
            "/admin/users/unknown/status",
            json={"is_active": False},
        ),
    ]

    assert all(response.status_code == 401 for response in requests)

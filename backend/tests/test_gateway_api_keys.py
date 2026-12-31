import sqlite3
from datetime import datetime, timedelta, timezone

import pytest
from fastapi import HTTPException
from fastapi.security import HTTPAuthorizationCredentials
from fastapi.testclient import TestClient
from app.main import app
from app.gateway import router as gateway_router

from app.gateway import authentication
from app.gateway.store import SQLiteGatewayStore


@pytest.fixture
def gateway_store(tmp_path, monkeypatch):
    store = SQLiteGatewayStore(
        tmp_path / "gateway_auth_test.db"
    )
    store.initialize()

    monkeypatch.setattr(
        authentication,
        "gateway_store",
        store,
    )

    return store


def bearer_credentials(token):
    return HTTPAuthorizationCredentials(
        scheme="Bearer",
        credentials=token,
    )


def create_test_team(store, **overrides):
    settings = {
        "name": "NexusAI Security Test Team",
        "rpm": 60,
        "budget_inr": 1000,
        "routing_policy": "balanced",
        "blocked_topics": [],
    }
    settings.update(overrides)

    return store.create_team(**settings)


def test_valid_api_key_is_authenticated(gateway_store):
    created = create_test_team(gateway_store)

    identity = authentication.get_gateway_identity(
        bearer_credentials(created["api_key"])
    )

    assert identity["auth_type"] == "api_key"
    assert identity["team_id"] == created["team"]["team_id"]
    assert identity["rpm_limit"] == 60
    assert identity["routing_policy"] == "balanced"


def test_invalid_api_key_is_rejected(gateway_store):
    credentials = bearer_credentials(
        "nxs_live_this_is_not_a_valid_key"
    )

    with pytest.raises(HTTPException) as exc:
        authentication.get_gateway_identity(credentials)

    assert exc.value.status_code == 401


def test_revoked_api_key_is_rejected(gateway_store):
    created = create_test_team(gateway_store)

    revoked = gateway_store.revoke_api_key(
        key_id=created["key"]["key_id"],
        team_id=created["team"]["team_id"],
    )

    assert revoked is True

    with pytest.raises(HTTPException) as exc:
        authentication.get_gateway_identity(
            bearer_credentials(created["api_key"])
        )

    assert exc.value.status_code == 401


def test_expired_api_key_is_rejected(gateway_store):
    created = gateway_store.create_team(
        name="NexusAI Expiry Test Team",
        expires_in_days=1,
    )

    expired_at = (
        datetime.now(timezone.utc) - timedelta(days=1)
    ).isoformat()

    with sqlite3.connect(
        str(gateway_store.database_path)
    ) as connection:
        connection.execute(
            """
            UPDATE gateway_api_keys
            SET expires_at = ?
            WHERE key_id = ?
            """,
            (expired_at, created["key"]["key_id"]),
        )

    with pytest.raises(HTTPException) as exc:
        authentication.get_gateway_identity(
            bearer_credentials(created["api_key"])
        )

    assert exc.value.status_code == 401


def test_inactive_team_api_key_is_rejected(gateway_store):
    created = create_test_team(gateway_store)

    with sqlite3.connect(
        str(gateway_store.database_path)
    ) as connection:
        connection.execute(
            """
            UPDATE gateway_teams
            SET is_active = 0
            WHERE team_id = ?
            """,
            (created["team"]["team_id"],),
        )

    with pytest.raises(HTTPException) as exc:
        authentication.get_gateway_identity(
            bearer_credentials(created["api_key"])
        )

    assert exc.value.status_code == 401


def test_existing_jwt_authentication_is_preserved(
    gateway_store,
    monkeypatch,
):
    expected_user = {
        "user_id": "jwt-test-user",
        "email": "jwt@example.test",
        "role": "user",
        "is_active": True,
    }

    monkeypatch.setattr(
        authentication,
        "get_current_user",
        lambda credentials: expected_user,
    )

    identity = authentication.get_gateway_identity(
        bearer_credentials("existing-jwt-token")
    )

    assert identity == expected_user


def test_missing_credentials_are_rejected(gateway_store):
    with pytest.raises(HTTPException) as exc:
        authentication.get_gateway_identity(None)

    assert exc.value.status_code == 401



def test_api_key_rpm_limit_returns_http_429(
    gateway_store,
    monkeypatch,
):
    created = create_test_team(
        gateway_store,
        rpm=1,
        budget_inr=0,
    )

    monkeypatch.setattr(
        gateway_router,
        "gateway_store",
        gateway_store,
    )

    monkeypatch.setattr(
        gateway_router,
        "sqlite_gateway_store",
        gateway_store,
    )

    async def fake_execute_with_failover(**kwargs):
        return {
            "model": "llama3.2:3b",
            "content": "NexusAI HTTP RPM test passed.",
            "provider": "ollama",
            "latency_ms": 10,
            "prompt_tokens": 10,
            "completion_tokens": 8,
            "total_tokens": 18,
            "fallback_used": False,
            "attempted_providers": ["ollama"],
        }

    monkeypatch.setattr(
        gateway_router,
        "execute_with_failover",
        fake_execute_with_failover,
    )

    headers = {
        "Authorization": f"Bearer {created['api_key']}",
        "Content-Type": "application/json",
    }

    payload = {
        "model": "ollama:llama3.2:3b",
        "messages": [
            {
                "role": "user",
                "content": "Verify the RPM limit.",
            }
        ],
        "stream": False,
    }

    with TestClient(app) as client:
        first_response = client.post(
            "/v1/chat/completions",
            headers=headers,
            json=payload,
        )

        second_response = client.post(
            "/v1/chat/completions",
            headers=headers,
            json=payload,
        )

    assert first_response.status_code == 200
    assert (
        first_response.json()["choices"][0]["message"]["content"]
        == "NexusAI HTTP RPM test passed."
    )

    assert second_response.status_code == 429
    assert second_response.headers.get("Retry-After") is not None

    error = second_response.json()["detail"]
    assert error["error"] == "rate_limit_exceeded"
    assert error["retry_after_seconds"] > 0


def test_team_cannot_revoke_another_teams_api_key(gateway_store):
    team_a = create_test_team(
        gateway_store,
        name="Team A",
    )
    team_b = create_test_team(
        gateway_store,
        name="Team B",
    )

    revoked = gateway_store.revoke_api_key(
        key_id=team_a["key"]["key_id"],
        team_id=team_b["team"]["team_id"],
    )

    assert revoked is False

    # Verify Team A's API key remains valid.
    identity = authentication.get_gateway_identity(
        bearer_credentials(team_a["api_key"])
    )

    assert identity["team_id"] == team_a["team"]["team_id"]


def test_team_can_only_list_its_own_api_keys(gateway_store):
    team_a = create_test_team(
        gateway_store,
        name="Team A",
    )
    team_b = create_test_team(
        gateway_store,
        name="Team B",
    )

    team_a_keys = gateway_store.list_api_keys(
        team_a["team"]["team_id"]
    )
    team_b_keys = gateway_store.list_api_keys(
        team_b["team"]["team_id"]
    )

    team_a_key_ids = {
        item["key_id"] for item in team_a_keys
    }
    team_b_key_ids = {
        item["key_id"] for item in team_b_keys
    }

    assert team_a["key"]["key_id"] in team_a_key_ids
    assert team_b["key"]["key_id"] in team_b_key_ids

    assert team_a_key_ids.isdisjoint(team_b_key_ids)

    # Verify that API-key secrets and hashes are not exposed.
    for item in team_a_keys + team_b_keys:
        assert "api_key" not in item
        assert "key_hash" not in item

from decimal import Decimal

import pytest
from fastapi.testclient import TestClient

from app.main import app
from app.gateway import router as gateway_router
from app.gateway.authentication import get_gateway_identity
from app.gateway.pricing import ModelPricing
from app.gateway.providers import GatewayProviderError
from app.gateway.store import SQLiteGatewayStore


def make_test_environment(tmp_path, monkeypatch, budget_inr=100000):
    store = SQLiteGatewayStore(
        tmp_path / "gateway_budget_test.db"
    )
    store.initialize()

    created = store.create_team(
        name="NexusAI Budget Test Team",
        rpm=60,
        budget_inr=budget_inr,
        routing_policy="balanced",
        blocked_topics=[],
    )

    team_id = created["team"]["team_id"]

    identity = {
        "auth_type": "api_key",
        "team_id": team_id,
        "rpm_limit": 60,
        "budget_inr": budget_inr,
        "routing_policy": "balanced",
    }

    monkeypatch.setattr(
        gateway_router,
        "gateway_store",
        store,
    )

    # Keep both router references pointed at the isolated test database.
    monkeypatch.setattr(
        gateway_router,
        "sqlite_gateway_store",
        store,
    )

    monkeypatch.setenv(
        "NEXUSAI_OPENAI_DEFAULT_MODEL",
        "gpt-4.1-mini",
    )
    monkeypatch.setenv(
        "NEXUSAI_GEMINI_DEFAULT_MODEL",
        "gemini-2.5-flash",
    )

    pricing = {
        "ollama:llama3.2:3b": ModelPricing(
            Decimal("1000000"),
            Decimal("1000000"),
        ),
        "openai:gpt-4.1-mini": ModelPricing(
            Decimal("1000000"),
            Decimal("1000000"),
        ),
        "gemini:gemini-2.5-flash": ModelPricing(
            Decimal("1000000"),
            Decimal("1000000"),
        ),
    }

    monkeypatch.setattr(
        gateway_router,
        "load_pricing_registry",
        lambda: pricing,
    )

    monkeypatch.setitem(
        app.dependency_overrides,
        get_gateway_identity,
        lambda: identity,
    )

    return store, team_id, pricing


def make_provider_result(
    provider="ollama",
    model="llama3.2:3b",
    fallback_used=False,
):
    return {
        "provider": provider,
        "model": model,
        "content": "NexusAI budget integration test passed.",
        "latency_ms": 10,
        "prompt_tokens": 10,
        "completion_tokens": 8,
        "total_tokens": 18,
        "fallback_used": fallback_used,
        "attempted_providers": [provider],
    }


def send_request():
    payload = {
        "model": "ollama:llama3.2:3b",
        "messages": [
            {
                "role": "user",
                "content": "Test NexusAI budget enforcement.",
            }
        ],
        "stream": False,
        "max_tokens": 1024,
    }

    with TestClient(app) as client:
        return client.post(
            "/v1/chat/completions",
            json=payload,
        )


def test_budgeted_request_settles_actual_usage(
    tmp_path,
    monkeypatch,
):
    store, team_id, _ = make_test_environment(
        tmp_path,
        monkeypatch,
    )

    async def fake_execute_with_failover(**kwargs):
        return make_provider_result()

    monkeypatch.setattr(
        gateway_router,
        "execute_with_failover",
        fake_execute_with_failover,
    )

    response = send_request()

    assert response.status_code == 200

    body = response.json()

    assert body["usage"]["prompt_tokens"] == 10
    assert body["usage"]["completion_tokens"] == 8
    assert Decimal(body["nexusai"]["cost_inr"]) == Decimal("18")

    summary = store.get_team_budget_summary(team_id)

    assert Decimal(summary["spent_inr"]) == Decimal("18")
    assert Decimal(summary["reserved_inr"]) == Decimal("0")


def test_insufficient_budget_rejects_before_provider_call(
    tmp_path,
    monkeypatch,
):
    store, team_id, _ = make_test_environment(
        tmp_path,
        monkeypatch,
        budget_inr=0.01,
    )

    calls = {"count": 0}

    async def fake_execute_with_failover(**kwargs):
        calls["count"] += 1
        return make_provider_result()

    monkeypatch.setattr(
        gateway_router,
        "execute_with_failover",
        fake_execute_with_failover,
    )

    response = send_request()

    assert response.status_code == 402
    assert response.json()["detail"]["error"] == "budget_exceeded"
    assert calls["count"] == 0

    summary = store.get_team_budget_summary(team_id)
    assert Decimal(summary["spent_inr"]) == Decimal("0")


def test_missing_fallback_pricing_rejects_before_provider_call(
    tmp_path,
    monkeypatch,
):
    store, team_id, pricing = make_test_environment(
        tmp_path,
        monkeypatch,
    )

    primary_only_pricing = {
        "ollama:llama3.2:3b": pricing["ollama:llama3.2:3b"]
    }

    monkeypatch.setattr(
        gateway_router,
        "load_pricing_registry",
        lambda: primary_only_pricing,
    )

    calls = {"count": 0}

    async def fake_execute_with_failover(**kwargs):
        calls["count"] += 1
        return make_provider_result()

    monkeypatch.setattr(
        gateway_router,
        "execute_with_failover",
        fake_execute_with_failover,
    )

    response = send_request()

    assert response.status_code == 503
    assert (
        response.json()["detail"]["error"]
        == "pricing_configuration_error"
    )
    assert calls["count"] == 0

    summary = store.get_team_budget_summary(team_id)
    assert Decimal(summary["reserved_inr"]) == Decimal("0")


def test_provider_failure_releases_budget_reservation(
    tmp_path,
    monkeypatch,
):
    store, team_id, _ = make_test_environment(
        tmp_path,
        monkeypatch,
    )

    async def fake_execute_with_failover(**kwargs):
        raise GatewayProviderError(
            "Simulated provider outage.",
            "ollama",
            503,
            retryable=True,
        )

    monkeypatch.setattr(
        gateway_router,
        "execute_with_failover",
        fake_execute_with_failover,
    )

    response = send_request()

    assert response.status_code == 503

    summary = store.get_team_budget_summary(team_id)

    assert Decimal(summary["spent_inr"]) == Decimal("0")
    assert Decimal(summary["reserved_inr"]) == Decimal("0")


def test_missing_provider_usage_retains_reservation(
    tmp_path,
    monkeypatch,
):
    store, team_id, _ = make_test_environment(
        tmp_path,
        monkeypatch,
    )

    async def fake_execute_with_failover(**kwargs):
        result = make_provider_result()
        result.pop("prompt_tokens")
        result.pop("completion_tokens")
        result.pop("total_tokens")
        return result

    monkeypatch.setattr(
        gateway_router,
        "execute_with_failover",
        fake_execute_with_failover,
    )

    response = send_request()

    assert response.status_code == 502
    assert response.json()["detail"]["error"] == "usage_unavailable"

    summary = store.get_team_budget_summary(team_id)

    assert Decimal(summary["spent_inr"]) == Decimal("0")
    assert Decimal(summary["reserved_inr"]) > Decimal("0")


def test_fallback_success_records_actual_provider_cost(
    tmp_path,
    monkeypatch,
):
    store, team_id, _ = make_test_environment(
        tmp_path,
        monkeypatch,
    )

    async def fake_execute_with_failover(**kwargs):
        return make_provider_result(
            provider="openai",
            model="gpt-4.1-mini",
            fallback_used=True,
        )

    monkeypatch.setattr(
        gateway_router,
        "execute_with_failover",
        fake_execute_with_failover,
    )

    response = send_request()

    assert response.status_code == 200

    body = response.json()

    assert body["nexusai"]["provider"] == "openai"
    assert body["nexusai"]["fallback_used"] is True
    assert Decimal(body["nexusai"]["cost_inr"]) == Decimal("18")

    summary = store.get_team_budget_summary(team_id)

    assert Decimal(summary["spent_inr"]) == Decimal("18")
    assert Decimal(summary["reserved_inr"]) == Decimal("0")

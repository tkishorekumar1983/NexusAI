import pytest
from fastapi.testclient import TestClient

from app.main import app
from app.gateway.authentication import get_gateway_identity
from app.gateway import router as gateway_router
from app.gateway.pricing import ModelPricing
from app.gateway.routing import provider_performance_tracker


CANDIDATES = [
    ("ollama", "llama3.2:3b"),
    ("openai", "gpt-4.1-mini"),
    ("gemini", "gemini-2.5-flash"),
]

PRICING = {
    "ollama:llama3.2:3b": ModelPricing(0.1, 0.1),
    "openai:gpt-4.1-mini": ModelPricing(100, 200),
    "gemini:gemini-2.5-flash": ModelPricing(50, 50),
}


@pytest.fixture
def routing_api(monkeypatch):
    identity = {
        "user_id": "routing-api-test-user",
        "email": "routing-api@example.test",
        "auth_type": "api_key",
        "team_id": "routing-api-test-team",
        "routing_policy": "balanced",
        "rpm_limit": 100,
        "budget_inr": 0,
    }

    monkeypatch.setitem(
        app.dependency_overrides,
        get_gateway_identity,
        lambda: identity,
    )

    monkeypatch.setattr(
        gateway_router.sqlite_gateway_store,
        "consume_request_slot",
        lambda **kwargs: (True, 0),
    )

    monkeypatch.setattr(
        gateway_router,
        "resolve_provider",
        lambda model: ("ollama", "llama3.2:3b"),
    )

    monkeypatch.setattr(
        gateway_router,
        "build_provider_candidates",
        lambda primary_provider, primary_model: list(CANDIDATES),
    )

    monkeypatch.setattr(
        gateway_router,
        "load_pricing_registry",
        lambda: PRICING,
    )

    provider_performance_tracker.reset()

    captured = {}

    async def fake_execute_with_failover(**kwargs):
        captured["candidates"] = list(kwargs["candidates"])

        provider, model = kwargs["candidates"][0]

        return {
            "model": model,
            "content": "NexusAI routing API test passed.",
            "provider": provider,
            "latency_ms": 25,
            "prompt_tokens": 10,
            "completion_tokens": 8,
            "total_tokens": 18,
            "fallback_used": False,
            "attempted_providers": [provider],
        }

    monkeypatch.setattr(
        gateway_router,
        "execute_with_failover",
        fake_execute_with_failover,
    )

    yield captured

    provider_performance_tracker.reset()


def post_completion(policy, monkeypatch):
    identity = {
        "user_id": "routing-api-test-user",
        "email": "routing-api@example.test",
        "auth_type": "api_key",
        "team_id": "routing-api-test-team",
        "routing_policy": policy,
        "rpm_limit": 100,
        "budget_inr": 0,
    }

    app.dependency_overrides[get_gateway_identity] = lambda: identity

    payload = {
        "model": "auto",
        "messages": [
            {
                "role": "user",
                "content": "Test NexusAI provider routing.",
            }
        ],
        "stream": False,
    }

    with TestClient(app) as client:
        return client.post(
            "/v1/chat/completions",
            json=payload,
        )


@pytest.mark.parametrize(
    ("policy", "expected_provider"),
    [
        ("balanced", "ollama"),
        ("cheapest", "ollama"),
        ("fastest", "openai"),
        ("quality", "openai"),
    ],
)
def test_routing_policy_controls_api_provider_order(
    routing_api,
    monkeypatch,
    policy,
    expected_provider,
):
    if policy == "fastest":
        provider_performance_tracker.record("ollama", 500)
        provider_performance_tracker.record("openai", 100)
        provider_performance_tracker.record("gemini", 200)

    if policy == "quality":
        monkeypatch.setenv(
            "NEXUSAI_PROVIDER_QUALITY_SCORES",
            '{"ollama": 60, "openai": 95, "gemini": 85}',
        )

    response = post_completion(policy, monkeypatch)

    assert response.status_code == 200
    assert response.json()["nexusai"]["provider"] == expected_provider
    assert routing_api["candidates"][0][0] == expected_provider
    assert response.json()["choices"][0]["message"]["content"] == (
        "NexusAI routing API test passed."
    )


def test_quality_policy_without_scores_returns_http_503(
    routing_api,
    monkeypatch,
):
    monkeypatch.delenv(
        "NEXUSAI_PROVIDER_QUALITY_SCORES",
        raising=False,
    )

    response = post_completion("quality", monkeypatch)

    assert response.status_code == 503
    assert response.json()["detail"]["error"] == (
        "routing_configuration_error"
    )


def test_api_returns_fallback_provider_metadata(
    routing_api,
    monkeypatch,
):
    async def fake_fallback_execution(**kwargs):
        routing_api["candidates"] = list(kwargs["candidates"])

        return {
            "model": "gemini-2.5-flash",
            "content": "Fallback provider succeeded.",
            "provider": "gemini",
            "latency_ms": 40,
            "prompt_tokens": 12,
            "completion_tokens": 9,
            "total_tokens": 21,
            "fallback_used": True,
            "attempted_providers": ["ollama", "gemini"],
        }

    monkeypatch.setattr(
        gateway_router,
        "execute_with_failover",
        fake_fallback_execution,
    )

    response = post_completion("balanced", monkeypatch)

    assert response.status_code == 200

    data = response.json()

    assert data["nexusai"]["provider"] == "gemini"
    assert data["nexusai"]["fallback_used"] is True
    assert data["nexusai"]["attempted_providers"] == [
        "ollama",
        "gemini",
    ]


def test_jwt_identity_keeps_balanced_routing(
    routing_api,
    monkeypatch,
):
    identity = {
        "user_id": "jwt-routing-user",
        "email": "jwt-routing@example.test",
        "auth_type": "jwt",
        "routing_policy": "quality",
    }

    app.dependency_overrides[get_gateway_identity] = lambda: identity

    response = post_completion("balanced", monkeypatch)

    assert response.status_code == 200
    assert routing_api["candidates"] == CANDIDATES
    assert response.json()["nexusai"]["provider"] == "ollama"
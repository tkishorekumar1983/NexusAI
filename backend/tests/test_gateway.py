import asyncio

import pytest
from fastapi.testclient import TestClient

from app.main import app
from app.gateway.providers import GatewayProviderError, PROVIDERS
from app.gateway.resilience import CircuitBreaker, provider_circuit_breaker
from app.gateway.router import (
    build_provider_candidates,
    execute_provider,
    execute_with_failover,
    resolve_provider,
)


client = TestClient(app)


def mocked_result(provider="ollama", model="llama3.2:3b"):
    return {
        "provider": provider,
        "model": model,
        "content": "NexusAI gateway test response.",
        "latency_ms": 100.0,
        "prompt_tokens": 10,
        "completion_tokens": 8,
        "total_tokens": 18,
    }


def test_resolve_explicit_provider_model():
    provider, model = resolve_provider("ollama:llama3.2:3b")

    assert provider == "ollama"
    assert model == "llama3.2:3b"


def test_resolve_auto_uses_configured_default(monkeypatch):
    monkeypatch.setenv("NEXUSAI_DEFAULT_PROVIDER", "ollama")

    provider, model = resolve_provider("auto")

    assert provider == "ollama"
    assert model


def test_resolve_rejects_unsupported_provider():
    with pytest.raises(Exception) as exc_info:
        resolve_provider("unsupported:test-model")

    assert getattr(exc_info.value, "status_code", None) == 400


def test_resolve_rejects_model_without_provider():
    with pytest.raises(Exception) as exc_info:
        resolve_provider("llama3.2:3b")

    assert getattr(exc_info.value, "status_code", None) == 400


def test_build_provider_candidates_puts_primary_first():
    candidates = build_provider_candidates(
        "ollama",
        "llama3.2:3b",
    )

    assert candidates[0] == ("ollama", "llama3.2:3b")
    assert len(candidates) == 3

    providers = [provider for provider, model in candidates]

    assert providers == ["ollama", "openai", "gemini"]


def test_execute_provider_retries_then_succeeds(monkeypatch):
    calls = {"count": 0}

    async def flaky_generate(**kwargs):
        calls["count"] += 1

        if calls["count"] < 3:
            raise GatewayProviderError(
                "Temporary provider failure",
                "ollama",
                503,
                retryable=True,
            )

        return mocked_result()

    monkeypatch.setattr(
        PROVIDERS["ollama"],
        "generate",
        flaky_generate,
    )

    provider_circuit_breaker.reset("ollama")

    try:
        result = asyncio.run(
            execute_provider(
                provider_name="ollama",
                model="llama3.2:3b",
                messages=[
                    {"role": "user", "content": "Test NexusAI"}
                ],
                max_tokens=100,
                temperature=None,
            )
        )

        assert calls["count"] == 3
        assert result["provider"] == "ollama"
        assert result["content"] == "NexusAI gateway test response."

    finally:
        provider_circuit_breaker.reset("ollama")


def test_execute_with_failover_switches_provider(monkeypatch):
    calls = {
        "ollama": 0,
        "openai": 0,
    }

    async def failed_ollama(**kwargs):
        calls["ollama"] += 1

        raise GatewayProviderError(
            "Simulated Ollama outage",
            "ollama",
            503,
            retryable=True,
        )

    async def successful_openai(**kwargs):
        calls["openai"] += 1
        return mocked_result(
            provider="openai",
            model="gpt-4.1-mini",
        )

    monkeypatch.setattr(
        PROVIDERS["ollama"],
        "generate",
        failed_ollama,
    )

    monkeypatch.setattr(
        PROVIDERS["openai"],
        "generate",
        successful_openai,
    )

    provider_circuit_breaker.reset()

    try:
        result = asyncio.run(
            execute_with_failover(
                candidates=[
                    ("ollama", "llama3.2:3b"),
                    ("openai", "gpt-4.1-mini"),
                ],
                messages=[
                    {"role": "user", "content": "Test failover"}
                ],
                max_tokens=100,
                temperature=None,
            )
        )

        assert result["provider"] == "openai"
        assert result["fallback_used"] is True
        assert result["attempted_providers"] == [
            "ollama",
            "openai",
        ]
        assert calls["ollama"] == 3
        assert calls["openai"] == 1

    finally:
        provider_circuit_breaker.reset()


def test_circuit_breaker_opens_after_threshold():
    breaker = CircuitBreaker(
        failure_threshold=3,
        recovery_seconds=30,
    )

    assert breaker.is_available("ollama") is True

    breaker.record_failure("ollama")
    breaker.record_failure("ollama")

    assert breaker.is_available("ollama") is True

    breaker.record_failure("ollama")

    state = breaker.get_state("ollama")

    assert state["failures"] == 3
    assert state["is_open"] is True
    assert breaker.is_available("ollama") is False

    breaker.record_success("ollama")

    assert breaker.is_available("ollama") is True
    assert breaker.get_state("ollama")["failures"] == 0


def test_gateway_http_success(monkeypatch):
    async def successful_ollama(**kwargs):
        return mocked_result()

    monkeypatch.setattr(
        PROVIDERS["ollama"],
        "generate",
        successful_ollama,
    )

    provider_circuit_breaker.reset()

    try:
        response = client.post(
            "/v1/chat/completions",
            json={
                "model": "ollama:llama3.2:3b",
                "messages": [
                    {
                        "role": "user",
                        "content": "Test NexusAI gateway",
                    }
                ],
                "max_tokens": 100,
                "stream": False,
            },
        )

        assert response.status_code == 200

        data = response.json()

        assert data["object"] == "chat.completion"
        assert data["choices"][0]["message"]["role"] == "assistant"
        assert data["choices"][0]["message"]["content"] == (
            "NexusAI gateway test response."
        )
        assert data["nexusai"]["provider"] == "ollama"
        assert data["nexusai"]["fallback_used"] is False

    finally:
        provider_circuit_breaker.reset()


def test_gateway_http_failover(monkeypatch):
    calls = {
        "ollama": 0,
        "openai": 0,
    }

    async def failed_ollama(**kwargs):
        calls["ollama"] += 1

        raise GatewayProviderError(
            "Simulated Ollama outage",
            "ollama",
            503,
            retryable=True,
        )

    async def successful_openai(**kwargs):
        calls["openai"] += 1

        return mocked_result(
            provider="openai",
            model="gpt-4.1-mini",
        )

    monkeypatch.setattr(
        PROVIDERS["ollama"],
        "generate",
        failed_ollama,
    )

    monkeypatch.setattr(
        PROVIDERS["openai"],
        "generate",
        successful_openai,
    )

    provider_circuit_breaker.reset()

    try:
        response = client.post(
            "/v1/chat/completions",
            json={
                "model": "ollama:llama3.2:3b",
                "messages": [
                    {
                        "role": "user",
                        "content": "Verify HTTP failover",
                    }
                ],
                "max_tokens": 100,
                "stream": False,
            },
        )

        assert response.status_code == 200

        data = response.json()

        assert data["nexusai"]["provider"] == "openai"
        assert data["nexusai"]["fallback_used"] is True
        assert data["nexusai"]["attempted_providers"] == [
            "ollama",
            "openai",
        ]

        assert calls["ollama"] == 3
        assert calls["openai"] == 1

    finally:
        provider_circuit_breaker.reset()


def test_gateway_rejects_unsupported_provider():
    response = client.post(
        "/v1/chat/completions",
        json={
            "model": "unsupported:test-model",
            "messages": [
                {
                    "role": "user",
                    "content": "Test",
                }
            ],
        },
    )

    assert response.status_code == 400


def test_gateway_rejects_invalid_request():
    response = client.post(
        "/v1/chat/completions",
        json={
            "model": "ollama:llama3.2:3b",
            "messages": [],
        },
    )

    assert response.status_code == 422


def test_gateway_streams_server_sent_events(monkeypatch):
    async def fake_stream(**kwargs):
        yield {
            "response": "NexusAI streaming works.",
            "done": False,
        }
        yield {
            "response": "",
            "done": True,
            "prompt_eval_count": 10,
            "eval_count": 5,
        }

    monkeypatch.setattr(
        PROVIDERS["ollama"],
        "generate_stream",
        fake_stream,
    )

    response = client.post(
        "/v1/chat/completions",
        json={
            "model": "ollama:llama3.2:3b",
            "messages": [
                {
                    "role": "user",
                    "content": "Test streaming",
                }
            ],
            "stream": True,
        },
    )

    assert response.status_code == 200
    assert "text/event-stream" in response.headers["content-type"]
    assert "NexusAI streaming works." in response.text
    assert "chat.completion.chunk" in response.text
    assert "data: [DONE]" in response.text

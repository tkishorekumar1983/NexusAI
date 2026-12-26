import asyncio

import pytest

from app.gateway import router as gateway_router
from app.gateway.providers import GatewayProviderError
from app.gateway.resilience import CircuitBreaker


class FakeProvider:
    def __init__(self, outcomes):
        self.outcomes = list(outcomes)
        self.calls = 0

    async def generate(self, **kwargs):
        self.calls += 1

        outcome = self.outcomes.pop(0)

        if isinstance(outcome, Exception):
            raise outcome

        return outcome


def success_result(provider, model):
    return {
        "provider": provider,
        "model": model,
        "content": "Resilience test succeeded.",
        "latency_ms": 20,
        "prompt_tokens": 10,
        "completion_tokens": 8,
        "total_tokens": 18,
    }


def test_circuit_opens_after_failure_threshold():
    breaker = CircuitBreaker(
        failure_threshold=3,
        recovery_seconds=30,
    )

    breaker.record_failure("openai")
    breaker.record_failure("openai")

    assert breaker.is_available("openai") is True

    breaker.record_failure("openai")

    assert breaker.is_available("openai") is False
    assert breaker.get_state("openai")["is_open"] is True
    assert breaker.get_state("openai")["failures"] == 3


def test_circuit_success_resets_failure_count():
    breaker = CircuitBreaker(failure_threshold=3)

    breaker.record_failure("openai")
    breaker.record_failure("openai")
    breaker.record_success("openai")

    state = breaker.get_state("openai")

    assert state["failures"] == 0
    assert state["is_open"] is False
    assert breaker.is_available("openai") is True


def test_circuit_recovers_after_recovery_interval(monkeypatch):
    current_time = [100.0]

    monkeypatch.setattr(
        "app.gateway.resilience.time.monotonic",
        lambda: current_time[0],
    )

    breaker = CircuitBreaker(
        failure_threshold=1,
        recovery_seconds=30,
    )

    breaker.record_failure("openai")

    assert breaker.is_available("openai") is False

    current_time[0] = 131.0

    assert breaker.is_available("openai") is True


def test_circuit_reset_clears_provider_state():
    breaker = CircuitBreaker(failure_threshold=1)

    breaker.record_failure("openai")
    breaker.record_failure("gemini")

    breaker.reset("openai")

    assert breaker.is_available("openai") is True
    assert breaker.is_available("gemini") is False


def test_execute_provider_retries_transient_failure(
    monkeypatch,
):
    provider = FakeProvider([
        GatewayProviderError(
            "Temporary rate limit.",
            "openai",
            429,
            retryable=True,
        ),
        success_result("openai", "gpt-4.1-mini"),
    ])

    breaker = CircuitBreaker()

    monkeypatch.setitem(
        gateway_router.PROVIDERS,
        "openai",
        provider,
    )
    monkeypatch.setattr(
        gateway_router,
        "provider_circuit_breaker",
        breaker,
    )
    monkeypatch.setattr(
        gateway_router,
        "RETRY_ATTEMPTS",
        2,
    )
    monkeypatch.setattr(
        gateway_router,
        "INITIAL_BACKOFF_SECONDS",
        0,
    )

    result = asyncio.run(
        gateway_router.execute_provider(
            provider_name="openai",
            model="gpt-4.1-mini",
            messages=[{"role": "user", "content": "Test"}],
            max_tokens=100,
            temperature=None,
        )
    )

    assert provider.calls == 2
    assert result["provider"] == "openai"
    assert breaker.get_state("openai")["failures"] == 0


def test_execute_provider_does_not_retry_non_retryable_failure(
    monkeypatch,
):
    provider = FakeProvider([
        GatewayProviderError(
            "Authentication rejected.",
            "openai",
            401,
            retryable=False,
            failover=False,
        ),
    ])

    breaker = CircuitBreaker()

    monkeypatch.setitem(
        gateway_router.PROVIDERS,
        "openai",
        provider,
    )
    monkeypatch.setattr(
        gateway_router,
        "provider_circuit_breaker",
        breaker,
    )
    monkeypatch.setattr(
        gateway_router,
        "RETRY_ATTEMPTS",
        3,
    )

    with pytest.raises(GatewayProviderError) as exc:
        asyncio.run(
            gateway_router.execute_provider(
                provider_name="openai",
                model="gpt-4.1-mini",
                messages=[{"role": "user", "content": "Test"}],
                max_tokens=100,
                temperature=None,
            )
        )

    assert exc.value.status_code == 401
    assert provider.calls == 1
    assert breaker.get_state("openai")["failures"] == 0


def test_execute_provider_opens_circuit_after_exhausted_retries(
    monkeypatch,
):
    provider = FakeProvider([
        GatewayProviderError(
            "Provider unavailable.",
            "openai",
            503,
            retryable=True,
        ),
    ])

    breaker = CircuitBreaker(failure_threshold=1)

    monkeypatch.setitem(
        gateway_router.PROVIDERS,
        "openai",
        provider,
    )
    monkeypatch.setattr(
        gateway_router,
        "provider_circuit_breaker",
        breaker,
    )
    monkeypatch.setattr(
        gateway_router,
        "RETRY_ATTEMPTS",
        1,
    )

    with pytest.raises(GatewayProviderError):
        asyncio.run(
            gateway_router.execute_provider(
                provider_name="openai",
                model="gpt-4.1-mini",
                messages=[{"role": "user", "content": "Test"}],
                max_tokens=100,
                temperature=None,
            )
        )

    assert provider.calls == 1
    assert breaker.is_available("openai") is False


def test_execute_with_failover_uses_next_provider(
    monkeypatch,
):
    openai = FakeProvider([
        GatewayProviderError(
            "OpenAI temporarily unavailable.",
            "openai",
            503,
            retryable=True,
        ),
    ])

    gemini = FakeProvider([
        success_result("gemini", "gemini-2.5-flash"),
    ])

    breaker = CircuitBreaker()

    monkeypatch.setitem(
        gateway_router.PROVIDERS,
        "openai",
        openai,
    )
    monkeypatch.setitem(
        gateway_router.PROVIDERS,
        "gemini",
        gemini,
    )
    monkeypatch.setattr(
        gateway_router,
        "provider_circuit_breaker",
        breaker,
    )
    monkeypatch.setattr(
        gateway_router,
        "RETRY_ATTEMPTS",
        1,
    )

    result = asyncio.run(
        gateway_router.execute_with_failover(
            candidates=[
                ("openai", "gpt-4.1-mini"),
                ("gemini", "gemini-2.5-flash"),
            ],
            messages=[{"role": "user", "content": "Test"}],
            max_tokens=100,
            temperature=None,
        )
    )

    assert openai.calls == 1
    assert gemini.calls == 1
    assert result["provider"] == "gemini"
    assert result["fallback_used"] is True
    assert result["attempted_providers"] == [
        "openai",
        "gemini",
    ]


def test_execute_with_failover_skips_open_circuit(
    monkeypatch,
):
    openai = FakeProvider([
        success_result("openai", "gpt-4.1-mini"),
    ])

    gemini = FakeProvider([
        success_result("gemini", "gemini-2.5-flash"),
    ])

    breaker = CircuitBreaker(failure_threshold=1)
    breaker.record_failure("openai")

    monkeypatch.setitem(
        gateway_router.PROVIDERS,
        "openai",
        openai,
    )
    monkeypatch.setitem(
        gateway_router.PROVIDERS,
        "gemini",
        gemini,
    )
    monkeypatch.setattr(
        gateway_router,
        "provider_circuit_breaker",
        breaker,
    )
    monkeypatch.setattr(
        gateway_router,
        "RETRY_ATTEMPTS",
        1,
    )

    result = asyncio.run(
        gateway_router.execute_with_failover(
            candidates=[
                ("openai", "gpt-4.1-mini"),
                ("gemini", "gemini-2.5-flash"),
            ],
            messages=[{"role": "user", "content": "Test"}],
            max_tokens=100,
            temperature=None,
        )
    )

    assert openai.calls == 0
    assert gemini.calls == 1
    assert result["provider"] == "gemini"
    assert result["fallback_used"] is True
    assert result["attempted_providers"] == ["gemini"]

def test_half_open_allows_only_one_recovery_probe(monkeypatch):
    from concurrent.futures import ThreadPoolExecutor

    current_time = [100.0]

    monkeypatch.setattr(
        "app.gateway.resilience.time.monotonic",
        lambda: current_time[0],
    )

    breaker = CircuitBreaker(
        failure_threshold=1,
        recovery_seconds=30,
    )

    breaker.record_failure("openai")

    assert breaker.is_available("openai") is False

    current_time[0] = 131.0

    with ThreadPoolExecutor(max_workers=20) as executor:
        results = list(
            executor.map(
                lambda _: breaker.is_available("openai"),
                range(20),
            )
        )

    assert sum(results) == 1
    assert breaker.get_state("openai")["probe_in_flight"] is True


def test_successful_half_open_probe_closes_circuit(monkeypatch):
    current_time = [100.0]

    monkeypatch.setattr(
        "app.gateway.resilience.time.monotonic",
        lambda: current_time[0],
    )

    breaker = CircuitBreaker(
        failure_threshold=1,
        recovery_seconds=30,
    )

    breaker.record_failure("openai")
    current_time[0] = 131.0

    assert breaker.is_available("openai") is True

    breaker.record_success("openai")

    state = breaker.get_state("openai")

    assert state["state"] == "closed"
    assert state["failures"] == 0
    assert breaker.is_available("openai") is True


def test_failed_half_open_probe_reopens_circuit(monkeypatch):
    current_time = [100.0]

    monkeypatch.setattr(
        "app.gateway.resilience.time.monotonic",
        lambda: current_time[0],
    )

    breaker = CircuitBreaker(
        failure_threshold=1,
        recovery_seconds=30,
    )

    breaker.record_failure("openai")
    current_time[0] = 131.0

    assert breaker.is_available("openai") is True

    breaker.record_failure("openai")

    state = breaker.get_state("openai")

    assert state["state"] == "open"
    assert state["is_open"] is True
    assert state["probe_in_flight"] is False
    assert breaker.is_available("openai") is False


def test_non_retryable_error_releases_half_open_probe(
    monkeypatch,
):
    current_time = [100.0]

    monkeypatch.setattr(
        "app.gateway.resilience.time.monotonic",
        lambda: current_time[0],
    )

    breaker = CircuitBreaker(
        failure_threshold=1,
        recovery_seconds=30,
    )

    breaker.record_failure("openai")
    current_time[0] = 131.0

    assert breaker.is_available("openai") is True

    provider = FakeProvider([
        GatewayProviderError(
            "Authentication rejected.",
            "openai",
            401,
            retryable=False,
            failover=False,
        ),
    ])

    monkeypatch.setitem(
        gateway_router.PROVIDERS,
        "openai",
        provider,
    )
    monkeypatch.setattr(
        gateway_router,
        "provider_circuit_breaker",
        breaker,
    )
    monkeypatch.setattr(
        gateway_router,
        "RETRY_ATTEMPTS",
        1,
    )

    with pytest.raises(GatewayProviderError):
        asyncio.run(
            gateway_router.execute_provider(
                provider_name="openai",
                model="gpt-4.1-mini",
                messages=[{"role": "user", "content": "Test"}],
                max_tokens=100,
                temperature=None,
            )
        )

    state = breaker.get_state("openai")

    assert provider.calls == 1
    assert state["state"] == "closed"
    assert state["probe_in_flight"] is False
    assert breaker.is_available("openai") is True


def test_unexpected_exception_releases_half_open_probe(monkeypatch):
    current_time = [100.0]

    monkeypatch.setattr(
        "app.gateway.resilience.time.monotonic",
        lambda: current_time[0],
    )

    breaker = CircuitBreaker(
        failure_threshold=1,
        recovery_seconds=30,
    )

    breaker.record_failure("openai")
    current_time[0] = 131.0

    assert breaker.is_available("openai") is True

    provider = FakeProvider([
        RuntimeError("Unexpected provider failure."),
    ])

    monkeypatch.setitem(
        gateway_router.PROVIDERS,
        "openai",
        provider,
    )
    monkeypatch.setattr(
        gateway_router,
        "provider_circuit_breaker",
        breaker,
    )
    monkeypatch.setattr(
        gateway_router,
        "RETRY_ATTEMPTS",
        1,
    )

    with pytest.raises(RuntimeError):
        asyncio.run(
            gateway_router.execute_provider(
                provider_name="openai",
                model="gpt-4.1-mini",
                messages=[{"role": "user", "content": "Test"}],
                max_tokens=100,
                temperature=None,
            )
        )

    state = breaker.get_state("openai")

    assert provider.calls == 1
    assert state["state"] == "closed"
    assert state["probe_in_flight"] is False
    assert breaker.is_available("openai") is True

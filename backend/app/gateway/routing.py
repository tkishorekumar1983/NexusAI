import json
import os
import threading
from dataclasses import dataclass
from decimal import Decimal
from typing import Iterable

from app.gateway.pricing import get_model_pricing


VALID_POLICIES = {
    "balanced",
    "cheapest",
    "fastest",
    "quality",
}


class RoutingConfigurationError(ValueError):
    """Raised when a routing policy lacks required configuration."""


@dataclass(frozen=True)
class ProviderLatency:
    provider: str
    latency_ms: float
    samples: int


class ProviderPerformanceTracker:
    """Thread-safe, process-local provider latency tracker."""

    def __init__(self):
        self._lock = threading.RLock()
        self._latencies: dict[str, list[float]] = {}

    def record(self, provider: str, latency_ms: float) -> None:
        if not isinstance(provider, str) or not provider.strip():
            raise ValueError("Provider name is required.")

        if isinstance(latency_ms, bool):
            raise ValueError("Latency must be a positive finite number.")

        try:
            latency = float(latency_ms)
        except (TypeError, ValueError) as exc:
            raise ValueError(
                "Latency must be a positive finite number."
            ) from exc

        if not __import__("math").isfinite(latency) or latency <= 0:
            raise ValueError("Latency must be a positive finite number.")

        name = provider.strip().lower()

        with self._lock:
            samples = self._latencies.setdefault(name, [])
            samples.append(latency)

            # Keep a bounded rolling sample window.
            if len(samples) > 100:
                del samples[:-100]

    def get_latency(self, provider: str) -> float | None:
        with self._lock:
            samples = self._latencies.get(provider.lower())

            if not samples:
                return None

            return sum(samples) / len(samples)

    def snapshot(self) -> dict[str, ProviderLatency]:
        with self._lock:
            return {
                provider: ProviderLatency(
                    provider=provider,
                    latency_ms=sum(samples) / len(samples),
                    samples=len(samples),
                )
                for provider, samples in self._latencies.items()
                if samples
            }

    def reset(self, provider: str | None = None) -> None:
        with self._lock:
            if provider is None:
                self._latencies.clear()
            else:
                self._latencies.pop(provider.lower(), None)


provider_performance_tracker = ProviderPerformanceTracker()


def load_quality_scores(raw: str | None = None) -> dict[str, float]:
    """Load explicitly configured provider quality scores."""

    value = (
        os.getenv("NEXUSAI_PROVIDER_QUALITY_SCORES", "")
        if raw is None
        else raw
    )

    if not value.strip():
        return {}

    try:
        data = json.loads(value)
    except (TypeError, ValueError) as exc:
        raise RoutingConfigurationError(
            "Provider quality scores must be valid JSON."
        ) from exc

    if not isinstance(data, dict):
        raise RoutingConfigurationError(
            "Provider quality scores must be a JSON object."
        )

    scores = {}

    for provider, score in data.items():
        if not isinstance(provider, str) or not provider.strip():
            raise RoutingConfigurationError(
                "Quality score provider names must be non-empty strings."
            )

        if isinstance(score, bool) or not isinstance(score, (int, float)):
            raise RoutingConfigurationError(
                f"Quality score for {provider} must be numeric."
            )

        if not 0 <= score <= 100:
            raise RoutingConfigurationError(
                f"Quality score for {provider} must be between 0 and 100."
            )

        scores[provider.strip().lower()] = float(score)

    return scores


def _normalize_candidates(
    candidates: Iterable[tuple[str, str]],
) -> list[tuple[str, str]]:
    result = []
    seen = set()

    for item in candidates:
        if (
            not isinstance(item, (tuple, list))
            or len(item) != 2
            or not all(isinstance(value, str) and value.strip() for value in item)
        ):
            raise RoutingConfigurationError(
                "Each routing candidate must contain a provider and model."
            )

        provider, model = item[0].strip().lower(), item[1].strip()
        key = (provider, model)

        if key not in seen:
            result.append(key)
            seen.add(key)

    if not result:
        raise RoutingConfigurationError(
            "At least one provider candidate is required."
        )

    return result


def order_candidates(
    policy: str,
    candidates: Iterable[tuple[str, str]],
    pricing_registry: dict | None = None,
    quality_scores: dict[str, float] | None = None,
    performance_tracker: ProviderPerformanceTracker | None = None,
) -> list[tuple[str, str]]:
    """Return provider/model candidates ordered by the selected policy.

    Original candidate order is retained as the tie-breaker.
    """

    if not isinstance(policy, str):
        raise RoutingConfigurationError("Routing policy must be a string.")

    policy = policy.strip().lower()

    if policy not in VALID_POLICIES:
        raise RoutingConfigurationError(
            f"Unsupported routing policy: {policy}"
        )

    ordered = _normalize_candidates(candidates)

    if policy == "balanced":
        return ordered

    if policy == "cheapest":
        if pricing_registry is None:
            raise RoutingConfigurationError(
                "Pricing configuration is required for cheapest routing."
            )

        def cost(candidate):
            provider, model = candidate

            try:
                pricing = get_model_pricing(
                    provider,
                    model,
                    pricing_registry,
                )
            except Exception as exc:
                raise RoutingConfigurationError(
                    f"Pricing is missing for {provider}:{model}."
                ) from exc

            return (
                pricing.input_inr_per_million
                + pricing.output_inr_per_million
            )

        return sorted(ordered, key=cost)

    if policy == "fastest":
        tracker = performance_tracker or provider_performance_tracker

        # Providers without measured latency remain after measured providers.
        return sorted(
            ordered,
            key=lambda candidate: (
                tracker.get_latency(candidate[0]) is None,
                tracker.get_latency(candidate[0])
                if tracker.get_latency(candidate[0]) is not None
                else float("inf"),
            ),
        )

    scores = (
        load_quality_scores()
        if quality_scores is None
        else quality_scores
    )

    normalized_scores = {
        str(provider).strip().lower(): float(score)
        for provider, score in scores.items()
    }

    missing = [
        provider
        for provider, _ in ordered
        if provider not in normalized_scores
    ]

    if missing:
        raise RoutingConfigurationError(
            "Quality scores are missing for: "
            + ", ".join(sorted(set(missing)))
        )

    return sorted(
        ordered,
        key=lambda candidate: normalized_scores[candidate[0]],
        reverse=True,
    )

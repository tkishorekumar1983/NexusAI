from decimal import Decimal

import pytest

from app.gateway.pricing import ModelPricing
from app.gateway.routing import (
    ProviderPerformanceTracker,
    RoutingConfigurationError,
    load_quality_scores,
    order_candidates,
)


CANDIDATES = [
    ("ollama", "llama3.2:3b"),
    ("openai", "gpt-4.1-mini"),
    ("gemini", "gemini-2.5-flash"),
]

PRICING = {
    "ollama:llama3.2:3b": ModelPricing(
        Decimal("0.1"),
        Decimal("0.1"),
    ),
    "openai:gpt-4.1-mini": ModelPricing(
        Decimal("100"),
        Decimal("200"),
    ),
    "gemini:gemini-2.5-flash": ModelPricing(
        Decimal("50"),
        Decimal("50"),
    ),
}


def test_balanced_preserves_candidate_order():
    assert order_candidates(
        "balanced",
        CANDIDATES,
    ) == CANDIDATES


def test_cheapest_sorts_by_configured_model_cost():
    result = order_candidates(
        "cheapest",
        CANDIDATES,
        pricing_registry=PRICING,
    )

    assert result == [
        ("ollama", "llama3.2:3b"),
        ("gemini", "gemini-2.5-flash"),
        ("openai", "gpt-4.1-mini"),
    ]


def test_cheapest_requires_pricing_configuration():
    with pytest.raises(RoutingConfigurationError):
        order_candidates("cheapest", CANDIDATES)


def test_cheapest_rejects_missing_candidate_pricing():
    with pytest.raises(RoutingConfigurationError):
        order_candidates(
            "cheapest",
            CANDIDATES,
            pricing_registry={
                "ollama:llama3.2:3b": PRICING[
                    "ollama:llama3.2:3b"
                ]
            },
        )


def test_fastest_uses_measured_average_latency():
    tracker = ProviderPerformanceTracker()

    tracker.record("ollama", 500)
    tracker.record("ollama", 300)
    tracker.record("openai", 100)
    tracker.record("gemini", 200)

    result = order_candidates(
        "fastest",
        CANDIDATES,
        performance_tracker=tracker,
    )

    assert result == [
        ("openai", "gpt-4.1-mini"),
        ("gemini", "gemini-2.5-flash"),
        ("ollama", "llama3.2:3b"),
    ]


def test_fastest_places_unmeasured_providers_last():
    tracker = ProviderPerformanceTracker()
    tracker.record("gemini", 150)

    result = order_candidates(
        "fastest",
        CANDIDATES,
        performance_tracker=tracker,
    )

    assert result[0] == ("gemini", "gemini-2.5-flash")
    assert result[1:] == CANDIDATES[:1] + CANDIDATES[1:2]


def test_quality_uses_explicit_scores():
    result = order_candidates(
        "quality",
        CANDIDATES,
        quality_scores={
            "ollama": 60,
            "openai": 95,
            "gemini": 85,
        },
    )

    assert result == [
        ("openai", "gpt-4.1-mini"),
        ("gemini", "gemini-2.5-flash"),
        ("ollama", "llama3.2:3b"),
    ]


def test_quality_rejects_missing_scores():
    with pytest.raises(RoutingConfigurationError):
        order_candidates(
            "quality",
            CANDIDATES,
            quality_scores={"openai": 95},
        )


def test_quality_rejects_invalid_policy_score_configuration():
    with pytest.raises(RoutingConfigurationError):
        load_quality_scores('{"openai": 150}')


def test_quality_rejects_invalid_json():
    with pytest.raises(RoutingConfigurationError):
        load_quality_scores("not-json")


def test_invalid_policy_is_rejected():
    with pytest.raises(RoutingConfigurationError):
        order_candidates("unknown", CANDIDATES)


def test_duplicate_candidates_are_removed():
    result = order_candidates(
        "balanced",
        [
            ("ollama", "llama3.2:3b"),
            ("ollama", "llama3.2:3b"),
        ],
    )

    assert result == [("ollama", "llama3.2:3b")]


def test_latency_tracker_rejects_invalid_latency():
    tracker = ProviderPerformanceTracker()

    with pytest.raises(ValueError):
        tracker.record("openai", -1)


def test_latency_tracker_reset():
    tracker = ProviderPerformanceTracker()
    tracker.record("openai", 100)

    tracker.reset("openai")

    assert tracker.get_latency("openai") is None

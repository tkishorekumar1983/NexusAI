import json
from decimal import Decimal

import pytest

from app.gateway.pricing import (
    ModelPricing,
    PricingConfigurationError,
    get_model_pricing,
    load_pricing_registry,
)
from app.gateway.usage import (
    UsageUnavailableError,
    calculate_cost_inr,
    normalize_usage,
)


def sample_pricing_json():
    return json.dumps({
        "openai:gpt-4.1-mini": {
            "input_inr_per_million": 100,
            "output_inr_per_million": 400,
        },
        "gemini:gemini-2.5-flash": {
            "input_inr_per_million": 50,
            "output_inr_per_million": 200,
        },
        "ollama:llama3.2:3b": {
            "input_inr_per_million": 0,
            "output_inr_per_million": 0,
        },
    })


def test_loads_configurable_model_pricing():
    registry = load_pricing_registry(sample_pricing_json())

    pricing = get_model_pricing(
        "openai",
        "gpt-4.1-mini",
        registry,
    )

    assert pricing.input_inr_per_million == Decimal("100")
    assert pricing.output_inr_per_million == Decimal("400")


def test_model_names_with_colons_are_supported():
    registry = load_pricing_registry(sample_pricing_json())

    pricing = get_model_pricing(
        "ollama",
        "llama3.2:3b",
        registry,
    )

    assert pricing.input_inr_per_million == Decimal("0")


def test_provider_name_is_normalized():
    registry = load_pricing_registry(sample_pricing_json())

    pricing = get_model_pricing(
        "OPENAI",
        "gpt-4.1-mini",
        registry,
    )

    assert pricing.input_inr_per_million == Decimal("100")


def test_missing_pricing_is_rejected():
    registry = load_pricing_registry(sample_pricing_json())

    with pytest.raises(PricingConfigurationError):
        get_model_pricing("openai", "unknown-model", registry)


@pytest.mark.parametrize(
    "raw",
    [
        "{invalid-json",
        "[]",
        '"string"',
        "null",
    ],
)
def test_invalid_pricing_configuration_is_rejected(raw):
    with pytest.raises(PricingConfigurationError):
        load_pricing_registry(raw)


@pytest.mark.parametrize(
    "rate",
    [-1, float("nan"), float("inf"), True, "invalid"],
)
def test_invalid_pricing_rates_are_rejected(rate):
    raw = json.dumps({
        "openai:test-model": {
            "input_inr_per_million": rate,
            "output_inr_per_million": 10,
        }
    })

    with pytest.raises(PricingConfigurationError):
        load_pricing_registry(raw)


def test_missing_pricing_field_is_rejected():
    raw = json.dumps({
        "openai:test-model": {
            "input_inr_per_million": 10,
        }
    })

    with pytest.raises(PricingConfigurationError):
        load_pricing_registry(raw)


def test_normalizes_complete_provider_usage():
    usage = normalize_usage({
        "prompt_tokens": 100,
        "completion_tokens": 50,
        "total_tokens": 150,
    })

    assert usage.prompt_tokens == 100
    assert usage.completion_tokens == 50
    assert usage.total_tokens == 150


def test_computes_total_when_provider_omits_it():
    usage = normalize_usage({
        "prompt_tokens": 100,
        "completion_tokens": 50,
    })

    assert usage.total_tokens == 150


@pytest.mark.parametrize(
    "result",
    [
        {},
        {"prompt_tokens": 10},
        {"completion_tokens": 10},
        {"prompt_tokens": None, "completion_tokens": 10},
    ],
)
def test_missing_token_usage_is_rejected(result):
    with pytest.raises(UsageUnavailableError):
        normalize_usage(result)


@pytest.mark.parametrize(
    "value",
    [-1, True, 1.5, "10"],
)
def test_invalid_token_counts_are_rejected(value):
    with pytest.raises(UsageUnavailableError):
        normalize_usage({
            "prompt_tokens": value,
            "completion_tokens": 5,
        })


def test_inconsistent_total_token_count_is_rejected():
    with pytest.raises(UsageUnavailableError):
        normalize_usage({
            "prompt_tokens": 100,
            "completion_tokens": 50,
            "total_tokens": 200,
        })


def test_calculates_inr_cost_using_input_and_output_rates():
    usage = normalize_usage({
        "prompt_tokens": 1000,
        "completion_tokens": 500,
    })

    pricing = ModelPricing(
        input_inr_per_million=Decimal("100"),
        output_inr_per_million=Decimal("400"),
    )

    cost = calculate_cost_inr(usage, pricing)

    assert cost == Decimal("0.3")


def test_zero_pricing_produces_zero_cost():
    usage = normalize_usage({
        "prompt_tokens": 1000,
        "completion_tokens": 500,
    })

    pricing = ModelPricing(
        input_inr_per_million=Decimal("0"),
        output_inr_per_million=Decimal("0"),
    )

    assert calculate_cost_inr(usage, pricing) == Decimal("0")


def test_fractional_inr_cost_is_preserved():
    usage = normalize_usage({
        "prompt_tokens": 1,
        "completion_tokens": 1,
    })

    pricing = ModelPricing(
        input_inr_per_million=Decimal("100"),
        output_inr_per_million=Decimal("200"),
    )

    cost = calculate_cost_inr(usage, pricing)

    assert cost == Decimal("0.0003")

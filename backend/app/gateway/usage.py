from dataclasses import dataclass
from decimal import Decimal

from app.gateway.pricing import ModelPricing


class UsageUnavailableError(ValueError):
    """Raised when reliable provider token usage is unavailable."""


@dataclass(frozen=True)
class TokenUsage:
    prompt_tokens: int
    completion_tokens: int
    total_tokens: int


def _validate_token_count(value, field_name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise UsageUnavailableError(
            f"{field_name} must be a non-negative integer."
        )

    if value < 0:
        raise UsageUnavailableError(
            f"{field_name} cannot be negative."
        )

    return value


def normalize_usage(provider_result: dict) -> TokenUsage:
    """Normalize token usage from a provider result."""

    if not isinstance(provider_result, dict):
        raise UsageUnavailableError(
            "Provider result must be an object."
        )

    if (
        provider_result.get("prompt_tokens") is None
        or provider_result.get("completion_tokens") is None
    ):
        raise UsageUnavailableError(
            "Provider did not return complete token usage."
        )

    prompt_tokens = _validate_token_count(
        provider_result["prompt_tokens"],
        "prompt_tokens",
    )

    completion_tokens = _validate_token_count(
        provider_result["completion_tokens"],
        "completion_tokens",
    )

    calculated_total = prompt_tokens + completion_tokens
    supplied_total = provider_result.get("total_tokens")

    if supplied_total is not None:
        supplied_total = _validate_token_count(
            supplied_total,
            "total_tokens",
        )

        if supplied_total != calculated_total:
            raise UsageUnavailableError(
                "Provider total_tokens does not match "
                "prompt_tokens plus completion_tokens."
            )

    return TokenUsage(
        prompt_tokens=prompt_tokens,
        completion_tokens=completion_tokens,
        total_tokens=calculated_total,
    )


def calculate_cost_inr(
    usage: TokenUsage,
    pricing: ModelPricing,
) -> Decimal:
    """Calculate unrounded INR cost using per-million-token rates."""

    if not isinstance(usage, TokenUsage):
        raise UsageUnavailableError("Validated token usage is required.")

    if not isinstance(pricing, ModelPricing):
        raise ValueError("Validated model pricing is required.")

    million = Decimal("1000000")

    input_cost = (
        Decimal(usage.prompt_tokens)
        * pricing.input_inr_per_million
        / million
    )

    output_cost = (
        Decimal(usage.completion_tokens)
        * pricing.output_inr_per_million
        / million
    )

    return input_cost + output_cost

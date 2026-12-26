import json
import os
from dataclasses import dataclass
from decimal import Decimal, InvalidOperation


class PricingConfigurationError(ValueError):
    """Raised when model pricing is missing or invalid."""


@dataclass(frozen=True)
class ModelPricing:
    input_inr_per_million: Decimal
    output_inr_per_million: Decimal


def _parse_rate(value, field_name: str) -> Decimal:
    if isinstance(value, bool):
        raise PricingConfigurationError(
            f"{field_name} must be a non-negative number."
        )

    try:
        rate = Decimal(str(value))
    except (InvalidOperation, TypeError, ValueError) as exc:
        raise PricingConfigurationError(
            f"{field_name} must be a valid number."
        ) from exc

    if not rate.is_finite() or rate < 0:
        raise PricingConfigurationError(
            f"{field_name} must be finite and non-negative."
        )

    return rate


def load_pricing_registry(
    raw: str | None = None,
) -> dict[str, ModelPricing]:
    """Load and validate model pricing from JSON configuration."""

    if raw is None:
        raw = os.getenv("NEXUSAI_MODEL_PRICING_JSON", "")

    if not isinstance(raw, str):
        raise PricingConfigurationError(
            "Pricing configuration must be a JSON string."
        )

    if not raw.strip():
        return {}

    try:
        data = json.loads(raw)
    except json.JSONDecodeError as exc:
        raise PricingConfigurationError(
            "Pricing configuration contains invalid JSON."
        ) from exc

    if not isinstance(data, dict):
        raise PricingConfigurationError(
            "Pricing configuration must be a JSON object."
        )

    registry = {}

    for model_key, values in data.items():
        if not isinstance(model_key, str):
            raise PricingConfigurationError(
                "Pricing model keys must be strings."
            )

        provider, separator, model = model_key.partition(":")

        provider = provider.strip().lower()
        model = model.strip()

        if not separator or not provider or not model:
            raise PricingConfigurationError(
                f"Invalid pricing model key: {model_key!r}."
            )

        if not isinstance(values, dict):
            raise PricingConfigurationError(
                f"Pricing for {model_key} must be an object."
            )

        required = (
            "input_inr_per_million",
            "output_inr_per_million",
        )

        for field in required:
            if field not in values:
                raise PricingConfigurationError(
                    f"Missing {field} for {model_key}."
                )

        normalized_key = f"{provider}:{model}"

        if normalized_key in registry:
            raise PricingConfigurationError(
                f"Duplicate pricing entry: {normalized_key}."
            )

        registry[normalized_key] = ModelPricing(
            input_inr_per_million=_parse_rate(
                values["input_inr_per_million"],
                f"{normalized_key}.input_inr_per_million",
            ),
            output_inr_per_million=_parse_rate(
                values["output_inr_per_million"],
                f"{normalized_key}.output_inr_per_million",
            ),
        )

    return registry


def get_model_pricing(
    provider: str,
    model: str,
    registry: dict[str, ModelPricing] | None = None,
) -> ModelPricing:
    """Return configured pricing or fail explicitly."""

    if not isinstance(provider, str) or not provider.strip():
        raise PricingConfigurationError("Provider is required.")

    if not isinstance(model, str) or not model.strip():
        raise PricingConfigurationError("Model is required.")

    if registry is None:
        registry = load_pricing_registry()

    key = f"{provider.strip().lower()}:{model.strip()}"

    pricing = registry.get(key)

    if pricing is None:
        raise PricingConfigurationError(
            f"No pricing configured for {key}."
        )

    return pricing

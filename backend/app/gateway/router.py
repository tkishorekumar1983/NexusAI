import asyncio
import os
import time
import uuid

from fastapi import APIRouter, Depends, HTTPException

from app.gateway.authentication import get_gateway_identity
from app.core.config import DEFAULT_MODEL
from app.gateway.schemas import ChatCompletionRequest
from app.gateway.providers import (
    PROVIDERS,
    GatewayProviderError,
)
from app.gateway.resilience import provider_circuit_breaker
from app.gateway.store import sqlite_gateway_store


router = APIRouter(
    prefix="/v1",
    tags=["NexusAI LLM Gateway"],
)


RETRY_ATTEMPTS = 3
INITIAL_BACKOFF_SECONDS = 0.25

PROVIDER_ORDER = [
    "openai",
    "gemini",
    "ollama",
]


def get_default_model(provider_name: str) -> str:
    """Return the configured default model for a provider."""

    if provider_name == "ollama":
        return DEFAULT_MODEL

    if provider_name == "openai":
        return os.getenv(
            "NEXUSAI_OPENAI_DEFAULT_MODEL",
            "gpt-4.1-mini",
        ).strip()

    if provider_name == "gemini":
        return os.getenv(
            "NEXUSAI_GEMINI_DEFAULT_MODEL",
            "gemini-2.5-flash",
        ).strip()

    raise ValueError(f"Unsupported provider: {provider_name}")


def resolve_provider(model: str) -> tuple[str, str]:

    if model.strip().lower() == "auto":

        provider_name = os.getenv(
            "NEXUSAI_DEFAULT_PROVIDER",
            "ollama",
        ).strip().lower()

        if provider_name not in PROVIDERS:
            raise HTTPException(
                status_code=503,
                detail="Configured default provider is unavailable.",
            )

        return provider_name, get_default_model(provider_name)

    if ":" not in model:
        raise HTTPException(
            status_code=400,
            detail=(
                "Use provider:model or model='auto'. "
                "Example: openai:gpt-4.1-mini"
            ),
        )

    provider_name, selected_model = model.split(":", 1)

    provider_name = provider_name.strip().lower()
    selected_model = selected_model.strip()

    if provider_name not in PROVIDERS:
        raise HTTPException(
            status_code=400,
            detail=f"Unsupported provider: {provider_name}",
        )

    if not selected_model:
        raise HTTPException(
            status_code=400,
            detail="A provider model name is required.",
        )

    return provider_name, selected_model


def build_provider_candidates(
    primary_provider: str,
    primary_model: str,
) -> list[tuple[str, str]]:
    """Build an ordered primary and fallback provider list."""

    candidates = [(primary_provider, primary_model)]

    for provider_name in PROVIDER_ORDER:
        if provider_name == primary_provider:
            continue

        candidates.append(
            (
                provider_name,
                get_default_model(provider_name),
            )
        )

    return candidates


async def execute_provider(
    provider_name: str,
    model: str,
    messages: list[dict],
    max_tokens: int,
    temperature: float | None,
) -> dict:
    """Execute one provider with bounded retries."""

    provider = PROVIDERS[provider_name]
    last_error = None

    for attempt in range(RETRY_ATTEMPTS):

        try:
            result = await provider.generate(
                model=model,
                messages=messages,
                max_tokens=max_tokens,
                temperature=temperature,
            )

            provider_circuit_breaker.record_success(provider_name)
            return result

        except GatewayProviderError as exc:
            last_error = exc

            if not exc.retryable:
                break

            if attempt < RETRY_ATTEMPTS - 1:
                delay = INITIAL_BACKOFF_SECONDS * (2 ** attempt)
                await asyncio.sleep(delay)

    if last_error is None:
        raise GatewayProviderError(
            "Provider execution failed.",
            provider_name,
            502,
            retryable=True,
        )

    if last_error.retryable:
        provider_circuit_breaker.record_failure(provider_name)

    raise last_error


async def execute_with_failover(
    candidates: list[tuple[str, str]],
    messages: list[dict],
    max_tokens: int,
    temperature: float | None,
) -> dict:
    """Try the primary provider and then available fallbacks."""

    last_error = None
    attempted_providers = []

    for provider_name, model in candidates:

        if not provider_circuit_breaker.is_available(provider_name):
            continue

        attempted_providers.append(provider_name)

        try:
            result = await execute_provider(
                provider_name=provider_name,
                model=model,
                messages=messages,
                max_tokens=max_tokens,
                temperature=temperature,
            )

            result["fallback_used"] = (
                provider_name != candidates[0][0]
            )

            result["attempted_providers"] = attempted_providers

            return result

        except GatewayProviderError as exc:
            last_error = exc

            if not exc.failover:
                raise

    if last_error is not None:
        raise last_error

    raise GatewayProviderError(
        "All configured providers are currently unavailable.",
        "gateway",
        503,
        retryable=False,
        failover=False,
    )


@router.post("/chat/completions")
async def create_chat_completion(
    request: ChatCompletionRequest,
    current_user: dict = Depends(get_gateway_identity),
):

    if request.stream:
        raise HTTPException(
            status_code=501,
            detail=(
                "Streaming is not implemented yet. "
                "Set stream=false."
            ),
        )

    primary_provider, primary_model = resolve_provider(
        request.model
    )

    candidates = build_provider_candidates(
        primary_provider,
        primary_model,
    )

    messages = [
        message.model_dump()
        for message in request.messages
    ]

    max_tokens = request.max_tokens or 1024

    if current_user.get("auth_type") == "api_key":
        allowed, retry_after = (
            sqlite_gateway_store.consume_request_slot(
                team_id=current_user["team_id"],
                rpm_limit=current_user["rpm_limit"],
            )
        )

        if not allowed:
            raise HTTPException(
                status_code=429,
                detail={
                    "error": "rate_limit_exceeded",
                    "message": "Team request-per-minute limit exceeded.",
                    "retry_after_seconds": retry_after,
                },
                headers={"Retry-After": str(retry_after)},
            )

    started = time.perf_counter()

    try:
        result = await execute_with_failover(
            candidates=candidates,
            messages=messages,
            max_tokens=max_tokens,
            temperature=request.temperature,
        )

    except GatewayProviderError as exc:
        raise HTTPException(
            status_code=exc.status_code,
            detail={
                "error": "provider_error",
                "provider": exc.provider,
                "message": str(exc),
            },
        ) from exc

    except Exception as exc:
        raise HTTPException(
            status_code=502,
            detail={
                "error": "gateway_error",
                "message": (
                    "The gateway could not complete the request."
                ),
            },
        ) from exc

    response_id = f"chatcmpl-{uuid.uuid4().hex}"

    return {
        "id": response_id,
        "object": "chat.completion",
        "created": int(time.time()),
        "model": result["model"],
        "choices": [
            {
                "index": 0,
                "message": {
                    "role": "assistant",
                    "content": result["content"],
                },
                "finish_reason": "stop",
            }
        ],
        "usage": {
            "prompt_tokens": result.get("prompt_tokens") or 0,
            "completion_tokens": (
                result.get("completion_tokens") or 0
            ),
            "total_tokens": result.get("total_tokens") or 0,
        },
        "nexusai": {
            "provider": result["provider"],
            "latency_ms": result["latency_ms"],
            "gateway_latency_ms": round(
                (time.perf_counter() - started) * 1000,
                2,
            ),
            "fallback_used": result["fallback_used"],
            "attempted_providers": result["attempted_providers"],
        },
    }

import asyncio
import json
import math
import os
import time
import uuid

from decimal import Decimal

from fastapi import APIRouter, Depends, HTTPException
from fastapi.responses import StreamingResponse

from app.gateway.authentication import get_gateway_identity
from app.core.config import DEFAULT_MODEL
from app.gateway.schemas import ChatCompletionRequest
from app.gateway.providers import (
    PROVIDERS,
    GatewayProviderError,
)
from app.gateway.pricing import (
    PricingConfigurationError,
    get_model_pricing,
    load_pricing_registry,
)
from app.gateway.usage import (
    UsageUnavailableError,
    calculate_cost_inr,
    normalize_usage,
)
from app.gateway.resilience import provider_circuit_breaker
from app.gateway.routing import (
    RoutingConfigurationError,
    order_candidates,
    provider_performance_tracker,
)
from app.gateway.store import (
    BudgetExceededError,
    gateway_store,
)


# Compatibility alias for existing isolated gateway tests.
# Production uses the selected gateway store.
sqlite_gateway_store = gateway_store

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


def get_enabled_providers() -> list[str]:
    """
    Return providers permitted in this deployment.

    When NEXUSAI_ENABLED_PROVIDERS is unset, preserve all
    registered providers for local development.
    """
    configured = os.getenv("NEXUSAI_ENABLED_PROVIDERS", "").strip()

    if not configured:
        return [
            name for name in PROVIDER_ORDER
            if name in PROVIDERS
        ]

    enabled = [
        name.strip().lower()
        for name in configured.split(",")
        if name.strip()
    ]

    invalid = [name for name in enabled if name not in PROVIDERS]

    if invalid:
        raise HTTPException(
            status_code=503,
            detail="Invalid provider configuration.",
        )

    return list(dict.fromkeys(enabled))


def resolve_provider(model: str) -> tuple[str, str]:
    enabled_providers = get_enabled_providers()

    if model.strip().lower() == "auto":
        provider_name = os.getenv(
            "NEXUSAI_DEFAULT_PROVIDER",
            "ollama",
        ).strip().lower()

        if provider_name not in enabled_providers:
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

    if provider_name not in enabled_providers:
        raise HTTPException(
            status_code=503,
            detail="The requested provider is disabled in this deployment.",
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

    enabled_providers = get_enabled_providers()

    if primary_provider not in enabled_providers:
        raise HTTPException(
            status_code=503,
            detail="The requested provider is disabled in this deployment.",
        )

    candidates = [(primary_provider, primary_model)]

    for provider_name in PROVIDER_ORDER:
        if (
            provider_name == primary_provider
            or provider_name not in enabled_providers
        ):
            continue

        candidates.append(
            (
                provider_name,
                get_default_model(provider_name),
            )
        )

    return candidates

def estimate_request_tokens(
    messages: list[dict],
    max_tokens: int,
) -> tuple[int, int]:
    """
    Produce a conservative reservation estimate.

    This is deliberately not presented as an exact tokenizer count.
    Actual provider usage is used for final settlement.
    """

    serialized = json.dumps(
        messages,
        ensure_ascii=False,
        separators=(",", ":"),
    )

    prompt_bytes = len(serialized.encode("utf-8"))

    estimated_prompt_tokens = max(
        1,
        math.ceil(prompt_bytes * 1.5) + 32,
    )

    return estimated_prompt_tokens, max_tokens


def estimate_maximum_cost(
    candidates: list[tuple[str, str]],
    prompt_tokens: int,
    completion_tokens: int,
    pricing_registry: dict,
) -> Decimal:
    """Reserve against the most expensive configured candidate."""

    estimates = []

    for provider_name, model in candidates:
        pricing = get_model_pricing(
            provider_name,
            model,
            pricing_registry,
        )

        estimate = (
            Decimal(prompt_tokens)
            * pricing.input_inr_per_million
            / Decimal("1000000")
        ) + (
            Decimal(completion_tokens)
            * pricing.output_inr_per_million
            / Decimal("1000000")
        )

        estimates.append(estimate)

    if not estimates:
        raise PricingConfigurationError(
            "No provider pricing candidates are available."
        )

    return max(estimates)


async def execute_provider(
    provider_name: str,
    model: str,
    messages: list[dict],
    max_tokens: int,
    temperature: float | None,
    tools: list[dict] | None = None,
    tool_choice=None,
    parallel_tool_calls: bool | None = None,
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
                tools=tools,
                tool_choice=tool_choice,
                parallel_tool_calls=parallel_tool_calls,
            )

            provider_circuit_breaker.record_success(provider_name)
            return result

        except GatewayProviderError as exc:
            last_error = exc

            if not exc.retryable:
                provider_circuit_breaker.release_probe(provider_name)
                raise

            if attempt < RETRY_ATTEMPTS - 1:
                delay = INITIAL_BACKOFF_SECONDS * (2 ** attempt)
                await asyncio.sleep(delay)

        except Exception:
            # Unexpected provider exceptions must not leave a
            # half-open recovery probe permanently locked.
            provider_circuit_breaker.release_probe(provider_name)
            raise

    if last_error is None:
        provider_circuit_breaker.release_probe(provider_name)
        raise GatewayProviderError(
            "Provider execution failed.",
            provider_name,
            502,
            retryable=True,
        )

    if last_error.retryable:
        provider_circuit_breaker.record_failure(provider_name)
    else:
        provider_circuit_breaker.release_probe(provider_name)

    raise last_error

async def execute_with_failover(
    candidates: list[tuple[str, str]],
    messages: list[dict],
    max_tokens: int,
    temperature: float | None,
    tools: list[dict] | None = None,
    tool_choice=None,
    parallel_tool_calls: bool | None = None,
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
                tools=tools,
                tool_choice=tool_choice,
                parallel_tool_calls=parallel_tool_calls,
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


def release_reservation_safely(reservation_id: str | None, team_id: str | None) -> None:
    """Release an active reservation without hiding the original error."""

    if reservation_id is None or team_id is None:
        return

    try:
        sqlite_gateway_store.release_budget_reservation(
            reservation_id, team_id
        )
    except Exception:
        # Leave the reservation held if release cannot be confirmed.
        pass


def mark_unresolved_safely(reservation_id: str | None, team_id: str | None) -> None:
    """Retain a reservation when actual spend cannot be reconciled."""

    if reservation_id is None or team_id is None:
        return

    try:
        sqlite_gateway_store.mark_budget_reservation_unresolved(
            reservation_id, team_id
        )
    except Exception:
        # The original reserved row remains a budget hold.
        pass




async def _stream_chat_completion(
    request: ChatCompletionRequest,
    current_user: dict,
):
    """Prepare and stream an OpenAI-compatible chat completion."""

    primary_provider, primary_model = resolve_provider(request.model)
    candidates = build_provider_candidates(primary_provider, primary_model)

    is_api_key = current_user.get("auth_type") == "api_key"
    routing_policy = (
        current_user.get("routing_policy", "balanced")
        if is_api_key else "balanced"
    )

    pricing_registry = None

    try:
        if routing_policy == "cheapest":
            pricing_registry = load_pricing_registry()

        candidates = order_candidates(
            policy=routing_policy,
            candidates=candidates,
            pricing_registry=pricing_registry,
            performance_tracker=provider_performance_tracker,
        )
    except (RoutingConfigurationError, PricingConfigurationError) as exc:
        raise HTTPException(
            status_code=503,
            detail={"error": "routing_configuration_error", "message": str(exc)},
        ) from exc

    messages = [message.model_dump(exclude_none=True) for message in request.messages]
    tools = (
        [tool.model_dump(exclude_none=True) for tool in request.tools]
        if request.tools else None
    )
    max_tokens = request.max_tokens or 1024

    budgeted = False
    reservation_id = None

    if is_api_key:
        allowed, retry_after = sqlite_gateway_store.consume_request_slot(
            team_id=current_user["team_id"],
            rpm_limit=current_user["rpm_limit"],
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

        try:
            team_budget = Decimal(str(current_user.get("budget_inr", 0)))
        except Exception as exc:
            raise HTTPException(
                status_code=500,
                detail="Team budget configuration is invalid.",
            ) from exc

        if not team_budget.is_finite() or team_budget < 0:
            raise HTTPException(
                status_code=500,
                detail="Team budget configuration is invalid.",
            )

        budgeted = team_budget > 0

    if budgeted:
        try:
            if pricing_registry is None:
                pricing_registry = load_pricing_registry()

            prompt_estimate, completion_estimate = estimate_request_tokens(
                messages, max_tokens
            )
            estimated_cost = estimate_maximum_cost(
                candidates,
                prompt_estimate,
                completion_estimate,
                pricing_registry,
            )
            reservation_id = sqlite_gateway_store.reserve_budget(
                team_id=current_user["team_id"],
                estimated_cost_inr=estimated_cost,
            )
        except PricingConfigurationError as exc:
            raise HTTPException(
                status_code=503,
                detail={"error": "pricing_configuration_error", "message": str(exc)},
            ) from exc
        except BudgetExceededError as exc:
            raise HTTPException(
                status_code=402,
                detail={"error": "budget_exceeded", "message": str(exc)},
            ) from exc
        except ValueError as exc:
            raise HTTPException(
                status_code=400,
                detail={"error": "budget_reservation_error", "message": str(exc)},
            ) from exc

    # Open the first provider stream before returning the response. This allows
    # failover while no response bytes have yet been sent to the client.
    selected = None
    first_event = None
    attempted = []
    last_error = None

    for provider_name, model in candidates:
        if not provider_circuit_breaker.is_available(provider_name):
            continue

        attempted.append(provider_name)
        provider = PROVIDERS[provider_name]
        stream = None

        try:
            stream = provider.generate_stream(
                model=model,
                messages=messages,
                max_tokens=max_tokens,
                temperature=request.temperature,
                tools=tools,
                tool_choice=request.tool_choice,
                parallel_tool_calls=request.parallel_tool_calls,
            )

            first_event = await anext(stream)
            selected = (provider_name, model, stream)
            break

        except StopAsyncIteration:
            last_error = GatewayProviderError(
                "Provider returned an empty stream.",
                provider_name,
                502,
                retryable=True,
            )
            provider_circuit_breaker.record_failure(provider_name)

        except GatewayProviderError as exc:
            last_error = exc
            if exc.retryable:
                provider_circuit_breaker.record_failure(provider_name)
            else:
                provider_circuit_breaker.release_probe(provider_name)
                break

        except Exception:
            provider_circuit_breaker.record_failure(provider_name)
            last_error = GatewayProviderError(
                "Provider could not start streaming.",
                provider_name,
                502,
                retryable=True,
            )

        finally:
            if selected is None and stream is not None:
                try:
                    await stream.aclose()
                except Exception:
                    pass

        if last_error is not None and not last_error.failover:
            break

    if selected is None:
        release_reservation_safely(reservation_id, current_user.get("team_id"))
        if last_error:
            raise HTTPException(
                status_code=last_error.status_code,
                detail={
                    "error": "provider_error",
                    "provider": last_error.provider,
                    "message": str(last_error),
                },
            ) from last_error
        raise HTTPException(
            status_code=503,
            detail="All configured providers are currently unavailable.",
        )

    provider_name, model, provider_stream = selected
    response_id = f"chatcmpl-{uuid.uuid4().hex}"
    created = int(time.time())
    started = time.perf_counter()

    async def event_generator():
        prompt_tokens = None
        completion_tokens = None
        completed = False
        first = True

        async def emit_provider_event(event):
            nonlocal prompt_tokens, completion_tokens

            if not isinstance(event, dict):
                return None

            # Native Ollama NDJSON -> OpenAI-compatible chunk.
            if "response" in event or "done" in event:
                if event.get("prompt_eval_count") is not None:
                    prompt_tokens = event["prompt_eval_count"]
                if event.get("eval_count") is not None:
                    completion_tokens = event["eval_count"]

                response_text = event.get("response") or ""
                if response_text:
                    return {
                        "id": response_id,
                        "object": "chat.completion.chunk",
                        "created": created,
                        "model": model,
                        "choices": [{
                            "index": 0,
                            "delta": {"content": response_text},
                            "finish_reason": "stop" if event.get("done") else None,
                        }],
                    }
                return None

            usage_data = event.get("usage")
            if isinstance(usage_data, dict):
                prompt_tokens = usage_data.get("prompt_tokens", prompt_tokens)
                completion_tokens = usage_data.get(
                    "completion_tokens", completion_tokens
                )

            # Preserve provider choice deltas, including tool_calls.
            event["id"] = response_id
            event["object"] = "chat.completion.chunk"
            event["created"] = created
            event["model"] = model
            return event

        try:
            chunk = await emit_provider_event(first_event)
            if chunk is not None:
                chunk["nexusai"] = {
                    "provider": provider_name,
                    "fallback_used": provider_name != candidates[0][0],
                    "attempted_providers": attempted,
                }
                first = False
                yield "data: " + json.dumps(chunk, ensure_ascii=False) + "\n\n"

            async for event in provider_stream:
                chunk = await emit_provider_event(event)
                if chunk is not None:
                    if first:
                        chunk["nexusai"] = {
                            "provider": provider_name,
                            "fallback_used": provider_name != candidates[0][0],
                            "attempted_providers": attempted,
                        }
                        first = False

                    yield "data: " + json.dumps(chunk, ensure_ascii=False) + "\n\n"

            completed = True
            provider_circuit_breaker.record_success(provider_name)
            provider_performance_tracker.record(
                provider_name,
                (time.perf_counter() - started) * 1000,
            )

            if budgeted:
                try:
                    if (
                        isinstance(prompt_tokens, bool)
                        or not isinstance(prompt_tokens, int)
                        or isinstance(completion_tokens, bool)
                        or not isinstance(completion_tokens, int)
                        or prompt_tokens < 0
                        or completion_tokens < 0
                    ):
                        raise UsageUnavailableError(
                            "Streaming usage was not returned reliably."
                        )

                    from app.gateway.usage import TokenUsage

                    usage = TokenUsage(
                        prompt_tokens=prompt_tokens,
                        completion_tokens=completion_tokens,
                        total_tokens=prompt_tokens + completion_tokens,
                    )
                    pricing = get_model_pricing(
                        provider_name, model, pricing_registry
                    )
                    cost = calculate_cost_inr(usage, pricing)

                    sqlite_gateway_store.settle_budget_reservation(
                        reservation_id=reservation_id,
                        team_id=current_user.get("team_id"),
                        provider=provider_name,
                        model=model,
                        prompt_tokens=prompt_tokens,
                        completion_tokens=completion_tokens,
                        cost_inr=cost,
                    )
                except Exception:
                    mark_unresolved_safely(reservation_id, current_user.get("team_id"))

            yield "data: [DONE]\n\n"

        except asyncio.CancelledError:
            mark_unresolved_safely(reservation_id, current_user.get("team_id"))
            raise

        except Exception:
            if budgeted:
                mark_unresolved_safely(reservation_id, current_user.get("team_id"))
            provider_circuit_breaker.record_failure(provider_name)
            error = {
                "error": {
                    "message": "The provider stream was interrupted.",
                    "type": "stream_error",
                }
            }
            yield "data: " + json.dumps(error) + "\n\n"

        finally:
            if not completed and budgeted:
                mark_unresolved_safely(reservation_id, current_user.get("team_id"))
            try:
                await provider_stream.aclose()
            except Exception:
                pass

    return StreamingResponse(
        event_generator(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",
        },
    )


@router.post("/chat/completions")
async def create_chat_completion(
    request: ChatCompletionRequest,
    current_user: dict = Depends(get_gateway_identity),
):
    if request.stream:
        return await _stream_chat_completion(request, current_user)

    primary_provider, primary_model = resolve_provider(
        request.model
    )

    candidates = build_provider_candidates(
        primary_provider,
        primary_model,
    )

    is_api_key = current_user.get("auth_type") == "api_key"
    routing_policy = (
        current_user.get("routing_policy", "balanced")
        if is_api_key
        else "balanced"
    )

    pricing_registry = None

    try:
        if routing_policy == "cheapest":
            pricing_registry = load_pricing_registry()

        candidates = order_candidates(
            policy=routing_policy,
            candidates=candidates,
            pricing_registry=pricing_registry,
            performance_tracker=provider_performance_tracker,
        )

    except RoutingConfigurationError as exc:
        raise HTTPException(
            status_code=503,
            detail={
                "error": "routing_configuration_error",
                "message": str(exc),
            },
        ) from exc

    except PricingConfigurationError as exc:
        raise HTTPException(
            status_code=503,
            detail={
                "error": "pricing_configuration_error",
                "message": str(exc),
            },
        ) from exc

    messages = [
        message.model_dump()
        for message in request.messages
    ]

    max_tokens = request.max_tokens or 1024

    budgeted = False
    reservation_id = None

    if is_api_key:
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

        try:
            team_budget = Decimal(
                str(current_user.get("budget_inr", 0))
            )
        except Exception as exc:
            raise HTTPException(
                status_code=500,
                detail="Team budget configuration is invalid.",
            ) from exc

        if not team_budget.is_finite() or team_budget < 0:
            raise HTTPException(
                status_code=500,
                detail="Team budget configuration is invalid.",
            )

        budgeted = team_budget > 0

    if budgeted:
        try:
            if pricing_registry is None:
                pricing_registry = load_pricing_registry()

            estimated_prompt_tokens, estimated_completion_tokens = (
                estimate_request_tokens(
                    messages,
                    max_tokens,
                )
            )

            estimated_cost = estimate_maximum_cost(
                candidates=candidates,
                prompt_tokens=estimated_prompt_tokens,
                completion_tokens=estimated_completion_tokens,
                pricing_registry=pricing_registry,
            )

            reservation_id = (
                sqlite_gateway_store.reserve_budget(
                    team_id=current_user["team_id"],
                    estimated_cost_inr=estimated_cost,
                )
            )

        except PricingConfigurationError as exc:
            raise HTTPException(
                status_code=503,
                detail={
                    "error": "pricing_configuration_error",
                    "message": str(exc),
                },
            ) from exc

        except BudgetExceededError as exc:
            raise HTTPException(
                status_code=402,
                detail={
                    "error": "budget_exceeded",
                    "message": str(exc),
                },
            ) from exc

        except ValueError as exc:
            raise HTTPException(
                status_code=400,
                detail={
                    "error": "budget_reservation_error",
                    "message": str(exc),
                },
            ) from exc

    started = time.perf_counter()

    try:
        result = await execute_with_failover(
            candidates=candidates,
            messages=messages,
            max_tokens=max_tokens,
            temperature=request.temperature,
            tools=(
                [tool.model_dump(exclude_none=True) for tool in request.tools]
                if request.tools else None
            ),
            tool_choice=request.tool_choice,
            parallel_tool_calls=request.parallel_tool_calls,
        )

        provider_performance_tracker.record(
            result["provider"],
            result["latency_ms"],
        )

    except GatewayProviderError as exc:
        release_reservation_safely(reservation_id, current_user.get("team_id"))

        raise HTTPException(
            status_code=exc.status_code,
            detail={
                "error": "provider_error",
                "provider": exc.provider,
                "message": str(exc),
            },
        ) from exc

    except Exception as exc:
        release_reservation_safely(reservation_id, current_user.get("team_id"))

        raise HTTPException(
            status_code=502,
            detail={
                "error": "gateway_error",
                "message": (
                    "The gateway could not complete the request."
                ),
            },
        ) from exc

    try:
        usage = normalize_usage(result)

    except UsageUnavailableError as exc:
        if budgeted:
            mark_unresolved_safely(reservation_id, current_user.get("team_id"))

            raise HTTPException(
                status_code=502,
                detail={
                    "error": "usage_unavailable",
                    "message": (
                        "Provider completed the request but did not "
                        "return reliable token usage. The budget "
                        "reservation has been retained for reconciliation."
                    ),
                },
            ) from exc

        usage = None

    actual_cost = None

    if budgeted:
        try:
            actual_pricing = get_model_pricing(
                result["provider"],
                result["model"],
                pricing_registry,
            )

            actual_cost = calculate_cost_inr(
                usage,
                actual_pricing,
            )

            sqlite_gateway_store.settle_budget_reservation(
                reservation_id=reservation_id,
                team_id=current_user.get("team_id"),
                provider=result["provider"],
                model=result["model"],
                prompt_tokens=usage.prompt_tokens,
                completion_tokens=usage.completion_tokens,
                cost_inr=actual_cost,
            )

        except Exception as exc:
            mark_unresolved_safely(reservation_id, current_user.get("team_id"))

            raise HTTPException(
                status_code=502,
                detail={
                    "error": "usage_reconciliation_failed",
                    "message": (
                        "The provider completed the request, but "
                        "usage could not be reconciled. The budget "
                        "reservation has been retained."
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
                    "content": result.get("content"),
                    **(
                        {"tool_calls": result["tool_calls"]}
                        if result.get("tool_calls") else {}
                    ),
                },
                "finish_reason": (
                    result.get("finish_reason")
                    or ("tool_calls" if result.get("tool_calls") else "stop")
                ),
            }
        ],
        "usage": {
            "prompt_tokens": (
                usage.prompt_tokens if usage is not None else None
            ),
            "completion_tokens": (
                usage.completion_tokens if usage is not None else None
            ),
            "total_tokens": (
                usage.total_tokens if usage is not None else None
            ),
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
            "cost_inr": (
                str(actual_cost) if actual_cost is not None else None
            ),
        },
    }

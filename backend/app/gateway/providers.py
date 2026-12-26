import os
import time
from typing import Any

import httpx

from app.core.config import MAX_GENERATION_TOKENS
from app.services.ollama_service import ollama_service


class GatewayProviderError(Exception):
    """A normalized LLM provider failure."""

    def __init__(
        self,
        message: str,
        provider: str,
        status_code: int = 502,
        retryable: bool = False,
        failover: bool = True,
    ):
        super().__init__(message)
        self.provider = provider
        self.status_code = status_code
        self.retryable = retryable
        self.failover = failover


RETRYABLE_STATUS_CODES = {
    408, 409, 425, 429, 500, 502, 503, 504
}


def _timeout() -> float:
    try:
        value = float(os.getenv("NEXUSAI_GATEWAY_TIMEOUT", "60"))
        return max(1.0, value)
    except (TypeError, ValueError):
        return 60.0


def _max_tokens(value: int) -> int:
    return min(max(1, value), MAX_GENERATION_TOKENS)


def _messages_to_prompt(messages: list[dict[str, Any]]) -> str:
    parts = []

    for message in messages:
        role = message.get("role", "user")
        content = message.get("content", "")
        parts.append(f"{role.upper()}:\n{content}")

    parts.append("ASSISTANT:\n")
    return "\n\n".join(parts)


def _extract_content(data: dict[str, Any]) -> str:
    choices = data.get("choices") or []

    if not choices:
        raise ValueError("Provider returned no completion choices.")

    message = choices[0].get("message") or {}
    content = message.get("content")

    if isinstance(content, str):
        return content.strip()

    if isinstance(content, list):
        return "".join(
            item.get("text", "")
            for item in content
            if isinstance(item, dict) and item.get("type") == "text"
        ).strip()

    return ""


async def _openai_compatible_request(
    provider_name: str,
    base_url: str,
    api_key: str,
    model: str,
    messages: list[dict[str, Any]],
    max_tokens: int,
    temperature: float | None,
    use_completion_token_parameter: bool = False,
) -> dict[str, Any]:

    payload = {
        "model": model,
        "messages": messages,
        "stream": False,
    }

    if use_completion_token_parameter:
        payload["max_completion_tokens"] = _max_tokens(max_tokens)
    else:
        payload["max_tokens"] = _max_tokens(max_tokens)

    if temperature is not None:
        payload["temperature"] = temperature

    started = time.perf_counter()

    try:
        async with httpx.AsyncClient(timeout=_timeout()) as client:
            response = await client.post(
                base_url,
                headers={
                    "Authorization": f"Bearer {api_key}",
                    "Content-Type": "application/json",
                },
                json=payload,
            )

            response.raise_for_status()
            data = response.json()

    except httpx.TimeoutException as exc:
        raise GatewayProviderError(
            f"{provider_name} request timed out.",
            provider_name,
            504,
            retryable=True,
        ) from exc

    except httpx.HTTPStatusError as exc:
        status = exc.response.status_code

        raise GatewayProviderError(
            f"{provider_name} returned HTTP {status}.",
            provider_name,
            status,
            retryable=status in RETRYABLE_STATUS_CODES,
            failover=status in RETRYABLE_STATUS_CODES,
        ) from exc

    except httpx.HTTPError as exc:
        raise GatewayProviderError(
            f"Unable to connect to {provider_name}.",
            provider_name,
            502,
            retryable=True,
        ) from exc

    except ValueError as exc:
        raise GatewayProviderError(
            f"{provider_name} returned invalid JSON.",
            provider_name,
            502,
            retryable=True,
        ) from exc

    if not isinstance(data, dict):
        raise GatewayProviderError(
            f"{provider_name} returned an unsupported response.",
            provider_name,
            502,
            retryable=True,
        )

    try:
        content = _extract_content(data)
    except (ValueError, TypeError, AttributeError) as exc:
        raise GatewayProviderError(
            f"{provider_name} returned an unsupported completion.",
            provider_name,
            502,
            retryable=True,
        ) from exc

    if not content:
        raise GatewayProviderError(
            f"{provider_name} returned an empty completion.",
            provider_name,
            502,
            retryable=True,
        )

    usage = data.get("usage") or {}

    return {
        "provider": provider_name,
        "model": data.get("model", model),
        "content": content,
        "latency_ms": round(
            (time.perf_counter() - started) * 1000, 2
        ),
        "prompt_tokens": usage.get("prompt_tokens"),
        "completion_tokens": usage.get("completion_tokens"),
        "total_tokens": usage.get("total_tokens"),
    }


class OpenAIProvider:
    name = "openai"
    base_url = "https://api.openai.com/v1/chat/completions"

    async def generate(
        self,
        model: str,
        messages: list[dict[str, Any]],
        max_tokens: int,
        temperature: float | None = None,
    ) -> dict[str, Any]:

        api_key = os.getenv("OPENAI_API_KEY", "").strip()

        if not api_key:
            raise GatewayProviderError(
                "OpenAI API key is not configured.",
                self.name,
                503,
                failover=True,
            )

        return await _openai_compatible_request(
            provider_name=self.name,
            base_url=self.base_url,
            api_key=api_key,
            model=model,
            messages=messages,
            max_tokens=max_tokens,
            temperature=temperature,
            use_completion_token_parameter=True,
        )


class GeminiProvider:
    name = "gemini"
    base_url = (
        "https://generativelanguage.googleapis.com/"
        "v1beta/openai/chat/completions"
    )

    async def generate(
        self,
        model: str,
        messages: list[dict[str, Any]],
        max_tokens: int,
        temperature: float | None = None,
    ) -> dict[str, Any]:

        api_key = os.getenv("GEMINI_API_KEY", "").strip()

        if not api_key:
            raise GatewayProviderError(
                "Gemini API key is not configured.",
                self.name,
                503,
                failover=True,
            )

        return await _openai_compatible_request(
            provider_name=self.name,
            base_url=self.base_url,
            api_key=api_key,
            model=model,
            messages=messages,
            max_tokens=max_tokens,
            temperature=temperature,
        )


class OllamaProvider:
    name = "ollama"

    async def generate(
        self,
        model: str,
        messages: list[dict[str, Any]],
        max_tokens: int,
        temperature: float | None = None,
    ) -> dict[str, Any]:

        prompt = _messages_to_prompt(messages)
        started = time.perf_counter()

        try:
            result = await ollama_service.generate(
                question=prompt,
                model=model,
                max_tokens=_max_tokens(max_tokens),
            )

        except httpx.TimeoutException as exc:
            raise GatewayProviderError(
                "Ollama request timed out.",
                self.name,
                504,
                retryable=True,
            ) from exc

        except httpx.HTTPStatusError as exc:
            status = exc.response.status_code

            raise GatewayProviderError(
                f"Ollama returned HTTP {status}.",
                self.name,
                status,
                retryable=status in RETRYABLE_STATUS_CODES,
                failover=status in RETRYABLE_STATUS_CODES,
            ) from exc

        except httpx.HTTPError as exc:
            raise GatewayProviderError(
                "Unable to connect to Ollama.",
                self.name,
                502,
                retryable=True,
            ) from exc

        except (ValueError, KeyError) as exc:
            raise GatewayProviderError(
                "Ollama returned an invalid response.",
                self.name,
                502,
                retryable=True,
            ) from exc

        content = (result.get("response") or "").strip()

        if not content:
            raise GatewayProviderError(
                "Ollama returned an empty completion.",
                self.name,
                502,
                retryable=True,
            )

        prompt_tokens = result.get("prompt_tokens")
        completion_tokens = result.get("completion_tokens")

        return {
            "provider": self.name,
            "model": result.get("model", model),
            "content": content,
            "latency_ms": round(
                (time.perf_counter() - started) * 1000, 2
            ),
            "prompt_tokens": prompt_tokens,
            "completion_tokens": completion_tokens,
            "total_tokens": (
                prompt_tokens + completion_tokens
                if prompt_tokens is not None
                and completion_tokens is not None
                else None
            ),
        }


openai_provider = OpenAIProvider()
gemini_provider = GeminiProvider()
ollama_provider = OllamaProvider()

PROVIDERS = {
    "openai": openai_provider,
    "gemini": gemini_provider,
    "ollama": ollama_provider,
}

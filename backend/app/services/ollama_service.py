import time
import httpx

from app.core.config import (
    OLLAMA_BASE_URL,
    OLLAMA_TIMEOUT
)

class OllamaService:

    async def list_models(self):
        async with httpx.AsyncClient(
            base_url=OLLAMA_BASE_URL,
            timeout=15.0
        ) as client:

            response = await client.get("/api/tags")
            response.raise_for_status()

            data = response.json()
            return data.get("models", [])

    async def generate(
        self,
        question: str,
        model: str,
        max_tokens: int
    ):
        payload = {
            "model": model,
            "prompt": question,
            "stream": False,
            "keep_alive": "5m",
            "options": {
                "num_predict": max_tokens
            }
        }

        started = time.perf_counter()

        async with httpx.AsyncClient(
            base_url=OLLAMA_BASE_URL,
            timeout=OLLAMA_TIMEOUT
        ) as client:

            response = await client.post(
                "/api/generate",
                json=payload
            )

            response.raise_for_status()
            data = response.json()

        latency_ms = round(
            (time.perf_counter() - started) * 1000,
            2
        )

        prompt_tokens = data.get("prompt_eval_count")
        completion_tokens = data.get("eval_count")
        duration_ns = data.get("eval_duration")

        tokens_per_second = None

        if completion_tokens and duration_ns:
            tokens_per_second = round(
                completion_tokens / (duration_ns / 1_000_000_000),
                2
            )

        return {
            "model": data.get("model", model),
            "response": data.get("response", ""),
            "latency_ms": latency_ms,
            "prompt_tokens": prompt_tokens,
            "completion_tokens": completion_tokens,
            "tokens_per_second": tokens_per_second
        }

ollama_service = OllamaService()

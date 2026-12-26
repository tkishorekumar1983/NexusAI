import threading
import time
from dataclasses import dataclass


@dataclass
class CircuitState:
    failures: int = 0
    opened_until: float = 0.0


class CircuitBreaker:
    """Thread-safe, process-local provider circuit breaker."""

    def __init__(
        self,
        failure_threshold: int = 3,
        recovery_seconds: int = 30,
    ):
        self.failure_threshold = failure_threshold
        self.recovery_seconds = recovery_seconds
        self._states: dict[str, CircuitState] = {}
        self._lock = threading.RLock()

    def is_available(self, provider: str) -> bool:
        with self._lock:
            state = self._states.get(provider)

            if state is None:
                return True

            return time.monotonic() >= state.opened_until

    def record_success(self, provider: str) -> None:
        with self._lock:
            self._states[provider] = CircuitState()

    def record_failure(self, provider: str) -> None:
        with self._lock:
            state = self._states.setdefault(
                provider,
                CircuitState(),
            )

            state.failures += 1

            if state.failures >= self.failure_threshold:
                state.opened_until = (
                    time.monotonic() + self.recovery_seconds
                )

    def get_state(self, provider: str) -> dict:
        with self._lock:
            state = self._states.get(
                provider,
                CircuitState(),
            )

            now = time.monotonic()

            return {
                "provider": provider,
                "failures": state.failures,
                "is_open": now < state.opened_until,
                "retry_after_seconds": max(
                    0,
                    round(state.opened_until - now, 2),
                ),
            }

    def reset(self, provider: str | None = None) -> None:
        with self._lock:
            if provider is None:
                self._states.clear()
            else:
                self._states.pop(provider, None)


provider_circuit_breaker = CircuitBreaker()

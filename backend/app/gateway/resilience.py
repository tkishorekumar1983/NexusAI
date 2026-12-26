import threading
import time
from dataclasses import dataclass


@dataclass
class CircuitState:
    failures: int = 0
    opened_until: float = 0.0
    probe_in_flight: bool = False


class CircuitBreaker:
    """Thread-safe circuit breaker with a single half-open recovery probe."""

    def __init__(
        self,
        failure_threshold: int = 3,
        recovery_seconds: int = 30,
    ):
        if isinstance(failure_threshold, bool) or failure_threshold < 1:
            raise ValueError("failure_threshold must be at least 1.")

        if isinstance(recovery_seconds, bool) or recovery_seconds < 1:
            raise ValueError("recovery_seconds must be at least 1.")

        self.failure_threshold = failure_threshold
        self.recovery_seconds = recovery_seconds
        self._states: dict[str, CircuitState] = {}
        self._lock = threading.RLock()

    def is_available(self, provider: str) -> bool:
        """
        Return whether a provider can be attempted.

        After the recovery interval, exactly one caller is allowed to
        claim the half-open probe. Other callers are rejected until
        that probe records success or failure.
        """
        with self._lock:
            state = self._states.get(provider)

            if state is None or state.opened_until == 0:
                return True

            now = time.monotonic()

            if now < state.opened_until:
                return False

            if state.probe_in_flight:
                return False

            state.probe_in_flight = True
            return True

    def record_success(self, provider: str) -> None:
        """Close the circuit and clear failure history after success."""
        with self._lock:
            self._states[provider] = CircuitState()

    def record_failure(self, provider: str) -> None:
        """Record failure and reopen the circuit when required."""
        with self._lock:
            state = self._states.setdefault(provider, CircuitState())
            state.failures += 1

            if (
                state.probe_in_flight
                or state.failures >= self.failure_threshold
            ):
                state.opened_until = (
                    time.monotonic() + self.recovery_seconds
                )
                state.probe_in_flight = False

    def release_probe(self, provider: str) -> None:
        """
        Release a half-open probe when a non-retryable error occurs.

        Authentication and request-configuration failures do not indicate
        provider availability failure, so they should not reopen the circuit.
        """
        with self._lock:
            state = self._states.get(provider)

            if state is None or not state.probe_in_flight:
                return

            state.failures = 0
            state.opened_until = 0.0
            state.probe_in_flight = False

    def get_state(self, provider: str) -> dict:
        with self._lock:
            state = self._states.get(provider, CircuitState())
            now = time.monotonic()

            is_open = (
                state.opened_until > 0
                and now < state.opened_until
            )

            is_half_open = (
                state.opened_until > 0
                and now >= state.opened_until
            )

            return {
                "provider": provider,
                "failures": state.failures,
                "state": (
                    "open"
                    if is_open
                    else "half_open"
                    if is_half_open
                    else "closed"
                ),
                "is_open": is_open,
                "is_half_open": is_half_open,
                "probe_in_flight": state.probe_in_flight,
                "retry_after_seconds": max(
                    0,
                    round(state.opened_until - now, 2),
                ) if is_open else 0,
            }

    def reset(self, provider: str | None = None) -> None:
        with self._lock:
            if provider is None:
                self._states.clear()
            else:
                self._states.pop(provider, None)


provider_circuit_breaker = CircuitBreaker()
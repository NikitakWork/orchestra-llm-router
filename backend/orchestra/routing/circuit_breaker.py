"""Per-backend circuit breaker.

CLOSED -> (failures >= threshold) -> OPEN -> (recovery_timeout) -> HALF_OPEN
-> success -> CLOSED ; HALF_OPEN failure -> OPEN.
"""

from __future__ import annotations

import time
from enum import Enum
from typing import Any


class CircuitState(str, Enum):
    CLOSED = "closed"
    OPEN = "open"
    HALF_OPEN = "half_open"


class CircuitBreaker:
    def __init__(self, *, failure_threshold: int = 5, recovery_timeout_s: float = 30.0,
                 half_open_max_calls: int = 1) -> None:
        self.failure_threshold = failure_threshold
        self.recovery_timeout_s = recovery_timeout_s
        self.half_open_max_calls = half_open_max_calls
        self.state = CircuitState.CLOSED
        self.failures = 0
        self.successes = 0
        self.opened_at = 0.0
        self._half_open_inflight = 0

    def allow(self) -> bool:
        if self.state == CircuitState.CLOSED:
            return True
        if self.state == CircuitState.OPEN:
            if time.monotonic() - self.opened_at >= self.recovery_timeout_s:
                self.state = CircuitState.HALF_OPEN
                self._half_open_inflight = 0
            else:
                return False
        if self.state == CircuitState.HALF_OPEN:
            if self._half_open_inflight >= self.half_open_max_calls:
                return False
            self._half_open_inflight += 1
            return True
        return True

    def on_success(self) -> None:
        self.failures = 0
        self.successes += 1
        if self.state == CircuitState.HALF_OPEN:
            self.state = CircuitState.CLOSED
            self._half_open_inflight = 0

    def on_failure(self) -> None:
        self.failures += 1
        if self.state == CircuitState.HALF_OPEN or self.failures >= self.failure_threshold:
            self._open()

    def release_half_open(self) -> None:
        if self.state == CircuitState.HALF_OPEN and self._half_open_inflight > 0:
            self._half_open_inflight -= 1

    def _open(self) -> None:
        self.state = CircuitState.OPEN
        self.opened_at = time.monotonic()
        self._half_open_inflight = 0

    def snapshot(self) -> dict:
        return {
            "state": self.state.value,
            "failures": self.failures,
            "successes": self.successes,
            "opened_at": self.opened_at,
        }


class CircuitBreakerRegistry:
    def __init__(self, **kwargs: Any) -> None:
        self._kwargs = kwargs
        self._breakers: dict[str, CircuitBreaker] = {}

    def for_key(self, key: str) -> CircuitBreaker:
        b = self._breakers.get(key)
        if b is None:
            b = CircuitBreaker(**self._kwargs)
            self._breakers[key] = b
        return b

    def snapshot(self) -> dict[str, dict]:
        return {k: v.snapshot() for k, v in self._breakers.items()}

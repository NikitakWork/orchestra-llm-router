"""Normalized error types shared across ORCHESTRA.

Engine-specific exceptions must be translated into :class:`OrchestraError` (or its
subclasses) inside adapters so that the rest of the system — router, scheduler,
API — never has to know which inference engine produced a failure.
"""

from __future__ import annotations

from typing import Any


class OrchestraError(Exception):
    """Base class for all ORCHESTRA errors.

    ``code`` is a stable machine-readable identifier; ``http_status`` is the status
    the API layer should return; ``retryable`` indicates whether a retry against
    another backend (or the same backend later) is safe.
    """

    code: str = "orchestra_error"
    http_status: int = 500
    retryable: bool = False

    def __init__(
        self,
        message: str,
        *,
        code: str | None = None,
        http_status: int | None = None,
        retryable: bool | None = None,
        request_id: str | None = None,
        details: dict[str, Any] | None = None,
    ) -> None:
        super().__init__(message)
        self.message = message
        if code is not None:
            self.code = code
        if http_status is not None:
            self.http_status = http_status
        if retryable is not None:
            self.retryable = retryable
        self.request_id = request_id
        self.details = details or {}

    def to_dict(self) -> dict[str, Any]:
        return {
            "message": self.message,
            "type": self.code,
            "code": self.code,
            "request_id": self.request_id,
            "details": self.details,
        }


class ValidationError(OrchestraError):
    code = "invalid_request"
    http_status = 400
    retryable = False


class ContextLengthExceededError(OrchestraError):
    code = "context_length_exceeded"
    http_status = 400
    retryable = False


class ModelNotFoundError(OrchestraError):
    code = "model_not_found"
    http_status = 404
    retryable = False


class NoBackendAvailableError(OrchestraError):
    code = "no_backend_available"
    http_status = 503
    retryable = True


class AuthenticationError(OrchestraError):
    code = "authentication_error"
    http_status = 401
    retryable = False


class QueueFullError(OrchestraError):
    """Backpressure: bounded queue is full."""

    code = "queue_full"
    http_status = 429
    retryable = True


class PerUserLimitExceededError(OrchestraError):
    code = "per_user_limit_exceeded"
    http_status = 429
    retryable = False


class TimeoutError_(OrchestraError):
    code = "timeout"
    http_status = 504
    retryable = True


class CancelledError_(OrchestraError):
    code = "cancelled"
    http_status = 499
    retryable = False


class AdapterError(OrchestraError):
    """Raised by adapters for backend-side failures."""

    code = "backend_error"
    http_status = 502
    retryable = True


class BackendUnavailableError(AdapterError):
    code = "backend_unavailable"
    http_status = 503
    retryable = True


class BackendTimeoutError(AdapterError):
    code = "backend_timeout"
    http_status = 504
    retryable = True


class CircuitOpenError(AdapterError):
    code = "circuit_open"
    http_status = 503
    retryable = True

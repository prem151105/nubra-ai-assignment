"""Error taxonomy shared by the router, the pipeline and the HTTP layer."""
from __future__ import annotations


class PlannerError(Exception):
    type = "internal_error"
    status = 500

    def __init__(self, message: str):
        super().__init__(message)
        self.message = message
        # Set by the pipeline when a request fails part-way: what it had already spent.
        self.usage: dict | None = None


class BudgetExceeded(PlannerError):
    """A call would cross the per-request cap or the total budget. Raised *before* spending."""

    type = "budget_exceeded"
    status = 402


class RateLimited(PlannerError):
    type = "rate_limited"
    status = 429


class UpstreamTimeout(PlannerError):
    type = "upstream_timeout"
    status = 504


class UpstreamError(PlannerError):
    type = "upstream_error"
    status = 502


class ServiceUnavailable(PlannerError):
    """No model in a step's chain can be called at all, e.g. no API key is set."""

    type = "service_unavailable"
    status = 503


class ConfigError(PlannerError):
    type = "configuration_error"
    status = 500


class InvalidRequest(PlannerError):
    type = "invalid_request"
    status = 422


class ProviderError(Exception):
    """Raised by a provider adapter for one failed attempt. ``retryable`` decides
    whether the router retries the same model or moves to the next one."""

    def __init__(self, message: str, *, kind: str, retryable: bool, retry_after: float | None = None, status: int | None = None):
        super().__init__(message)
        self.kind = kind  # "rate_limit" | "timeout" | "server" | "client" | "auth" | "bad_output"
        self.retryable = retryable
        self.retry_after = retry_after
        self.status = status

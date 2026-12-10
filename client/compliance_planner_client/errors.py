from __future__ import annotations

import builtins


class PlannerAPIError(Exception):
    """Base class. ``status`` is the HTTP status (None for transport failures), ``type`` the API error type."""

    def __init__(self, message: str, *, status: int | None = None, type: str | None = None, retry_after: float | None = None,
                 usage: dict | None = None):
        super().__init__(message)
        self.usage = usage  # cost/tokens a failed request had already spent, when the server reports it
        self.message = message
        self.status = status
        self.type = type
        self.retry_after = retry_after

    def __repr__(self) -> str:
        return f"{self.__class__.__name__}(status={self.status}, type={self.type!r}, message={self.message!r})"


class BudgetExceededError(PlannerAPIError):
    """402: the per-request cap or the server's total budget would be exceeded. Not retried."""


class RateLimitedError(PlannerAPIError):
    """429: the service or its upstream models are rate limited. Retried with backoff."""


class TimeoutError(PlannerAPIError, builtins.TimeoutError):
    """504 from the server, or the client's own timeout elapsed."""


class ServerError(PlannerAPIError):
    """5xx (other than 504) or a broken connection. Retried with backoff."""


class InvalidRequestError(PlannerAPIError):
    """4xx validation errors (422/400). Not retried."""


def from_response(status: int, body: dict | None, retry_after: float | None) -> PlannerAPIError:
    err = (body or {}).get("error") or {}
    etype, msg = err.get("type"), err.get("message") or f"HTTP {status}"
    if status == 402 or etype == "budget_exceeded":
        cls = BudgetExceededError
    elif status == 429 or etype == "rate_limited":
        cls = RateLimitedError
    elif status == 504 or etype == "upstream_timeout":
        cls = TimeoutError
    elif status >= 500:
        cls = ServerError
    elif status in (400, 422) or etype == "invalid_request":
        cls = InvalidRequestError
    else:
        cls = PlannerAPIError
    return cls(msg, status=status, type=etype, retry_after=retry_after, usage=(body or {}).get("usage"))

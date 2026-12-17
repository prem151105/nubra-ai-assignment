"""Sync and async clients with safe retries.

A plan request costs money on the server, so the client never resends one that may already
have been paid for. Retried (exponential backoff with jitter, honouring ``Retry-After``):
429 rate limited and 503 service unavailable (nothing was spent), and connection failures
before the request reached the server. Not retried: 502 and 504 (the server already paid for
attempts), a client-side timeout (the server may still be working and paying), 402 and 4xx.
The default timeout (660 s) is longer than the server's request deadline (600 s), so the
server always answers or returns a clean 504 before the client gives up.
"""
from __future__ import annotations

import asyncio
import random
import time
from typing import Any

import httpx

from .errors import PlannerAPIError, RateLimitedError, ServerError, TimeoutError, from_response
from .models import PlanRequest, PlanResponse

DEFAULT_TIMEOUT_S = 660.0  # server deadline PLANNER_REQUEST_TIMEOUT_S (600 s) + margin


def _safe_to_retry(err: PlannerAPIError) -> bool:
    """Retry only when the failed request cannot have been charged."""
    return isinstance(err, RateLimitedError) or err.status == 503 or getattr(err, "not_sent", False)


def _retry_after(resp: httpx.Response) -> float | None:
    v = resp.headers.get("retry-after")
    try:
        return float(v) if v is not None else None
    except ValueError:
        return None


def _parse(resp: httpx.Response) -> PlanResponse:
    if resp.status_code == 200:
        return PlanResponse.model_validate(resp.json())
    try:
        body = resp.json()
    except ValueError:
        body = {"error": {"type": None, "message": resp.text[:500]}}
    raise from_response(resp.status_code, body, _retry_after(resp))


class _Base:
    def __init__(self, base_url: str, *, api_key: str | None, timeout: float, max_retries: int, backoff_base: float,
                 backoff_max: float):
        self.base_url = base_url.rstrip("/")
        self.headers = {"Authorization": f"Bearer {api_key}"} if api_key else {}
        self.timeout = timeout
        self.max_retries = max_retries
        self.backoff_base = backoff_base
        self.backoff_max = backoff_max

    def _delay(self, attempt: int, err: PlannerAPIError) -> float:
        d = min(self.backoff_max, self.backoff_base * 2 ** attempt) * (0.5 + random.random() / 2)
        if err.retry_after is not None:
            d = max(d, min(err.retry_after, self.backoff_max))
        return d

    @staticmethod
    def _body(scenario: str, max_cost_usd: float | None) -> dict[str, Any]:
        return PlanRequest(scenario=scenario, max_cost_usd=max_cost_usd).model_dump(exclude_none=True)

    @staticmethod
    def _transport_error(e: Exception) -> PlannerAPIError:
        if isinstance(e, httpx.TimeoutException):
            err: PlannerAPIError = TimeoutError(f"no answer within the client timeout; not retried, the server may "
                                                f"still be working and paying for it: {e}")
            err.not_sent = isinstance(e, httpx.ConnectTimeout)
            return err
        err = ServerError(f"connection error: {e}")
        err.not_sent = isinstance(e, httpx.ConnectError)  # never reached the server: safe to resend
        return err


class PlannerClient(_Base):
    def __init__(self, base_url: str = "http://localhost:8000", *, api_key: str | None = None, timeout: float = DEFAULT_TIMEOUT_S,
                 max_retries: int = 3, backoff_base: float = 0.5, backoff_max: float = 20.0,
                 transport: httpx.BaseTransport | None = None):
        super().__init__(base_url, api_key=api_key, timeout=timeout, max_retries=max_retries, backoff_base=backoff_base,
                         backoff_max=backoff_max)
        self._http = httpx.Client(base_url=self.base_url, headers=self.headers, timeout=timeout, transport=transport)

    def plan(self, scenario: str, max_cost_usd: float | None = None) -> PlanResponse:
        body = self._body(scenario, max_cost_usd)
        for attempt in range(self.max_retries + 1):
            try:
                return _parse(self._http.post("/v1/plan", json=body))
            except httpx.TransportError as e:
                err = self._transport_error(e)
            except PlannerAPIError as e:
                err = e
            if attempt == self.max_retries or not _safe_to_retry(err):
                raise err
            time.sleep(self._delay(attempt, err))
        raise AssertionError("unreachable")

    def health(self) -> bool:
        return self._http.get("/health").status_code == 200

    def close(self) -> None:
        self._http.close()

    def __enter__(self) -> "PlannerClient":
        return self

    def __exit__(self, *exc) -> None:
        self.close()


class AsyncPlannerClient(_Base):
    def __init__(self, base_url: str = "http://localhost:8000", *, api_key: str | None = None, timeout: float = DEFAULT_TIMEOUT_S,
                 max_retries: int = 3, backoff_base: float = 0.5, backoff_max: float = 20.0,
                 transport: httpx.AsyncBaseTransport | None = None):
        super().__init__(base_url, api_key=api_key, timeout=timeout, max_retries=max_retries, backoff_base=backoff_base,
                         backoff_max=backoff_max)
        self._http = httpx.AsyncClient(base_url=self.base_url, headers=self.headers, timeout=timeout, transport=transport)

    async def plan(self, scenario: str, max_cost_usd: float | None = None) -> PlanResponse:
        body = self._body(scenario, max_cost_usd)
        for attempt in range(self.max_retries + 1):
            try:
                return _parse(await self._http.post("/v1/plan", json=body))
            except httpx.TransportError as e:
                err = self._transport_error(e)
            except PlannerAPIError as e:
                err = e
            if attempt == self.max_retries or not _safe_to_retry(err):
                raise err
            await asyncio.sleep(self._delay(attempt, err))
        raise AssertionError("unreachable")

    async def health(self) -> bool:
        return (await self._http.get("/health")).status_code == 200

    async def aclose(self) -> None:
        await self._http.aclose()

    async def __aenter__(self) -> "AsyncPlannerClient":
        return self

    async def __aexit__(self, *exc) -> None:
        await self.aclose()

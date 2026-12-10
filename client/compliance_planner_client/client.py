"""Sync and async clients with retries.

Retried: 429, 5xx, timeouts and connection errors, with exponential backoff and
jitter, honouring ``Retry-After``. Never retried: 402 (budget) and 4xx
validation errors - retrying cannot change the answer and could spend money.
"""
from __future__ import annotations

import asyncio
import random
import time
from typing import Any

import httpx

from .errors import PlannerAPIError, RateLimitedError, ServerError, TimeoutError, from_response
from .models import PlanRequest, PlanResponse

RETRYABLE = (RateLimitedError, ServerError, TimeoutError)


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
            return TimeoutError(f"request timed out: {e}")
        return ServerError(f"connection error: {e}")


class PlannerClient(_Base):
    def __init__(self, base_url: str = "http://localhost:8000", *, api_key: str | None = None, timeout: float = 120.0,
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
            except RETRYABLE as e:
                err = e
            if attempt == self.max_retries:
                raise err
            time.sleep(self._delay(attempt, err))
        raise AssertionError("unreachable")

    def health(self) -> bool:
        return self._http.get("/healthz").status_code == 200

    def close(self) -> None:
        self._http.close()

    def __enter__(self) -> "PlannerClient":
        return self

    def __exit__(self, *exc) -> None:
        self.close()


class AsyncPlannerClient(_Base):
    def __init__(self, base_url: str = "http://localhost:8000", *, api_key: str | None = None, timeout: float = 120.0,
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
            except RETRYABLE as e:
                err = e
            if attempt == self.max_retries:
                raise err
            await asyncio.sleep(self._delay(attempt, err))
        raise AssertionError("unreachable")

    async def health(self) -> bool:
        return (await self._http.get("/healthz")).status_code == 200

    async def aclose(self) -> None:
        await self._http.aclose()

    async def __aenter__(self) -> "AsyncPlannerClient":
        return self

    async def __aexit__(self, *exc) -> None:
        await self.aclose()

"""Thin adapters for the two wire protocols we support.

We call the HTTP APIs directly with httpx instead of using vendor SDKs so that
retries, timeouts and fallbacks are controlled in exactly one place (the
router) - SDKs retry silently on their own, which breaks budget and rate-limit
accounting.
"""
from __future__ import annotations

import json
import re
from dataclasses import dataclass

import httpx

from ..config import ModelConfig
from .errors import ProviderError


@dataclass
class Completion:
    text: str
    input_tokens: int
    output_tokens: int
    model_id: str


def _retry_after(resp: httpx.Response) -> float | None:
    for h in ("retry-after", "x-ratelimit-reset-requests", "anthropic-ratelimit-requests-reset"):
        v = resp.headers.get(h)
        if v:
            try:
                return max(0.0, float(v.rstrip("s")))
            except ValueError:
                continue
    return None


_DELAY_RE = re.compile(r"retry in\s+(?:(\d+)h)?(?:(\d+)m)?(?:([\d.]+)s)?", re.I)
_RETRY_DELAY_RE = re.compile(r'"retryDelay"\s*:\s*"([\d.]+)s"')

# A 429 asking us to wait longer than this is a quota (e.g. requests/day) rather than a
# per-minute limit: retrying is pointless, so the router moves to the fallback model at once.
QUOTA_WAIT_S = 90.0


def _body_retry_after(text: str) -> float | None:
    m = _DELAY_RE.search(text)
    if m and any(m.groups()):
        h, mi, se = (float(g) if g else 0.0 for g in m.groups())
        return h * 3600 + mi * 60 + se
    m = _RETRY_DELAY_RE.search(text)
    return float(m.group(1)) if m else None


def _classify(resp: httpx.Response) -> ProviderError:
    full = resp.text
    body = " ".join(full[:400].split())
    s = resp.status_code
    if s == 429:
        wait = _retry_after(resp) or _body_retry_after(full)
        if wait is not None and wait > QUOTA_WAIT_S or "per day" in full.lower():
            return ProviderError(f"quota exhausted (retry after {wait or 0:.0f}s): {body}", kind="quota", retryable=False, retry_after=wait, status=s)
        return ProviderError(f"rate limited: {body}", kind="rate_limit", retryable=True, retry_after=wait, status=s)
    if s == 400 and ("json_validate_failed" in full or "failed to generate json" in full.lower()):
        # Provider-side JSON mode rejected the model's output (Groq does this): a bad answer, worth one more try.
        return ProviderError(f"invalid JSON output: {body}", kind="bad_output", retryable=True, status=s)
    if s == 413:
        # Request larger than the provider allows (e.g. Groq free-tier TPM). Retrying cannot help; fall back.
        return ProviderError(f"request too large for this model/tier: {body}", kind="client", retryable=False, status=s)
    if s in (401, 403):
        return ProviderError(f"auth failed ({s}): {body}", kind="auth", retryable=False, status=s)
    if s == 408 or s >= 500 or s == 529:
        return ProviderError(f"server error {s}: {body}", kind="server", retryable=True, retry_after=_retry_after(resp), status=s)
    return ProviderError(f"request rejected {s}: {body}", kind="client", retryable=False, status=s)


class Provider:
    def __init__(self, cfg: ModelConfig, client: httpx.AsyncClient):
        self.cfg = cfg
        self.client = client

    async def complete(self, system: str, user: str, max_tokens: int, json_mode: bool) -> Completion:
        raise NotImplementedError

    async def _post(self, url: str, headers: dict, payload: dict) -> dict:
        try:
            resp = await self.client.post(url, headers=headers, json=payload, timeout=self.cfg.timeout_s)
        except httpx.TimeoutException as e:
            raise ProviderError(f"timeout after {self.cfg.timeout_s}s", kind="timeout", retryable=True) from e
        except httpx.TransportError as e:
            raise ProviderError(f"connection error: {e!r}", kind="server", retryable=True) from e
        if resp.status_code != 200:
            raise _classify(resp)
        try:
            return resp.json()
        except json.JSONDecodeError as e:
            raise ProviderError("provider returned non-JSON body", kind="server", retryable=True) from e


class OpenAIProvider(Provider):
    """OpenAI Chat Completions protocol (OpenAI, OpenRouter, Groq, Together, vLLM, Ollama, ...)."""

    async def complete(self, system: str, user: str, max_tokens: int, json_mode: bool) -> Completion:
        headers = {"Content-Type": "application/json"}
        if self.cfg.api_key:
            headers["Authorization"] = f"Bearer {self.cfg.api_key}"
        payload = {
            "model": self.cfg.model,
            "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}],
            "max_tokens": max_tokens,
            "temperature": 0,
            **self.cfg.extra_body,
        }
        if json_mode and "response_format" not in self.cfg.extra_body:
            payload["response_format"] = {"type": "json_object"}
        data = await self._post(f"{self.cfg.base_url}/chat/completions", headers, payload)
        try:
            msg = data["choices"][0]["message"]
            text = msg.get("content") or ""
        except (KeyError, IndexError, TypeError) as e:
            raise ProviderError(f"unexpected response shape: {str(data)[:200]}", kind="server", retryable=True) from e
        usage = data.get("usage") or {}
        prompt_t = int(usage.get("prompt_tokens") or 0)
        completion_t = int(usage.get("completion_tokens") or 0)
        # Some OpenAI-compatible servers (e.g. Gemini) leave reasoning/"thinking" tokens out of
        # completion_tokens but include them in total_tokens. They are billed as output, so
        # count them, otherwise cost per answer is under-reported several times over.
        total_t = int(usage.get("total_tokens") or 0)
        reasoning_t = int(((usage.get("completion_tokens_details") or {}).get("reasoning_tokens")) or 0)
        output_t = max(completion_t, total_t - prompt_t, completion_t + reasoning_t if reasoning_t > completion_t else 0)
        return Completion(text=text, input_tokens=prompt_t, output_tokens=output_t, model_id=self.cfg.id)


class AnthropicProvider(Provider):
    """Anthropic Messages API."""

    async def complete(self, system: str, user: str, max_tokens: int, json_mode: bool) -> Completion:
        headers = {
            "Content-Type": "application/json",
            "anthropic-version": "2023-06-01",
            "x-api-key": self.cfg.api_key or "",
        }
        payload = {
            "model": self.cfg.model,
            "system": system,
            "messages": [{"role": "user", "content": user}],
            "max_tokens": max_tokens,
            "temperature": 0,
            **self.cfg.extra_body,
        }
        data = await self._post(f"{self.cfg.base_url}/messages", headers, payload)
        text = "".join(b.get("text", "") for b in data.get("content", []) if b.get("type") == "text")
        usage = data.get("usage") or {}
        return Completion(
            text=text,
            input_tokens=int(usage.get("input_tokens") or 0),
            output_tokens=int(usage.get("output_tokens") or 0),
            model_id=self.cfg.id,
        )


def make_provider(cfg: ModelConfig, client: httpx.AsyncClient) -> Provider:
    return {"openai": OpenAIProvider, "anthropic": AnthropicProvider}[cfg.api](cfg, client)

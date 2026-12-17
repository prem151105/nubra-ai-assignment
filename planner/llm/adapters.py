"""Model adapters: one class per wire protocol, behind one interface.

The rest of the code never knows which provider it talks to. ``models.yaml`` names a protocol
in ``api:``; ``ADAPTERS`` maps that name to an adapter class. An adapter only translates:

* ``build_request``  - (system prompt, user prompt, limits) -> URL, headers, JSON body
* ``parse_response`` - provider JSON -> text + input/output token counts

Sending the request, timeouts and turning HTTP errors into typed ``ProviderError``s are shared
(``ModelAdapter.complete``). Retries, fallback, rate limits and cost live in the router, in one
place; we call the HTTP APIs with httpx rather than vendor SDKs, because SDKs retry on their own
and would break budget and rate-limit accounting.

To support a new protocol: subclass ``ModelAdapter``, implement the two methods, decorate the
class with ``@register("name")``, and use ``api: name`` in ``models.yaml``.
"""
from __future__ import annotations

import json
import logging
import re
from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import TYPE_CHECKING

import httpx

from .errors import ProviderError

if TYPE_CHECKING:
    from ..config import ModelConfig

log = logging.getLogger("planner.adapters")


@dataclass
class Completion:
    text: str
    input_tokens: int
    output_tokens: int
    model_id: str


@dataclass
class Request:
    url: str
    headers: dict
    payload: dict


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


ADAPTERS: dict[str, type["ModelAdapter"]] = {}


def register(api: str):
    """Class decorator: make an adapter available as ``api: <name>`` in models.yaml."""
    def deco(cls: type[ModelAdapter]) -> type[ModelAdapter]:
        ADAPTERS[api] = cls
        return cls
    return deco


class ModelAdapter(ABC):
    """One configured model, spoken to through one protocol."""

    def __init__(self, cfg: ModelConfig, client: httpx.AsyncClient):
        self.cfg = cfg
        self.client = client
        self._dead_keys: set[str] = set()  # keys rejected (401/403) or out of quota
        self._turn = -1  # round-robin position over the live keys (first call uses the first key)
        # Optional request fields this model has rejected; learned from its 400 errors (see relax).
        self.dropped: set[str] = set()
        self.max_tokens_field = "max_tokens"

    @property
    def live_keys(self) -> list[str]:
        return [k for k in self.cfg.api_keys if k not in self._dead_keys]

    @property
    def api_key(self) -> str | None:
        """The first configured key that has not failed (None: none set, or all failed)."""
        keys = self.live_keys
        return keys[0] if keys else None

    def _next_key(self, tried: set[str]) -> str | None:
        """Round-robin over live keys not yet tried for this call. Several keys (e.g. several
        accounts of one provider) share the load, so each account's limits apply to its share."""
        keys = [k for k in self.live_keys if k not in tried]
        if not keys:
            return None
        self._turn += 1
        return keys[self._turn % len(keys)]

    @abstractmethod
    def build_request(self, system: str, user: str, max_tokens: int, json_mode: bool, key: str | None = None) -> Request:
        """The provider-specific HTTP request for one chat turn, authenticated with ``key``."""

    @abstractmethod
    def parse_response(self, data: dict) -> tuple[str, int, int]:
        """(text, input tokens, output tokens) from the provider's JSON response."""

    def relax(self, error: str, payload: dict) -> bool:
        """Some models refuse optional fields (newer reasoning models reject ``temperature``, or want
        ``max_completion_tokens`` instead of ``max_tokens``). Given a 400 error, drop or rename the
        field it names and return True so the call is retried. Learned once per model."""
        e = error.lower()
        if "max_tokens" in e and self.max_tokens_field == "max_tokens" and "max_tokens" in payload and (
                "max_completion_tokens" in e or "not supported" in e or "unsupported" in e):
            self.max_tokens_field = "max_completion_tokens"
            return True
        for name in ("temperature", "response_format", "top_p"):
            if name in payload and name not in self.dropped and name in e:
                self.dropped.add(name)
                return True
        return False

    def _optional(self, payload: dict) -> dict:
        for name in self.dropped:
            payload.pop(name, None)
        return payload

    async def complete(self, system: str, user: str, max_tokens: int, json_mode: bool) -> Completion:
        relaxed, tried = 0, set()
        key = self._next_key(tried)
        while True:
            req = self.build_request(system, user, max_tokens, json_mode, key)
            try:
                data = await self._post(req)
                break
            except ProviderError as e:
                # Rate limited on this key: the same call goes to the next key at once, if any.
                if e.kind == "rate_limit" and key is not None:
                    tried.add(key)
                    nxt = self._next_key(tried)
                    if nxt is not None:
                        log.info("model %s: key rate limited; trying another key", self.cfg.id)
                        key = nxt
                        continue
                if e.status == 400 and relaxed < 3 and self.relax(str(e), req.payload):
                    relaxed += 1
                    log.warning("model %s rejected a request field; retrying without it (%s)", self.cfg.id,
                                sorted(self.dropped) or self.max_tokens_field)
                    continue
                # A bad or exhausted key: switch to the model's next key, if it has one.
                if e.kind in ("auth", "quota") and key is not None:
                    self._dead_keys.add(key)
                    tried.add(key)
                    nxt = self._next_key(tried)
                    if nxt is not None:
                        log.warning("model %s: key %d of %d failed (%s); trying the next key", self.cfg.id,
                                    len(self._dead_keys), len(self.cfg.api_keys), e.kind)
                        key = nxt
                        continue
                raise
        try:
            text, in_tok, out_tok = self.parse_response(data)
        except (KeyError, IndexError, TypeError, AttributeError) as e:
            raise ProviderError(f"unexpected response shape: {str(data)[:200]}", kind="server", retryable=True) from e
        return Completion(text=text, input_tokens=in_tok, output_tokens=out_tok, model_id=self.cfg.id)

    async def _post(self, req: Request) -> dict:
        try:
            resp = await self.client.post(req.url, headers=req.headers, json=req.payload, timeout=self.cfg.timeout_s)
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


@register("openai")
class OpenAICompatibleAdapter(ModelAdapter):
    """OpenAI Chat Completions: OpenAI, Gemini, Groq, OpenRouter, Together, NVIDIA NIM, vLLM, Ollama, ..."""

    def build_request(self, system, user, max_tokens, json_mode, key=None) -> Request:
        headers = {"Content-Type": "application/json"}
        key = key or self.api_key
        if key:  # local servers such as Ollama need no key
            headers["Authorization"] = f"Bearer {key}"
        payload = {
            "model": self.cfg.model,
            "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}],
            self.max_tokens_field: max_tokens,
            "temperature": 0,
            **self.cfg.extra_body,
        }
        if json_mode and "response_format" not in self.cfg.extra_body:
            payload["response_format"] = {"type": "json_object"}
        return Request(f"{self.cfg.base_url}/chat/completions", headers, self._optional(payload))

    def parse_response(self, data):
        text = data["choices"][0]["message"].get("content") or ""
        usage = data.get("usage") or {}
        prompt_t = int(usage.get("prompt_tokens") or 0)
        completion_t = int(usage.get("completion_tokens") or 0)
        # Some OpenAI-compatible servers (e.g. Gemini) leave reasoning/"thinking" tokens out of
        # completion_tokens but include them in total_tokens. They are billed as output, so
        # count them, otherwise cost per answer is under-reported several times over.
        total_t = int(usage.get("total_tokens") or 0)
        reasoning_t = int(((usage.get("completion_tokens_details") or {}).get("reasoning_tokens")) or 0)
        output_t = max(completion_t, total_t - prompt_t, completion_t + reasoning_t if reasoning_t > completion_t else 0)
        return text, prompt_t, output_t


@register("anthropic")
class AnthropicAdapter(ModelAdapter):
    """Anthropic Messages API: the system prompt is a top-level field, the key goes in x-api-key."""

    def build_request(self, system, user, max_tokens, json_mode, key=None) -> Request:
        base = self.cfg.base_url if self.cfg.base_url.endswith("/v1") else f"{self.cfg.base_url}/v1"
        headers = {"Content-Type": "application/json", "anthropic-version": "2023-06-01", "x-api-key": key or self.api_key or ""}
        payload = {
            "model": self.cfg.model,
            "system": system,
            "messages": [{"role": "user", "content": user}],
            "max_tokens": max_tokens,
            "temperature": 0,
            **self.cfg.extra_body,
        }
        # No JSON mode in this API: the prompt asks for JSON and the router validates it.
        return Request(f"{base}/messages", headers, self._optional(payload))

    def parse_response(self, data):
        text = "".join(b.get("text", "") for b in data.get("content", []) if b.get("type") == "text")
        usage = data.get("usage") or {}
        return text, int(usage.get("input_tokens") or 0), int(usage.get("output_tokens") or 0)


def make_adapter(cfg: ModelConfig, client: httpx.AsyncClient) -> ModelAdapter:
    return ADAPTERS[cfg.api](cfg, client)

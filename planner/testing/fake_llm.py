"""A deterministic fake LLM speaking the OpenAI Chat Completions protocol.

Used by the test-suite (in-process, via httpx.MockTransport) and by the load /
failure experiments (as a real HTTP server: ``python -m planner.testing.fake_llm``).

It recognises which pipeline step is calling from the system prompt and answers
with well-formed JSON built from the prompt itself (the draft quotes the first
words of the first excerpts verbatim, so citations verify).

Failure injection (env vars or constructor args):
  FAKE_LATENCY_MS     mean latency per call (default 50)
  FAKE_ERROR_RATE     share of calls answered with HTTP 500
  FAKE_429_RATE       share of calls answered with HTTP 429 (Retry-After: 1)
  FAKE_TIMEOUT_RATE   share of calls that hang for FAKE_HANG_S seconds
  FAKE_RPM            if set, the server enforces this requests/minute limit and
                      counts every violation (proves the client limiter works)
"""
from __future__ import annotations

import asyncio
import json
import os
import random
import re
import time
from collections import deque
from dataclasses import dataclass, field

import httpx
from fastapi import FastAPI, Request  # module level: postponed annotations are resolved from here
from fastapi.responses import JSONResponse


def _first_words(text: str, n: int = 14) -> str:
    words = text.split()
    return " ".join(words[:n])


def fake_answer(system: str, user: str) -> str:
    s = system.lower()
    if "plan the document search" in s:
        return json.dumps({"actors": ["broker"], "activities": ["offer api"],
                           "search_queries": ["static ip api key", "algo registration exchange", "two factor authentication"]})
    if "compliance planner" in s:
        blocks = re.findall(r"\[(C\d+)\] document: (\S+) \| page: (\d+) \|[^\n]*\n(.+?)(?=\n\n\[C\d+\]|\Z)", user, re.S)
        plan = []
        for ref, doc, page, body in blocks[:3]:
            plan.append({"step": f"Comply with the requirement in {doc} page {page}", "why": "Required by the cited text.",
                         "citations": [{"chunk": ref, "document": doc, "page": int(page), "quote": _first_words(body)}]})
        return json.dumps({"plan": plan, "not_allowed": [], "open_questions": [{"question": "Anything not covered?", "why_unclear": "Fake model."}],
                           "documents_relied_on": []})
    if "strict fact checker" in s:
        n = len(re.findall(r"^Claim \d+:", user, re.M))
        return json.dumps({"verdicts": [{"id": i + 1, "verdict": "supported", "reason": "fake"} for i in range(n)]})
    if "you grade answers" in s:
        n_k = len(re.findall(r"^\d+\. \[", user, re.M))
        n_c = len(re.findall(r"^Claim \d+:", user, re.M))
        return json.dumps({"key_points": [{"id": i + 1, "covered": i % 2 == 0} for i in range(n_k)],
                           "claims": [{"id": i + 1, "supported": True} for i in range(n_c)]})
    return json.dumps({"ok": True})


@dataclass
class FakeLLM:
    latency_ms: float = float(os.environ.get("FAKE_LATENCY_MS", "50"))
    error_rate: float = float(os.environ.get("FAKE_ERROR_RATE", "0"))
    rate_429: float = float(os.environ.get("FAKE_429_RATE", "0"))
    timeout_rate: float = float(os.environ.get("FAKE_TIMEOUT_RATE", "0"))
    hang_s: float = float(os.environ.get("FAKE_HANG_S", "30"))
    rpm: int | None = int(os.environ["FAKE_RPM"]) if os.environ.get("FAKE_RPM") else None
    seed: int = 7
    stats: dict = field(default_factory=lambda: {"requests": 0, "ok": 0, "e500": 0, "e429": 0, "hangs": 0,
                                                 "rpm_violations": 0, "max_inflight": 0, "inflight": 0})
    _windows: dict = field(default_factory=dict)

    def __post_init__(self):
        self.rng = random.Random(self.seed)

    def _rpm_check(self, model: str) -> bool:
        """Provider-side limit, per model, over a sliding 60 s window (as strict as real providers)."""
        if not self.rpm:
            return True
        w = self._windows.setdefault(model, deque())
        now = time.monotonic()
        while w and now - w[0] >= 60:
            w.popleft()
        if len(w) >= self.rpm:
            return False
        w.append(now)
        return True

    async def handle(self, body: dict) -> tuple[int, dict, dict]:
        st = self.stats
        st["requests"] += 1
        st["inflight"] += 1
        st["max_inflight"] = max(st["max_inflight"], st["inflight"])
        try:
            if not self._rpm_check(str(body.get("model"))):
                st["rpm_violations"] += 1
                st["e429"] += 1
                return 429, {"error": {"message": "rpm exceeded"}}, {"retry-after": "1"}
            r = self.rng.random()
            if r < self.timeout_rate:
                st["hangs"] += 1
                await asyncio.sleep(self.hang_s)
            elif r < self.timeout_rate + self.error_rate:
                st["e500"] += 1
                return 500, {"error": {"message": "injected server error"}}, {}
            elif r < self.timeout_rate + self.error_rate + self.rate_429:
                st["e429"] += 1
                return 429, {"error": {"message": "injected rate limit"}}, {"retry-after": "1"}
            await asyncio.sleep(self.latency_ms / 1000 * (0.5 + self.rng.random()))
            msgs = body.get("messages", [])
            system = next((m["content"] for m in msgs if m["role"] == "system"), "")
            user = next((m["content"] for m in msgs if m["role"] == "user"), "")
            text = fake_answer(system, user)
            pt, ct = len(system + user) // 4, len(text) // 4
            st["ok"] += 1
            return 200, {"choices": [{"message": {"role": "assistant", "content": text}, "finish_reason": "stop"}],
                         "usage": {"prompt_tokens": pt, "completion_tokens": ct, "total_tokens": pt + ct}}, {}
        finally:
            st["inflight"] -= 1

    def transport(self) -> httpx.MockTransport:
        """In-process transport for tests."""

        async def handler(request: httpx.Request) -> httpx.Response:
            status, body, headers = await self.handle(json.loads(request.content))
            return httpx.Response(status, json=body, headers=headers)

        return httpx.MockTransport(handler)


def create_app(fake: FakeLLM | None = None):

    fake = fake or FakeLLM()
    app = FastAPI(title="fake-llm")

    @app.post("/v1/chat/completions")
    async def chat(req: Request):
        status, body, headers = await fake.handle(await req.json())
        return JSONResponse(body, status_code=status, headers=headers)

    @app.get("/stats")
    async def stats():
        return fake.stats

    @app.post("/reset")
    async def reset():
        for k in fake.stats:
            fake.stats[k] = 0
        fake._window.clear()
        return fake.stats

    return app


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(create_app(), host="0.0.0.0", port=int(os.environ.get("FAKE_PORT", "9000")))

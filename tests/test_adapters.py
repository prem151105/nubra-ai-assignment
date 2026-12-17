"""Adapters (one per wire protocol) and the resilience rules around them."""
import asyncio
import json

import httpx
import pytest

from conftest import make_model
from planner.config import load_env_file
from planner.llm.adapters import ADAPTERS, AnthropicAdapter, OpenAICompatibleAdapter, make_adapter
from planner.llm.errors import BudgetExceeded
from planner.llm.limits import CostLedger, RequestBudget, UsageTracker
from planner.llm.router import Router

OK = {"choices": [{"message": {"content": '{"ok": true}'}}], "usage": {"prompt_tokens": 100, "completion_tokens": 10}}


def capture(status=200, body=OK, seen=None):
    async def handler(request: httpx.Request):
        if seen is not None:
            seen.append(request)
        b = body(request) if callable(body) else body
        return httpx.Response(status, json=b)
    return httpx.MockTransport(handler)


def complete(adapter):
    return asyncio.run(adapter.complete("SYSTEM", "USER", 50, True))


def test_registry_maps_api_names_to_adapters():
    assert ADAPTERS == {"openai": OpenAICompatibleAdapter, "anthropic": AnthropicAdapter}
    assert isinstance(make_adapter(make_model("a"), httpx.AsyncClient()), OpenAICompatibleAdapter)


def test_openai_request_and_usage(monkeypatch):
    monkeypatch.setenv("K", "sk-test")
    seen = []
    a = OpenAICompatibleAdapter(make_model("a", key_env="K"), httpx.AsyncClient(transport=capture(seen=seen)))
    out = complete(a)
    req = seen[0]
    body = json.loads(req.content)
    assert str(req.url) == "http://a.test/v1/chat/completions"
    assert req.headers["authorization"] == "Bearer sk-test"
    assert body["messages"][0] == {"role": "system", "content": "SYSTEM"}
    assert body["response_format"] == {"type": "json_object"}
    assert (out.text, out.input_tokens, out.output_tokens) == ('{"ok": true}', 100, 10)


def test_keyless_endpoint_sends_no_auth_header():
    seen = []
    a = OpenAICompatibleAdapter(make_model("ollama"), httpx.AsyncClient(transport=capture(seen=seen)))
    complete(a)
    assert "authorization" not in seen[0].headers


def test_anthropic_request_and_usage(monkeypatch):
    monkeypatch.setenv("AK", "ant-test")
    seen = []
    reply = {"content": [{"type": "text", "text": "hello"}], "usage": {"input_tokens": 7, "output_tokens": 3}}
    m = make_model("claude", api="anthropic", key_env="AK")
    a = AnthropicAdapter(m, httpx.AsyncClient(transport=capture(body=reply, seen=seen)))
    out = complete(a)
    req = seen[0]
    body = json.loads(req.content)
    assert str(req.url) == "http://claude.test/v1/messages"
    assert req.headers["x-api-key"] == "ant-test" and req.headers["anthropic-version"]
    assert body["system"] == "SYSTEM" and body["messages"] == [{"role": "user", "content": "USER"}]
    assert (out.text, out.input_tokens, out.output_tokens) == ("hello", 7, 3)


def test_bad_key_rotates_to_the_next_key(monkeypatch):
    monkeypatch.setenv("K1", "dead")
    monkeypatch.setenv("K2", "good")
    seen = []

    def body(request):
        return OK if request.headers["authorization"] == "Bearer good" else {"error": "invalid key"}

    async def handler(request):
        seen.append(request.headers["authorization"])
        return httpx.Response(200 if request.headers["authorization"] == "Bearer good" else 401, json=body(request))

    m = make_model("a", key_envs=("K1", "K2"))
    a = OpenAICompatibleAdapter(m, httpx.AsyncClient(transport=httpx.MockTransport(handler)))
    assert complete(a).text == '{"ok": true}'
    assert seen == ["Bearer dead", "Bearer good"]
    complete(a)
    assert seen[-1] == "Bearer good"  # the dead key is not tried again


def test_all_keys_dead_falls_back_to_the_next_model(monkeypatch):
    monkeypatch.setenv("K1", "dead")

    async def handler(request):
        if request.url.host.startswith("a."):
            return httpx.Response(401, json={"error": "invalid key"})
        return httpx.Response(200, json=OK)

    models = {"a": make_model("a", key_envs=("K1",)), "b": make_model("b")}
    r = Router(models, CostLedger(), transport=httpx.MockTransport(handler))
    comp = asyncio.run(r.call(step="draft", chain=["a", "b"], system="s", user="u", max_tokens=50, json_mode=True,
                              budget=None, usage=UsageTracker()))
    assert comp.model_id == "b"


def test_a_model_too_expensive_for_the_cap_is_skipped_not_fatal():
    """Fallback order is by quality, not price: a pricey fallback must not end the request."""
    models = {"pricey": make_model("pricey", price=(1000.0, 1000.0)), "cheap": make_model("cheap", price=(0.1, 0.1))}
    r = Router(models, CostLedger(), transport=capture())
    usage = UsageTracker()
    comp = asyncio.run(r.call(step="draft", chain=["pricey", "cheap"], system="s", user="u", max_tokens=50,
                              json_mode=True, budget=RequestBudget(cap=0.01), usage=usage))
    assert comp.model_id == "cheap"
    with pytest.raises(BudgetExceeded):  # nothing fits: still a clean 402, before any call
        asyncio.run(r.call(step="draft", chain=["pricey"], system="s", user="u", max_tokens=50, json_mode=True,
                           budget=RequestBudget(cap=0.01), usage=UsageTracker()))


def test_max_concurrent_caps_calls_in_flight():
    inflight, peak = 0, 0

    async def handler(request):
        nonlocal inflight, peak
        inflight += 1
        peak = max(peak, inflight)
        await asyncio.sleep(0.02)
        inflight -= 1
        return httpx.Response(200, json=OK)

    models = {"a": make_model("a", max_concurrent=3)}
    r = Router(models, CostLedger(), transport=httpx.MockTransport(handler))

    async def main():
        await asyncio.gather(*[r.call(step="draft", chain=["a"], system="s", user="u", max_tokens=50, json_mode=True,
                                      budget=None, usage=UsageTracker()) for _ in range(12)])
    asyncio.run(main())
    assert peak == 3


def test_env_file_fills_missing_variables_only(tmp_path, monkeypatch):
    f = tmp_path / ".env"
    f.write_text("# comment\nNEW_KEY=abc  # trailing\nSET_KEY=from-file\nEMPTY=\n", encoding="utf-8")
    monkeypatch.delenv("NEW_KEY", raising=False)
    monkeypatch.setenv("SET_KEY", "from-shell")
    load_env_file(f)
    import os
    assert os.environ["NEW_KEY"] == "abc" and os.environ["SET_KEY"] == "from-shell" and "EMPTY" not in os.environ
    monkeypatch.delenv("NEW_KEY")


def test_several_keys_share_the_load_and_a_rate_limited_key_hands_over(monkeypatch):
    """Keys of several accounts: calls rotate across them; a 429 on one key moves the call to the next."""
    for i in (1, 2, 3):
        monkeypatch.setenv(f"K{i}", f"key{i}")
    used = []

    async def handler(request):
        key = request.headers["authorization"].split()[-1]
        used.append(key)
        if key == "key2":
            return httpx.Response(429, json={"error": "rate limited"})
        return httpx.Response(200, json=OK)

    a = OpenAICompatibleAdapter(make_model("a", key_envs=("K1", "K2", "K3")),
                                httpx.AsyncClient(transport=httpx.MockTransport(handler)))
    for _ in range(4):
        complete(a)
    assert {"key1", "key3"} <= set(used)                    # load spread over the accounts
    assert all(u != "key2" or used[i + 1] != "key2" for i, u in enumerate(used[:-1]))  # 429 -> next key, same call
    assert "key2" in used and len([u for u in used if u != "key2"]) == 4


def test_max_concurrent_counts_per_key(monkeypatch):
    for i in (1, 2, 3):
        monkeypatch.setenv(f"K{i}", f"key{i}")
    r = Router({"a": make_model("a", key_envs=("K1", "K2", "K3"), max_concurrent=4)}, CostLedger())
    assert r.slots["a"]._value == 12

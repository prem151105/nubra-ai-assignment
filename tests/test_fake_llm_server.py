"""The fake provider as an HTTP server, as `docker compose --profile fake up` runs it."""
from fastapi.testclient import TestClient

from planner.testing.fake_llm import create_app


def test_chat_completions_accepts_a_json_body():
    r = TestClient(create_app()).post("/v1/chat/completions", json={
        "model": "fake-small", "messages": [{"role": "user", "content": "hello"}]})
    assert r.status_code == 200, r.text
    assert r.json()["choices"][0]["message"]["content"]

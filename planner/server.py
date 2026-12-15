"""HTTP service: POST /v1/plan.

Run:  uvicorn planner.server:app --host 0.0.0.0 --port 8000
"""
from __future__ import annotations

import asyncio
import logging
import os
from contextlib import asynccontextmanager

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from starlette.exceptions import HTTPException as StarletteHTTPException

from .llm.errors import BudgetExceeded, PlannerError
from .runtime import Runtime, build_runtime
from .schemas import PlanRequest, PlanResponse

log = logging.getLogger("planner.server")
logging.basicConfig(level=os.environ.get("LOG_LEVEL", "INFO"), format="%(asctime)s %(levelname)s %(name)s: %(message)s")


def _error(status: int, type_: str, message: str, headers: dict | None = None) -> JSONResponse:
    return JSONResponse({"error": {"type": type_, "message": message}}, status_code=status, headers=headers)


def _name_relied_on(answer: dict) -> list[dict]:
    """Plan steps with each "relied on X, not Y" note added to the ``why`` of the step that cites X.

    The assignment fixes the response fields, and the answer must still say which document won a conflict.
    """
    plan = [dict(p) for p in answer["plan"]]
    for note in answer.get("documents_relied_on", []):
        step = next((p for p in plan if any(c["document"] == note["document"] for c in p["citations"])), None)
        if step is None or not note["instead_of"]:
            continue  # every citation already names its document
        reason = f": {note['reason'].rstrip('.')}" if note["reason"] else ""
        step["why"] = f"{step['why']} [Relied on {note['document']}, not {note['instead_of']}{reason}.]".strip()
    return plan


def create_app(runtime_factory=build_runtime) -> FastAPI:
    state: dict[str, Runtime] = {}
    # Bound concurrent pipelines; beyond this requests queue instead of piling onto providers.
    max_inflight = int(os.environ.get("PLANNER_MAX_CONCURRENCY", "64"))
    gate = asyncio.Semaphore(max_inflight)

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        state["rt"] = runtime_factory()
        log.info("planner ready: %d chunks, budget=%s", len(state["rt"].corpus.chunks), state["rt"].ledger.total_budget)
        yield
        await state["rt"].aclose()

    app = FastAPI(title="Compliance Planner", version="1.0.0", lifespan=lifespan)

    @app.exception_handler(PlannerError)
    async def planner_error(_: Request, exc: PlannerError):
        headers = {"Retry-After": "5"} if exc.status in (429, 503) else None
        resp = _error(exc.status, exc.type, exc.message, headers)
        if exc.usage:
            body = {"error": {"type": exc.type, "message": exc.message}, "usage": exc.usage}
            resp = JSONResponse(body, status_code=exc.status, headers=headers)
        return resp

    @app.exception_handler(RequestValidationError)
    async def validation_error(_: Request, exc: RequestValidationError):
        msg = "; ".join(f"{'.'.join(str(x) for x in e['loc'][1:])}: {e['msg']}" for e in exc.errors())
        return _error(422, "invalid_request", msg or "invalid request body")

    @app.exception_handler(StarletteHTTPException)
    async def http_error(_: Request, exc: StarletteHTTPException):
        # Unknown path (404), wrong method (405), ...: same error shape as everything else.
        types = {404: "not_found", 405: "method_not_allowed"}
        return _error(exc.status_code, types.get(exc.status_code, "invalid_request"), str(exc.detail), exc.headers)

    @app.exception_handler(Exception)
    async def unhandled(_: Request, exc: Exception):
        log.exception("unhandled error")
        return _error(500, "internal_error", "internal server error")

    @app.get("/health")
    @app.get("/healthz")
    async def healthz():
        return {"status": "ok"}

    @app.get("/v1/usage")
    async def usage():
        """Process-wide spend and token totals (exact under concurrency)."""
        return state["rt"].ledger.snapshot()

    @app.post("/v1/plan", response_model=PlanResponse, responses={402: {}, 422: {}, 429: {}, 502: {}, 504: {}})
    async def plan(req: PlanRequest):
        rt = state["rt"]
        cap = req.max_cost_usd
        if rt.default_request_cap is not None:
            cap = min(cap, rt.default_request_cap) if cap is not None else rt.default_request_cap
        async with gate:
            result = await rt.pipeline.run(req.scenario, max_cost_usd=cap)
        a = result.answer
        return {
            "plan": _name_relied_on(a),
            "not_allowed": a["not_allowed"],
            "open_questions": a["open_questions"],
            "usage": {
                "cost_usd": round(result.usage.cost, 6),
                "input_tokens": result.usage.input_tokens,
                "output_tokens": result.usage.output_tokens,
                "latency_ms": int(result.latency_ms),
                "models": result.models,
            },
        }

    return app


app = create_app()

__all__ = ["app", "create_app", "BudgetExceeded"]

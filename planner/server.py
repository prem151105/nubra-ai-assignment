"""HTTP service: POST /v1/plan.

Run:  uvicorn planner.server:app --host 0.0.0.0 --port 8000
"""
from __future__ import annotations

import asyncio
import contextvars
import logging
import os
import uuid
from contextlib import asynccontextmanager

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from starlette.exceptions import HTTPException as StarletteHTTPException

from .llm.errors import BudgetExceeded, PlannerError, UpstreamTimeout
from .llm.limits import UsageTracker
from .runtime import Runtime, build_runtime
from .schemas import PlanRequest, PlanResponse

log = logging.getLogger("planner.server")

# Every log line written while a request is being handled carries its ID, so one request can be
# followed through retrieval, each model call, retries and fallbacks.
request_id: contextvars.ContextVar[str] = contextvars.ContextVar("request_id", default="-")


class _RequestIdFilter(logging.Filter):
    def filter(self, record: logging.LogRecord) -> bool:
        record.request_id = request_id.get()
        return True


_handler = logging.StreamHandler()
_handler.addFilter(_RequestIdFilter())
_handler.setFormatter(logging.Formatter("%(asctime)s %(levelname)s [%(request_id)s] %(name)s: %(message)s"))
logging.basicConfig(level=os.environ.get("LOG_LEVEL", "INFO"), handlers=[_handler])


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
    # Hard ceiling on one request's wall time, whatever providers do (hung connections, long
    # fallback chains). Cancelling releases its budget reservations.
    deadline_s = float(os.environ.get("PLANNER_REQUEST_TIMEOUT_S", "600"))

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        state["rt"] = runtime_factory()
        log.info("planner ready: %d chunks, budget=%s", len(state["rt"].corpus.chunks), state["rt"].ledger.total_budget)
        yield
        await state["rt"].aclose()

    app = FastAPI(title="Compliance Planner", version="1.0.0", lifespan=lifespan)

    @app.middleware("http")
    async def add_request_id(request: Request, call_next):
        rid = request.headers.get("x-request-id") or uuid.uuid4().hex[:12]
        token = request_id.set(rid)
        try:
            response = await call_next(request)
        finally:
            request_id.reset(token)
        response.headers["X-Request-ID"] = rid
        return response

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

    @app.get("/v1/models")
    async def models():
        """Configured models (no keys) and the model chain used for each step."""
        rt = state["rt"]
        return {
            "models": [{"id": m.id, "api": m.api, "model": m.model, "key_set": bool(m.api_keys) or not m.needs_key,
                        "price_per_million_tokens": {"input": m.price.input, "output": m.price.output},
                        "limits": {"requests_per_minute": m.limits.requests_per_minute,
                                   "tokens_per_minute": m.limits.tokens_per_minute}}
                       for m in rt.pipeline.models.values()],
            "steps": {step: sel.chain if sel.model != "skip" else [] for step, sel in rt.pipeline.selection.items()},
        }

    @app.get("/v1/usage")
    async def usage():
        """Process-wide spend and token totals (exact under concurrency)."""
        return state["rt"].ledger.snapshot()

    @app.post("/v1/plan", response_model=PlanResponse, responses={402: {}, 422: {}, 429: {}, 502: {}, 503: {}, 504: {}})
    async def plan(req: PlanRequest):
        rt = state["rt"]
        cap = req.max_cost_usd
        if rt.default_request_cap is not None:
            cap = min(cap, rt.default_request_cap) if cap is not None else rt.default_request_cap
        async with gate:
            usage = UsageTracker()
            t0 = asyncio.get_running_loop().time()
            try:
                result = await asyncio.wait_for(rt.pipeline.run(req.scenario, max_cost_usd=cap, usage=usage), deadline_s)
            except asyncio.TimeoutError:
                err = UpstreamTimeout(f"no answer within PLANNER_REQUEST_TIMEOUT_S={deadline_s:.0f}s")
                # What the cancelled calls cost is reported, so per-request costs add up to the ledger.
                err.usage = {"cost_usd": round(usage.cost, 6), "input_tokens": usage.input_tokens,
                             "output_tokens": usage.output_tokens,
                             "latency_ms": int((asyncio.get_running_loop().time() - t0) * 1000)}
                raise err from None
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

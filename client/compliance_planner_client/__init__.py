"""Client for the Compliance Planner API.

    from compliance_planner_client import PlannerClient
    with PlannerClient("http://localhost:8000") as c:
        resp = c.plan("A broker wants to offer API trading to retail clients.", max_cost_usd=0.05)
        for step in resp.plan:
            print(step.step, [f"{x.document} p{x.page}" for x in step.citations])
"""
from .client import AsyncPlannerClient, PlannerClient
from .errors import (
    BudgetExceededError,
    InvalidRequestError,
    PlannerAPIError,
    RateLimitedError,
    ServerError,
    TimeoutError,
)
from .models import Citation, ModelUse, NotAllowed, OpenQuestion, PlanRequest, PlanResponse, PlanStep, RelianceNote, Usage

__all__ = [
    "PlannerClient", "AsyncPlannerClient",
    "PlannerAPIError", "BudgetExceededError", "RateLimitedError", "TimeoutError", "ServerError", "InvalidRequestError",
    "PlanRequest", "PlanResponse", "PlanStep", "Citation", "NotAllowed", "OpenQuestion", "RelianceNote", "Usage", "ModelUse",
]

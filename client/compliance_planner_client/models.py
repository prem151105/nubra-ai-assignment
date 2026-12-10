from __future__ import annotations

from pydantic import BaseModel, Field


class PlanRequest(BaseModel):
    scenario: str = Field(..., min_length=10, max_length=6000)
    max_cost_usd: float | None = Field(default=None, gt=0, le=100)


class Citation(BaseModel):
    document: str
    page: int
    quote: str


class PlanStep(BaseModel):
    step: str
    why: str = ""
    citations: list[Citation] = Field(default_factory=list)


class NotAllowed(BaseModel):
    what: str
    alternative: str = ""
    citations: list[Citation] = Field(default_factory=list)


class OpenQuestion(BaseModel):
    question: str
    why_unclear: str = ""


class RelianceNote(BaseModel):
    document: str
    instead_of: str = ""
    reason: str = ""


class ModelUse(BaseModel):
    step: str
    model: str


class Usage(BaseModel):
    cost_usd: float
    input_tokens: int
    output_tokens: int
    latency_ms: int
    models: list[ModelUse] = Field(default_factory=list)


class PlanResponse(BaseModel):
    plan: list[PlanStep]
    not_allowed: list[NotAllowed] = Field(default_factory=list)
    open_questions: list[OpenQuestion] = Field(default_factory=list)
    documents_relied_on: list[RelianceNote] = Field(default_factory=list)
    usage: Usage

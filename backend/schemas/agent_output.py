"""Common, non-breaking presentation contract for every specialist result."""
from __future__ import annotations

from enum import Enum

from pydantic import BaseModel, Field


class AgentName(str, Enum):
    DOCUMENT = "document_intelligence"
    PAYMENT = "payment_reconciliation"
    CONTRACT = "contract_intelligence"
    DELIVERY = "delivery_intelligence"
    EVIDENCE = "evidence"
    VERIFICATION = "verification"
    RECOVERY = "recovery_strategy"
    SUPERVISOR = "supervisor"


class AgentResultStatus(str, Enum):
    COMPLETED = "completed"
    NEEDS_REVIEW = "needs_review"
    FAILED = "failed"


class StructuredFinding(BaseModel):
    subject: str
    status: str
    detail: str
    evidence_ids: list[str] = Field(default_factory=list)
    confidence: float = Field(default=0.0, ge=0, le=1)


class StructuredAgentResult(BaseModel):
    agent_name: AgentName
    case_id: str
    status: AgentResultStatus
    summary: str
    findings: list[StructuredFinding] = Field(default_factory=list)
    statistics: dict[str, int | float | str | bool] = Field(default_factory=dict)
    evidence_ids: list[str] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory=list)
    errors: list[str] = Field(default_factory=list)
    confidence: float = Field(default=0.0, ge=0, le=1)
    requires_review: bool = False
    provider: str = "deterministic"
    output_version: str = "1.1"

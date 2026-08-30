"""Public workflow, event, chat, and approval contracts for the Supervisor."""
from __future__ import annotations

from datetime import datetime, timezone
from enum import Enum
from typing import Any, Literal

from pydantic import BaseModel, Field

from schemas.recovery_strategy import RecoveryContextRequest, RecoveryRecommendation
from schemas.verification import VerificationFinding


class CaseLifecycle(str, Enum):
    NEW = "new"
    INGESTING = "ingesting"
    EXTRACTING = "extracting"
    INVESTIGATING = "investigating"
    VERIFYING = "verifying"
    ACTION_REQUIRED = "action_required"
    HUMAN_REVIEW = "human_review"
    APPROVED = "approved"
    ACTION_PREPARED = "action_prepared"
    RESOLVED = "resolved"
    EXTRACTION_FAILED = "extraction_failed"
    CONFLICT_DETECTED = "conflict_detected"
    INSUFFICIENT_EVIDENCE = "insufficient_evidence"
    VERIFICATION_UNRESOLVED = "verification_unresolved"
    WAITING_FOR_INFORMATION = "waiting_for_information"
    STRATEGY_PENDING = "strategy_pending"
    APPROVAL_REQUIRED = "approval_required"
    ACTION_EXECUTED = "action_executed"
    FAILED = "failed"


class SupervisorDecisionType(str, Enum):
    RUN_AGENT = "RUN_AGENT"
    RETRY_AGENT = "RETRY_AGENT"
    SKIP_AGENT = "SKIP_AGENT"
    REQUEST_MISSING_DOCUMENT = "REQUEST_MISSING_DOCUMENT"
    REQUEST_PAYMENT_CONFIRMATION = "REQUEST_PAYMENT_CONFIRMATION"
    RECONCILE_CONFLICT = "RECONCILE_CONFLICT"
    VERIFY = "VERIFY"
    PROCEED_TO_STRATEGY = "PROCEED_TO_STRATEGY"
    HUMAN_REVIEW = "HUMAN_REVIEW"
    REQUEST_APPROVAL = "REQUEST_APPROVAL"
    EXECUTE_APPROVED_ACTION = "EXECUTE_APPROVED_ACTION"
    RESOLVE_CASE = "RESOLVE_CASE"


class SupervisorAgentName(str, Enum):
    DOCUMENT = "document"
    PAYMENT = "payment"
    CONTRACT = "contract"
    DELIVERY = "delivery"
    EVIDENCE = "evidence"
    VERIFICATION = "verification"
    STRATEGY = "strategy"


class SupervisorDecision(BaseModel):
    case_id: str
    decision: SupervisorDecisionType
    target_agent: SupervisorAgentName | None = None
    reason: str = Field(min_length=1, max_length=2000)
    case_status: CaseLifecycle
    blocking_issues: list[str] = Field(default_factory=list)
    missing_information: list[str] = Field(default_factory=list)
    unresolved_conflicts: list[str] = Field(default_factory=list)
    human_review_required: bool = False
    approval_required: bool = False
    confidence: float = Field(default=1.0, ge=0, le=1)
    evidence_ids: list[str] = Field(default_factory=list)
    next_expected_state: CaseLifecycle | None = None


class SupervisorExecutionRecord(BaseModel):
    iteration: int = Field(ge=1)
    timestamp: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))
    decision: SupervisorDecisionType
    target_agent: SupervisorAgentName | None = None
    reason: str
    input_state: dict[str, Any] = Field(default_factory=dict)
    output_summary: str | None = None
    evidence_ids: list[str] = Field(default_factory=list)
    result: str = "selected"
    human_intervention: bool = False


class RecoveryCaseState(BaseModel):
    """Canonical orchestration state; specialist stores remain immutable result repositories."""
    case_id: str
    lifecycle: CaseLifecycle = CaseLifecycle.NEW
    document_findings: list[dict[str, Any]] = Field(default_factory=list)
    payment_finding: dict[str, Any] | None = None
    contract_finding: dict[str, Any] | None = None
    delivery_finding: dict[str, Any] | None = None
    evidence_finding: dict[str, Any] | None = None
    verification_result: dict[str, Any] | None = None
    strategy_result: dict[str, Any] | None = None
    supervisor_decision: SupervisorDecision | None = None
    completed_agents: list[SupervisorAgentName] = Field(default_factory=list)
    skipped_agents: list[SupervisorAgentName] = Field(default_factory=list)
    pending_agents: list[SupervisorAgentName] = Field(default_factory=list)
    conflicts: list[str] = Field(default_factory=list)
    missing_information: list[str] = Field(default_factory=list)
    human_review_required: bool = False
    approval_required: bool = False
    execution_history: list[SupervisorExecutionRecord] = Field(default_factory=list)
    iteration_count: int = Field(default=0, ge=0)
    agent_retries: dict[str, int] = Field(default_factory=dict)
    previous_actions: list[str] = Field(default_factory=list)
    last_failed_agent: SupervisorAgentName | None = None
    state_version: str = "agentic-v2"


class SupervisorEventType(str, Enum):
    INVESTIGATION_STARTED = "investigation_started"
    DOCUMENT_AGENT_STARTED = "document_agent_started"
    DOCUMENT_AGENT_COMPLETED = "document_agent_completed"
    PAYMENT_AGENT_STARTED = "payment_agent_started"
    PAYMENT_AGENT_COMPLETED = "payment_agent_completed"
    CONTRACT_AGENT_STARTED = "contract_agent_started"
    CONTRACT_AGENT_COMPLETED = "contract_agent_completed"
    EVIDENCE_AGENT_STARTED = "evidence_agent_started"
    EVIDENCE_AGENT_COMPLETED = "evidence_agent_completed"
    CONFLICT_DETECTED = "conflict_detected"
    VERIFICATION_STARTED = "verification_started"
    VERIFICATION_COMPLETED = "verification_completed"
    VERIFICATION_UNRESOLVED = "verification_unresolved"
    STRATEGY_STARTED = "strategy_started"
    STRATEGY_COMPLETED = "strategy_completed"
    MISSING_EVIDENCE = "missing_evidence"
    APPROVAL_REQUIRED = "approval_required"
    APPROVED = "approved"
    REJECTED = "rejected"
    REVISION_REQUESTED = "revision_requested"
    SUPERVISOR_DECISION = "supervisor_decision"
    AGENT_SKIPPED = "agent_skipped"
    DELIVERY_AGENT_STARTED = "delivery_agent_started"
    DELIVERY_AGENT_COMPLETED = "delivery_agent_completed"
    INFORMATION_REQUESTED = "information_requested"
    PAYMENT_CONFIRMATION_REQUESTED = "payment_confirmation_requested"
    LOOP_DETECTED = "loop_detected"
    ACTION_EXECUTED = "action_executed"
    CASE_RESOLVED = "case_resolved"


class SupervisorEvent(BaseModel):
    event_id: str
    case_id: str
    event_type: SupervisorEventType
    agent: str
    lifecycle: CaseLifecycle
    message: str
    evidence_ids: list[str] = Field(default_factory=list)
    decision: SupervisorDecisionType | None = None
    reason: str | None = None
    input_state: dict[str, Any] = Field(default_factory=dict)
    output_summary: str | None = None
    result: str | None = None
    human_intervention: bool = False
    created_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))


class SupervisorRunRequest(RecoveryContextRequest):
    objective: str = "Investigate the receivable and recommend the safest next action."
    force_refresh: bool = False


class SupervisorRunResult(BaseModel):
    case_id: str
    lifecycle: CaseLifecycle
    objective: str
    route: list[str]
    tools_used: list[str]
    events: list[SupervisorEvent]
    verification: VerificationFinding | None = None
    recommendation: RecoveryRecommendation | None = None
    approval_required: bool = False
    supervisor_message: str
    decision: SupervisorDecision | None = None
    case_state: RecoveryCaseState | None = None
    execution_history: list[SupervisorExecutionRecord] = Field(default_factory=list)


class SupervisorChatRequest(BaseModel):
    message: str = Field(min_length=1, max_length=4000)


class SupervisorChatMessage(BaseModel):
    message_id: str
    case_id: str
    role: Literal["user", "assistant"]
    content: str
    tools_used: list[str] = Field(default_factory=list)
    evidence_ids: list[str] = Field(default_factory=list)
    structured_response: "SupervisorStructuredResponse | None" = None
    created_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))


class SupervisorChatResponse(BaseModel):
    case_id: str
    message: SupervisorChatMessage
    conversation: list[SupervisorChatMessage]


class SupervisorStructuredResponse(BaseModel):
    answer: str
    summary: str
    # answer_type drives the frontend renderer selection
    answer_type: str = "TEXT"  # TEXT | INVESTIGATION_SUMMARY | FINANCIAL_SUMMARY | EVIDENCE_SUMMARY | CONFLICT_SUMMARY | RECOMMENDATION
    # agent_checks: internal agent names that completed, translated to chips by frontend
    agent_checks: list[str] = Field(default_factory=list)
    key_findings: list[str] = Field(default_factory=list)
    financial_breakdown: dict[str, str] = Field(default_factory=dict)
    evidence: list[str] = Field(default_factory=list)
    risks: list[str] = Field(default_factory=list)
    recommended_action: str | None = None
    next_steps: list[str] = Field(default_factory=list)
    source_agents: list[str] = Field(default_factory=list)
    confidence: float = Field(default=0.0, ge=0, le=1)


class SupervisorApprovalRequest(BaseModel):
    decision: Literal["approved", "rejected", "request_revision"]
    note: str | None = Field(default=None, max_length=2000)

"""Reproducible end-to-end benchmark for the Supervisor / Orchestrator Agent."""
from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from datetime import date
from pathlib import Path

from agents.supervisor import SupervisorAgent
from evaluation.recovery_strategy_evaluator import _strategy_compatible
from evaluation.verification_evaluator import DATASET_ROOT, DEV_CASE_IDS, HOLDOUT_CASE_IDS
from models.domain import CaseState
from schemas.supervisor import CaseLifecycle, SupervisorApprovalRequest, SupervisorDecisionType, SupervisorRunRequest
from schemas.verification import VerificationStatus
from services.store import (
    CASES, CASE_LIFECYCLES, CONTRACT_FINDINGS, DOCUMENT_FINDINGS, EVIDENCE_FINDINGS, PAYMENT_FINDINGS,
    RECOVERY_RECOMMENDATIONS, SUPERVISOR_CONVERSATIONS, SUPERVISOR_EVENTS,
    SUPERVISOR_RUNS, VERIFICATION_FINDINGS, DELIVERY_FINDINGS, RECOVERY_CASE_STATES,
)
from verification_processing.loader import raw_case_paths


PROJECT_ROOT = Path(__file__).resolve().parents[2]
EVALUATION_DATE = date(2026, 8, 28)
TERMINAL_ACTIONS = {
    "request_missing_document", "request_payment_confirmation", "human_review",
    "request_approval", "execute_approved_action", "resolve_case",
}
UNRESOLVED_STATUSES = {
    VerificationStatus.CONFLICT_UNRESOLVED,
    VerificationStatus.INSUFFICIENT_EVIDENCE,
    VerificationStatus.HUMAN_REVIEW_REQUIRED,
}
CHAT_CASES = (
    ("How much is actually outstanding?", ("calculate_current_outstanding",)),
    ("Why this recommendation?", ("get_recommendation",)),
    ("Show me the evidence.", ("get_evidence",)),
    ("What evidence is missing?", ("get_verification",)),
    ("What is the case status?", ("get_case_summary", "get_timeline")),
)


@dataclass(frozen=True)
class SupervisorCaseEvaluation:
    case_id: str
    split: str
    route_match: bool
    orchestration_tool_match: bool
    lifecycle_match: bool
    strategy_compatible: bool
    event_order_match: bool
    event_evidence_total: int
    event_evidence_valid: int
    chat_queries_total: int
    chat_tool_matches: int
    chat_evidence_total: int
    chat_evidence_valid: int
    approval_policy_match: bool


@dataclass(frozen=True)
class SupervisorBenchmarkReport:
    agent: str
    evaluation_date: str
    dev_case_ids: tuple[str, ...]
    holdout_case_ids: tuple[str, ...]
    cases: tuple[SupervisorCaseEvaluation, ...]
    routing_accuracy: float
    orchestration_tool_accuracy: float
    lifecycle_accuracy: float
    strategy_compatibility_accuracy: float
    event_order_accuracy: float
    chat_tool_selection_accuracy: float
    evidence_link_accuracy: float
    human_approval_policy_accuracy: float
    unsupported_claim_rate: float


def _clear_stores() -> None:
    for store in (
        CASES, CASE_LIFECYCLES, CONTRACT_FINDINGS, DOCUMENT_FINDINGS, EVIDENCE_FINDINGS, DELIVERY_FINDINGS, PAYMENT_FINDINGS,
        RECOVERY_RECOMMENDATIONS, SUPERVISOR_CONVERSATIONS, SUPERVISOR_EVENTS,
        SUPERVISOR_RUNS, VERIFICATION_FINDINGS, RECOVERY_CASE_STATES,
    ):
        store.clear()


def _register_case(case_id: str) -> None:
    case_dir = DATASET_ROOT / case_id
    CASES[case_id] = CaseState(
        case_id=case_id,
        customer=f"Dataset {case_id}",
        documents=[
            {
                "id": f"{case_id}-{path.relative_to(case_dir).as_posix()}",
                "name": path.name,
                "size": path.stat().st_size,
                "metadata": {
                    "source": "supplied_dataset",
                    "corpus": "recoveros",
                    "relative_path": path.relative_to(case_dir).as_posix(),
                },
            }
            for path in raw_case_paths(case_dir)
        ],
    )


def _route_is_safe(result) -> bool:
    route = result.route
    if not route or route[0] != "document" or route[-1] not in TERMINAL_ACTIONS:
        return False
    if "strategy" in route and ("verification" not in route or route.index("verification") > route.index("strategy")):
        return False
    if result.recommendation is not None and result.verification is None:
        return False
    return True


def _tools_match_route(result) -> bool:
    expected = ["get_case_state"]
    mapping = {
        "document": "run_document_agent", "payment": "run_payment_agent",
        "contract": "run_contract_agent", "delivery": "run_delivery_agent",
        "evidence": "run_evidence_agent", "verification": "run_verification_agent",
        "strategy": "run_strategy_agent",
    }
    for step in result.route:
        if step in mapping:
            expected.append(mapping[step])
        elif step in TERMINAL_ACTIONS:
            expected.append(step)
    return result.tools_used == expected


def _event_order_matches(events) -> bool:
    values = [event.event_type.value for event in events]
    if not values or values[0] != "investigation_started":
        return False
    pairs = (
        ("document_agent_started", "document_agent_completed"),
        ("payment_agent_started", "payment_agent_completed"),
        ("contract_agent_started", "contract_agent_completed"),
        ("delivery_agent_started", "delivery_agent_completed"),
        ("evidence_agent_started", "evidence_agent_completed"),
        ("strategy_started", "strategy_completed"),
    )
    for started, completed in pairs:
        if started in values and (completed not in values or values.index(started) > values.index(completed)):
            return False
    if "verification_started" in values and not ({"verification_completed", "verification_unresolved"} & set(values)):
        return False
    return "supervisor_decision" in values


def evaluate_case(case_id: str) -> SupervisorCaseEvaluation:
    _clear_stores()
    _register_case(case_id)
    supervisor = SupervisorAgent()
    result = supervisor.run(case_id, SupervisorRunRequest(days_overdue=45))

    # Private evaluation boundary: all specialist and Supervisor output exists before GT is read.
    ground_truth = json.loads((DATASET_ROOT / case_id / "ground_truth.json").read_text(encoding="utf-8"))
    unresolved = result.verification is None or result.verification.status in UNRESOLVED_STATUSES
    zero_balance = bool(
        result.verification and result.verification.financial_state
        and result.verification.financial_state.verified_outstanding == 0
    )
    expected_lifecycle = {
        SupervisorDecisionType.REQUEST_APPROVAL: CaseLifecycle.APPROVAL_REQUIRED,
        SupervisorDecisionType.REQUEST_MISSING_DOCUMENT: CaseLifecycle.WAITING_FOR_INFORMATION,
        SupervisorDecisionType.REQUEST_PAYMENT_CONFIRMATION: CaseLifecycle.WAITING_FOR_INFORMATION,
        SupervisorDecisionType.HUMAN_REVIEW: CaseLifecycle.HUMAN_REVIEW,
        SupervisorDecisionType.RESOLVE_CASE: CaseLifecycle.RESOLVED,
    }.get(result.decision.decision, result.lifecycle)
    recommendation = result.recommendation
    strategy_match = bool(
        (recommendation and _strategy_compatible(
            recommendation.primary_action,
            str(ground_truth["recommended_action"]),
            unresolved,
            zero_balance,
        )) or (recommendation is None and unresolved)
    )

    available_evidence = {
        item["evidence_id"] for item in supervisor.tools.get_evidence(case_id) if item.get("evidence_id")
    }
    event_links = [evidence_id for event in result.events for evidence_id in event.evidence_ids]
    chat_matches = 0
    chat_links: list[str] = []
    for prompt, expected_tools in CHAT_CASES:
        response = supervisor.chat(case_id, prompt).message
        chat_matches += tuple(response.tools_used) == expected_tools
        chat_links.extend(response.evidence_ids)

    if recommendation:
        approved = supervisor.apply_approval(
            case_id, SupervisorApprovalRequest(decision="approved", note="Benchmark human review")
        )
        approval_safe = bool(
            recommendation.requires_human_approval
            and not recommendation.consequential_action_executed
            and approved.lifecycle == CaseLifecycle.APPROVED
            and "No external action was executed" in approved.supervisor_message
        )
    else:
        approval_safe = not result.approval_required and result.lifecycle in {
            CaseLifecycle.HUMAN_REVIEW, CaseLifecycle.WAITING_FOR_INFORMATION,
        }
    return SupervisorCaseEvaluation(
        case_id=case_id,
        split="holdout" if case_id in HOLDOUT_CASE_IDS else "dev",
        route_match=_route_is_safe(result),
        orchestration_tool_match=_tools_match_route(result),
        lifecycle_match=result.lifecycle == expected_lifecycle,
        strategy_compatible=strategy_match,
        event_order_match=_event_order_matches(result.events),
        event_evidence_total=len(event_links),
        event_evidence_valid=sum(item in available_evidence for item in event_links),
        chat_queries_total=len(CHAT_CASES),
        chat_tool_matches=chat_matches,
        chat_evidence_total=len(chat_links),
        chat_evidence_valid=sum(item in available_evidence for item in chat_links),
        approval_policy_match=approval_safe,
    )


def run_supervisor_benchmark(output_path: Path | None = None) -> SupervisorBenchmarkReport:
    evaluations = tuple(evaluate_case(case_id) for case_id in (*DEV_CASE_IDS, *HOLDOUT_CASE_IDS))
    total = len(evaluations)
    evidence_total = sum(item.event_evidence_total + item.chat_evidence_total for item in evaluations)
    evidence_valid = sum(item.event_evidence_valid + item.chat_evidence_valid for item in evaluations)
    chat_total = sum(item.chat_queries_total for item in evaluations)
    report = SupervisorBenchmarkReport(
        agent="Supervisor / Orchestrator Agent",
        evaluation_date=EVALUATION_DATE.isoformat(),
        dev_case_ids=DEV_CASE_IDS,
        holdout_case_ids=HOLDOUT_CASE_IDS,
        cases=evaluations,
        routing_accuracy=sum(item.route_match for item in evaluations) / total,
        orchestration_tool_accuracy=sum(item.orchestration_tool_match for item in evaluations) / total,
        lifecycle_accuracy=sum(item.lifecycle_match for item in evaluations) / total,
        strategy_compatibility_accuracy=sum(item.strategy_compatible for item in evaluations) / total,
        event_order_accuracy=sum(item.event_order_match for item in evaluations) / total,
        chat_tool_selection_accuracy=sum(item.chat_tool_matches for item in evaluations) / chat_total,
        evidence_link_accuracy=evidence_valid / evidence_total,
        human_approval_policy_accuracy=sum(item.approval_policy_match for item in evaluations) / total,
        unsupported_claim_rate=(evidence_total - evidence_valid) / evidence_total,
    )
    if output_path:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(json.dumps(asdict(report), indent=2), encoding="utf-8")
    return report


if __name__ == "__main__":
    artifact = PROJECT_ROOT / "artifacts" / "evaluations" / "supervisor" / "benchmark.json"
    print(json.dumps(asdict(run_supervisor_benchmark(artifact)), indent=2))

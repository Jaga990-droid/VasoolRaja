from pathlib import Path

from agents.supervisor import SupervisorAgent
from models.domain import CaseState
from schemas.supervisor import (
    CaseLifecycle,
    SupervisorApprovalRequest,
    SupervisorEventType,
    SupervisorRunRequest,
)
from services.store import (
    CASES,
    CASE_LIFECYCLES,
    CONTRACT_FINDINGS,
    DOCUMENT_FINDINGS,
    EVIDENCE_FINDINGS,
    PAYMENT_FINDINGS,
    RECOVERY_RECOMMENDATIONS,
    SUPERVISOR_CONVERSATIONS,
    SUPERVISOR_EVENTS,
    SUPERVISOR_RUNS,
    VERIFICATION_FINDINGS,
)
from verification_processing.loader import raw_case_paths


ROOT = Path(__file__).resolve().parents[2]
RECOVER_OS = ROOT / "demo_data" / "source" / "RecoverOS_Dataset" / "cases"


def clear_workflow_stores():
    for store in (
        CASES, CASE_LIFECYCLES, CONTRACT_FINDINGS, DOCUMENT_FINDINGS, EVIDENCE_FINDINGS, PAYMENT_FINDINGS,
        RECOVERY_RECOMMENDATIONS, SUPERVISOR_CONVERSATIONS, SUPERVISOR_EVENTS,
        SUPERVISOR_RUNS, VERIFICATION_FINDINGS,
    ):
        store.clear()


def register_case(case_id: str) -> None:
    case_dir = RECOVER_OS / case_id
    documents = [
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
    ]
    CASES[case_id] = CaseState(case_id=case_id, customer=f"Dataset {case_id}", documents=documents)


def run_case(case_id: str, **overrides):
    clear_workflow_stores()
    register_case(case_id)
    values = {"days_overdue": 45}
    values.update(overrides)
    supervisor = SupervisorAgent()
    return supervisor, supervisor.run(case_id, SupervisorRunRequest(**values))


def test_langgraph_runs_real_specialists_in_conditional_order():
    _, result = run_case("REC-2001", days_overdue=85)

    assert result.route == [
        "document", "payment", "contract", "evidence", "assess_conflicts", "verification", "strategy", "finalize"
    ]
    assert result.tools_used == [
        "get_case_state", "run_document_agent", "run_payment_agent", "run_contract_agent",
        "run_evidence_agent", "get_conflicts", "run_verification_agent", "run_strategy_agent", "request_human_review",
    ]
    assert result.lifecycle == CaseLifecycle.ACTION_REQUIRED
    assert result.recommendation.primary_action.value == "payment_followup"


def test_second_run_reuses_completed_specialists_instead_of_fake_reruns():
    supervisor, first = run_case("REC-2001", days_overdue=85)

    second = supervisor.run("REC-2001", SupervisorRunRequest(days_overdue=85))

    assert first.route[0] == "document"
    assert second.route == ["assess_conflicts", "finalize"]
    assert "run_document_agent" not in second.tools_used
    assert "run_payment_agent" not in second.tools_used


def test_force_refresh_reruns_each_specialist_once():
    supervisor, _ = run_case("REC-2001")

    result = supervisor.run("REC-2001", SupervisorRunRequest(days_overdue=45, force_refresh=True))

    assert result.route.count("document") == 1
    assert result.route.count("payment") == 1
    assert result.route.count("contract") == 1
    assert result.route.count("evidence") == 1
    assert result.route.count("verification") == 1
    assert result.route.count("strategy") == 1


def test_real_conflict_events_drive_unresolved_human_review():
    _, result = run_case("REC-2008")
    event_types = [event.event_type for event in result.events]

    assert SupervisorEventType.CONFLICT_DETECTED in event_types
    assert SupervisorEventType.VERIFICATION_UNRESOLVED in event_types
    assert result.lifecycle == CaseLifecycle.HUMAN_REVIEW
    assert result.recommendation.primary_action.value == "human_review"


def test_missing_contract_event_is_derived_from_verification():
    _, result = run_case("REC-2009")

    assert result.verification.status.value == "insufficient_evidence"
    assert any(event.event_type == SupervisorEventType.MISSING_EVIDENCE for event in result.events)


def test_approval_changes_lifecycle_but_executes_nothing():
    supervisor, result = run_case("REC-2001")

    approved = supervisor.apply_approval(
        "REC-2001", SupervisorApprovalRequest(decision="approved", note="Reviewed by finance")
    )

    assert result.recommendation.consequential_action_executed is False
    assert approved.lifecycle == CaseLifecycle.APPROVED
    assert CASES["REC-2001"].human_approval == "approved"
    assert approved.events[-1].event_type == SupervisorEventType.APPROVED
    assert "No external action was executed" in approved.supervisor_message


def test_chat_calls_only_required_tools_and_persists_history():
    supervisor, _ = run_case("REC-2003")

    amount = supervisor.chat("REC-2003", "How much is actually outstanding?")
    recommendation = supervisor.chat("REC-2003", "What should we do?")
    status = supervisor.chat("REC-2003", "What is happening with this case?")

    assert amount.message.tools_used == ["calculate_current_outstanding"]
    assert "INR 1,00,000" in amount.message.content
    assert recommendation.message.tools_used == ["get_recommendation"]
    assert status.message.tools_used == ["get_case_summary", "get_timeline"]
    assert len(status.conversation) == 6
    assert len(SUPERVISOR_CONVERSATIONS["REC-2003"]) == 6


def test_chat_can_show_clickable_evidence_identifiers():
    supervisor, _ = run_case("REC-2001")

    response = supervisor.chat("REC-2001", "Show me the evidence.")

    assert response.message.tools_used == ["get_evidence"]
    assert response.message.evidence_ids
    assert "cited evidence items" in response.message.content


def test_evidence_agent_is_a_real_stage_before_verification():
    _, result = run_case("REC-2003")

    assert result.route.index("evidence") < result.route.index("verification")
    assert "run_evidence_agent" in result.tools_used
    assert EVIDENCE_FINDINGS["REC-2003"].findings
    event_types = [event.event_type for event in result.events]
    assert SupervisorEventType.EVIDENCE_AGENT_STARTED in event_types
    assert SupervisorEventType.EVIDENCE_AGENT_COMPLETED in event_types


def test_chat_routes_contradiction_question_to_evidence_agent():
    supervisor, _ = run_case("REC-2003")

    response = supervisor.chat("REC-2003", "What evidence contradicts the customer claim?")

    assert response.message.tools_used == ["get_evidence_for_claim"]
    assert response.message.structured_response is not None
    assert "evidence" in response.message.structured_response.source_agents


def test_controlled_chat_command_reruns_verification_from_sources():
    supervisor, _ = run_case("REC-2001")

    response = supervisor.chat("REC-2001", "Run verification again.")

    assert response.message.tools_used == ["rerun_verification"]
    assert "Verification reran" in response.message.content


def test_portfolio_questions_use_real_investigated_case_data():
    clear_workflow_stores()
    register_case("REC-2001")
    register_case("REC-2003")
    supervisor = SupervisorAgent()
    supervisor.run("REC-2001", SupervisorRunRequest(days_overdue=100, relationship_risk="high"))
    supervisor.run("REC-2003", SupervisorRunRequest(days_overdue=20))

    high_risk = supervisor.chat("REC-2001", "What are our highest-risk cases?")
    overdue = supervisor.chat("REC-2001", "Show cases over 90 days.")

    assert high_risk.message.tools_used == ["get_high_risk_cases"]
    assert "REC-2001" in high_risk.message.content
    assert overdue.message.tools_used == ["get_cases_overdue"]
    assert "REC-2001" in overdue.message.content

    risk = supervisor.chat("REC-2001", "How much money is currently at risk?")
    conflicts = supervisor.chat("REC-2001", "Which cases have unresolved conflicts?")
    assert risk.message.tools_used == ["get_dashboard_statistics"]
    assert conflicts.message.tools_used == ["get_unresolved_conflict_cases"]

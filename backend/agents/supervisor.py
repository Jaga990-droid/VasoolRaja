"""Conditional LangGraph Supervisor and grounded conversational manager."""
from __future__ import annotations

import json
import uuid
from typing import TypedDict

from langgraph.graph import END, START, StateGraph

from core.gemini_client import GeminiDocumentExtractor
from core.gemini_resilience import GeminiCircuitBreaker
from core.settings import get_settings
from schemas.supervisor import (
    CaseLifecycle,
    SupervisorApprovalRequest,
    SupervisorChatMessage,
    SupervisorChatResponse,
    SupervisorStructuredResponse,
    SupervisorEventType,
    SupervisorRunRequest,
    SupervisorRunResult,
)
from schemas.verification import VerificationStatus
from services.store import (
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
from services.supervisor_tools import SupervisorTools


def _plain_inr(value) -> str:
    """Format a numeric value in familiar Indian grouping for plain-language chat."""
    numeric = int(value)
    sign = "-" if numeric < 0 else ""
    digits = str(abs(numeric))
    if len(digits) > 3:
        tail = digits[-3:]
        head = digits[:-3]
        groups = []
        while head:
            groups.append(head[-2:])
            head = head[:-2]
        digits = ",".join(reversed(groups)) + "," + tail
    return f"INR {sign}{digits}"


class WorkflowState(TypedDict, total=False):
    case_id: str
    objective: str
    context: dict
    force_refresh: bool
    route: list[str]
    tools_used: list[str]
    assessed: bool
    conflicts: list[str]
    supervisor_message: str


class SupervisorAgent:
    """The seventh agent: workflow controller and user-facing recovery manager."""

    def __init__(self, tools: SupervisorTools | None = None):
        self.tools = tools or SupervisorTools()
        self.gemini = GeminiDocumentExtractor()
        builder = StateGraph(WorkflowState)
        builder.add_node("plan", self._plan)
        builder.add_node("document", self._document)
        builder.add_node("payment", self._payment)
        builder.add_node("contract", self._contract)
        builder.add_node("evidence", self._evidence)
        builder.add_node("assess_conflicts", self._assess_conflicts)
        builder.add_node("verification", self._verification)
        builder.add_node("strategy", self._strategy)
        builder.add_node("finalize", self._finalize)
        builder.add_edge(START, "plan")
        builder.add_conditional_edges("plan", self._route, {
            "document": "document",
            "payment": "payment",
            "contract": "contract",
            "evidence": "evidence",
            "assess_conflicts": "assess_conflicts",
            "verification": "verification",
            "strategy": "strategy",
            "finalize": "finalize",
        })
        for node in ("document", "payment", "contract", "evidence", "assess_conflicts", "verification", "strategy"):
            builder.add_edge(node, "plan")
        builder.add_edge("finalize", END)
        self.graph = builder.compile()

    def run(self, case_id: str, request: SupervisorRunRequest) -> SupervisorRunResult:
        self.tools.get_case_state(case_id)
        self.tools.append_event(
            case_id,
            SupervisorEventType.INVESTIGATION_STARTED,
            "Supervisor",
            CaseLifecycle.INVESTIGATING,
            "I'm starting the investigation and reviewing the case documents, payments, and contract terms.",
        )
        state = self.graph.invoke({
            "case_id": case_id,
            "objective": request.objective,
            "context": request.model_dump(exclude={"objective", "force_refresh"}),
            "force_refresh": request.force_refresh,
            "route": [],
            "tools_used": ["get_case_state"],
            "assessed": False,
        }, config={"recursion_limit": 36})
        verification = VERIFICATION_FINDINGS.get(case_id)
        recommendation = RECOVERY_RECOMMENDATIONS.get(case_id)
        result = SupervisorRunResult(
            case_id=case_id,
            lifecycle=self.tools.get_case_summary(case_id)["lifecycle"],
            objective=request.objective,
            route=state.get("route", []),
            tools_used=state.get("tools_used", []),
            events=list(SUPERVISOR_EVENTS.get(case_id, [])),
            verification=verification,
            recommendation=recommendation,
            supervisor_message=state.get("supervisor_message", "Investigation completed and awaits review."),
        )
        SUPERVISOR_RUNS[case_id] = result
        return result

    @staticmethod
    def _plan(state: WorkflowState) -> WorkflowState:
        return state

    @staticmethod
    def _route(state: WorkflowState) -> str:
        case_id = state["case_id"]
        route = state.get("route", [])
        refresh = state.get("force_refresh", False)
        if "document" not in route and (refresh or not any(item.case_id == case_id for item in DOCUMENT_FINDINGS.values())):
            return "document"
        if "payment" not in route and (refresh or case_id not in PAYMENT_FINDINGS):
            return "payment"
        if "contract" not in route and (refresh or case_id not in CONTRACT_FINDINGS):
            return "contract"
        if "evidence" not in route and (refresh or case_id not in EVIDENCE_FINDINGS):
            return "evidence"
        if not state.get("assessed", False):
            return "assess_conflicts"
        if "verification" not in route and (refresh or case_id not in VERIFICATION_FINDINGS):
            return "verification"
        if "strategy" not in route and (refresh or case_id not in RECOVERY_RECOMMENDATIONS):
            return "strategy"
        return "finalize"

    def _document(self, state: WorkflowState) -> WorkflowState:
        case_id = state["case_id"]
        self.tools.append_event(
            case_id, SupervisorEventType.DOCUMENT_AGENT_STARTED, "Document Intelligence",
            CaseLifecycle.EXTRACTING, "I'm processing the available case documents.",
        )
        findings = self.tools.run_document_agent(case_id, force=state.get("force_refresh", False))
        failed = sum(item.extraction_status != "completed" for item in findings)
        message = f"I've processed {len(findings)} available documents."
        if failed:
            message += f" {failed} document(s) require extraction review."
        self.tools.append_event(
            case_id, SupervisorEventType.DOCUMENT_AGENT_COMPLETED, "Document Intelligence",
            CaseLifecycle.INVESTIGATING, message,
        )
        return self._advanced(state, "document", "run_document_agent")

    def _payment(self, state: WorkflowState) -> WorkflowState:
        case_id = state["case_id"]
        self.tools.append_event(
            case_id, SupervisorEventType.PAYMENT_AGENT_STARTED, "Payment Reconciliation",
            CaseLifecycle.INVESTIGATING, "I'm reconciling completed, failed, duplicate, and unmatched payment records.",
        )
        finding = self.tools.run_payment_agent(case_id, force=state.get("force_refresh", False))
        summary = finding.financial_summary
        self.tools.append_event(
            case_id, SupervisorEventType.PAYMENT_AGENT_COMPLETED, "Payment Reconciliation",
            CaseLifecycle.INVESTIGATING,
            f"Payment reconciliation completed. Verified payments are {summary.verified_payments}; unapplied payments are {summary.unapplied_payments}.",
            [item for payment in finding.payments for item in payment.evidence_ids],
        )
        return self._advanced(state, "payment", "run_payment_agent")

    def _contract(self, state: WorkflowState) -> WorkflowState:
        case_id = state["case_id"]
        self.tools.append_event(
            case_id, SupervisorEventType.CONTRACT_AGENT_STARTED, "Contract Intelligence",
            CaseLifecycle.INVESTIGATING, "I'm reviewing the supplied commercial terms and clause evidence.",
        )
        finding = self.tools.run_contract_agent(case_id, force=state.get("force_refresh", False))
        supported = sum(rule.status.value == "supported" for rule in finding.rules)
        self.tools.append_event(
            case_id, SupervisorEventType.CONTRACT_AGENT_COMPLETED, "Contract Intelligence",
            CaseLifecycle.INVESTIGATING,
            f"Contract review completed with {supported} supported rule(s); missing and ambiguous rules remain explicit.",
            [item.evidence_id for item in finding.evidence],
        )
        return self._advanced(state, "contract", "run_contract_agent")

    def _evidence(self, state: WorkflowState) -> WorkflowState:
        case_id = state["case_id"]
        self.tools.append_event(
            case_id, SupervisorEventType.EVIDENCE_AGENT_STARTED, "Evidence",
            CaseLifecycle.INVESTIGATING,
            "I'm linking supporting and contradicting evidence across the specialist findings.",
        )
        finding = self.tools.run_evidence_agent(case_id, force=state.get("force_refresh", False))
        stats = finding.statistics
        evidence_ids = sorted({link.evidence_id for link in finding.evidence})
        self.tools.append_event(
            case_id, SupervisorEventType.EVIDENCE_AGENT_COMPLETED, "Evidence",
            CaseLifecycle.INVESTIGATING,
            f"Evidence analysis completed for {stats.total_claims} claims: "
            f"{stats.supported_claims} supported and "
            f"{stats.contradicted_claims + stats.conflicting_claims} contradicted or conflicting.",
            evidence_ids,
        )
        return self._advanced(state, "evidence", "run_evidence_agent")

    def _assess_conflicts(self, state: WorkflowState) -> WorkflowState:
        case_id = state["case_id"]
        conflicts = self.tools.detect_conflicts(case_id)
        if conflicts:
            self.tools.append_event(
                case_id, SupervisorEventType.CONFLICT_DETECTED, "Supervisor",
                CaseLifecycle.CONFLICT_DETECTED,
                "I found evidence conflicts or missing support that may affect the balance. I'm triggering independent verification.",
            )
        updated = self._advanced(state, "assess_conflicts", "get_conflicts")
        updated["assessed"] = True
        updated["conflicts"] = conflicts
        return updated

    def _verification(self, state: WorkflowState) -> WorkflowState:
        case_id = state["case_id"]
        self.tools.append_event(
            case_id, SupervisorEventType.VERIFICATION_STARTED, "Verification",
            CaseLifecycle.VERIFYING, "I'm independently checking citations, calculations, and conflicting conclusions.",
        )
        finding = self.tools.run_verification_agent(case_id, force=state.get("force_refresh", False))
        if finding.status in {
            VerificationStatus.HUMAN_REVIEW_REQUIRED,
            VerificationStatus.INSUFFICIENT_EVIDENCE,
            VerificationStatus.CONFLICT_UNRESOLVED,
        }:
            message = "Verification remains unresolved. I will preserve the uncertainty and require human review."
            self.tools.append_event(
                case_id, SupervisorEventType.VERIFICATION_UNRESOLVED, "Verification",
                CaseLifecycle.VERIFICATION_UNRESOLVED, message,
            )
            if finding.missing_evidence:
                self.tools.append_event(
                    case_id, SupervisorEventType.MISSING_EVIDENCE, "Verification",
                    CaseLifecycle.INSUFFICIENT_EVIDENCE,
                    f"Missing evidence: {'; '.join(finding.missing_evidence)}",
                )
        else:
            amount = finding.financial_state.verified_outstanding if finding.financial_state else "unavailable"
            self.tools.append_event(
                case_id, SupervisorEventType.VERIFICATION_COMPLETED, "Verification",
                CaseLifecycle.INVESTIGATING,
                f"Verification completed. The verified outstanding principal is {amount}.",
            )
        return self._advanced(state, "verification", "run_verification_agent")

    def _strategy(self, state: WorkflowState) -> WorkflowState:
        case_id = state["case_id"]
        self.tools.append_event(
            case_id, SupervisorEventType.STRATEGY_STARTED, "Recovery Strategy",
            CaseLifecycle.INVESTIGATING, "I'm selecting the least-destructive evidence-supported next action.",
        )
        finding = self.tools.run_strategy_agent(
            case_id, state["context"], force=state.get("force_refresh", False)
        )
        lifecycle = (
            CaseLifecycle.HUMAN_REVIEW
            if finding.primary_action.value == "human_review" else CaseLifecycle.ACTION_REQUIRED
        )
        self.tools.append_event(
            case_id, SupervisorEventType.STRATEGY_COMPLETED, "Recovery Strategy", lifecycle,
            f"The recommended action is {finding.primary_action.value}. No consequential action has been executed.",
            finding.evidence_ids,
        )
        return self._advanced(state, "strategy", "run_strategy_agent")

    def _finalize(self, state: WorkflowState) -> WorkflowState:
        case_id = state["case_id"]
        recommendation = RECOVERY_RECOMMENDATIONS.get(case_id)
        action = recommendation.primary_action.value if recommendation else "human_review"
        lifecycle = CaseLifecycle.HUMAN_REVIEW if action == "human_review" else CaseLifecycle.ACTION_REQUIRED
        message = f"The investigation is complete. The recommended action is {action} and is ready for your review."
        self.tools.append_event(
            case_id, SupervisorEventType.APPROVAL_REQUIRED, "Supervisor", lifecycle, message,
            recommendation.evidence_ids if recommendation else [],
        )
        updated = dict(state)
        updated["supervisor_message"] = message
        updated["route"] = [*state.get("route", []), "finalize"]
        updated["tools_used"] = [*state.get("tools_used", []), "request_human_review"]
        return updated

    @staticmethod
    def _advanced(state: WorkflowState, node: str, tool: str) -> WorkflowState:
        updated = dict(state)
        updated["route"] = [*state.get("route", []), node]
        updated["tools_used"] = [*state.get("tools_used", []), tool]
        return updated

    def chat(self, case_id: str, text: str) -> SupervisorChatResponse:
        self.tools.get_case_state(case_id)
        conversation = SUPERVISOR_CONVERSATIONS.setdefault(case_id, [])
        conversation.append(SupervisorChatMessage(
            message_id=f"msg-{uuid.uuid4()}", case_id=case_id, role="user", content=text,
        ))
        answer, tools_used, evidence_ids = self._answer(case_id, text)
        assistant = SupervisorChatMessage(
            message_id=f"msg-{uuid.uuid4()}",
            case_id=case_id,
            role="assistant",
            content=answer,
            tools_used=tools_used,
            evidence_ids=evidence_ids,
            structured_response=self._structure_response(case_id, answer, tools_used, evidence_ids, text),
        )
        conversation.append(assistant)
        return SupervisorChatResponse(case_id=case_id, message=assistant, conversation=list(conversation))

    def _structure_response(
        self, case_id: str, answer: str, tools_used: list[str], evidence_ids: list[str],
        user_message: str = "",
    ) -> SupervisorStructuredResponse:
        verification = self.tools.get_verification(case_id)
        recommendation = self.tools.get_recommendation(case_id)
        financial: dict[str, str] = {}
        if "calculate_current_outstanding" in tools_used and verification and verification.financial_state:
            state = verification.financial_state
            financial = {
                "invoice": str(state.invoice_principal),
                "verified_payments": str(state.verified_payments),
                "valid_credits": str(state.approved_credits),
                "contractual_deductions": str(state.verified_contractual_deductions),
                "outstanding": str(state.verified_outstanding),
            }
        elif verification and verification.financial_state:
            state = verification.financial_state
            financial = {
                "invoice": str(state.invoice_principal),
                "verified_payments": str(state.verified_payments),
                "valid_credits": str(state.approved_credits),
                "contractual_deductions": str(state.verified_contractual_deductions),
                "outstanding": str(state.verified_outstanding),
            }
        source_map = {
            "get_document_findings": "document_intelligence",
            "get_payment_summary": "payment_reconciliation",
            "get_contract_summary": "contract_intelligence",
            "get_evidence_findings": "evidence",
            "get_evidence_for_claim": "evidence",
            "get_evidence": "evidence",
            "get_verification": "verification",
            "get_recommendation": "recovery_strategy",
            "calculate_current_outstanding": "verification",
            "rerun_verification": "verification",
        }
        sources = sorted({source_map[item] for item in tools_used if item in source_map})
        if not sources:
            sources = ["supervisor"]
        risks = list(verification.unresolved_conflicts[:4]) if verification else []
        next_steps = []
        if recommendation:
            next_steps.append(f"Review the proposed {recommendation.primary_action.value.replace('_', ' ')} action.")

        # Determine agent_checks from completed findings
        agent_checks: list[str] = []
        from services.store import (
            DOCUMENT_FINDINGS, PAYMENT_FINDINGS, CONTRACT_FINDINGS,
            EVIDENCE_FINDINGS, VERIFICATION_FINDINGS, RECOVERY_RECOMMENDATIONS,
        )
        if any(item.case_id == case_id for item in DOCUMENT_FINDINGS.values()):
            agent_checks.append("Document Intelligence")
        if case_id in PAYMENT_FINDINGS:
            agent_checks.append("Payment Reconciliation")
        if case_id in CONTRACT_FINDINGS:
            agent_checks.append("Contract Intelligence")
        if case_id in EVIDENCE_FINDINGS:
            agent_checks.append("Evidence")
        if case_id in VERIFICATION_FINDINGS:
            agent_checks.append("Verification")
        if case_id in RECOVERY_RECOMMENDATIONS:
            agent_checks.append("Recovery Strategy")

        # Determine answer_type based on message and tools
        msg_lower = user_message.casefold()
        is_investigation = (
            "investigat" in msg_lower
            or "ai_powered_analysis" in tools_used
            and any(k in tools_used for k in ("get_recommendation", "calculate_current_outstanding"))
        )
        is_financial = "calculate_current_outstanding" in tools_used or (
            any(w in msg_lower for w in ("outstanding", "how much", "amount", "balance", "breakdown"))
            and "get_recommendation" not in tools_used
        )
        is_evidence = any(k in tools_used for k in ("get_evidence", "get_evidence_findings", "get_evidence_for_claim"))
        is_conflict = "get_conflicts" in tools_used or "conflict" in msg_lower
        is_recommendation = "get_recommendation" in tools_used and any(
            w in msg_lower for w in ("what should", "recommend", "prepare", "action", "do next")
        )

        if is_investigation and agent_checks:
            answer_type = "INVESTIGATION_SUMMARY"
        elif is_financial and not is_investigation:
            answer_type = "FINANCIAL_SUMMARY"
        elif is_evidence and not is_investigation:
            answer_type = "EVIDENCE_SUMMARY"
        elif is_conflict and not is_investigation:
            answer_type = "CONFLICT_SUMMARY"
        elif is_recommendation and not is_investigation:
            answer_type = "RECOMMENDATION"
        else:
            answer_type = "TEXT"

        return SupervisorStructuredResponse(
            answer=answer,
            summary=answer.split(".", 1)[0].strip() or answer,
            answer_type=answer_type,
            agent_checks=agent_checks,
            key_findings=[answer],
            financial_breakdown=financial,
            evidence=evidence_ids,
            risks=risks,
            recommended_action=recommendation.primary_action.value if recommendation else None,
            next_steps=next_steps,
            source_agents=sources,
            confidence=(recommendation.confidence if recommendation else 0.85),
        )

    def _answer(self, case_id: str, text: str) -> tuple[str, list[str], list[str]]:
        # Retrieve the minimum case data before any open-ended language generation.
        grounded = self._keyword_answer(case_id, text)
        if grounded[1]:
            return grounded
        if get_settings().gemini_configured:
            answer, tools, evidence = self._ai_answer(case_id, text)
            if answer:
                return answer, tools, evidence
        return grounded
    
    def _ai_answer(self, case_id: str, text: str) -> tuple[str | None, list[str], list[str]]:
        """Generate intelligent answer using Gemini with business-English instructions and conversation history."""
        if not GeminiCircuitBreaker.available():
            return None, [], []
        try:
            from google import genai
            from google.genai import types
        except ImportError:
            return None, [], []

        # Gather case context
        summary = self.tools.get_case_summary(case_id)
        evidence = self.tools.get_evidence(case_id)
        recommendation = self.tools.get_recommendation(case_id)
        verification = self.tools.get_verification(case_id)
        timeline = self.tools.get_timeline(case_id)

        # Build financial state prose
        financial_prose = "No verified financial state yet."
        if verification and verification.financial_state:
            fs = verification.financial_state
            financial_prose = (
                f"Original invoice: {fs.invoice_principal}. "
                f"Verified payments received: {fs.verified_payments}. "
                f"Approved credits: {fs.approved_credits}. "
                f"Verified amount to recover: {fs.verified_outstanding}."
            )

        # Build recommendation prose
        rec_prose = "No recommendation yet."
        if recommendation:
            action_labels = {
                "payment_followup": "Follow up for payment",
                "correct_invoice": "Correct the invoice",
                "negotiate": "Negotiate payment",
                "dispute_resolution": "Resolve the dispute",
                "human_review": "Needs your decision",
                "friendly_reminder": "Send a friendly payment reminder",
                "final_demand_preparation": "Prepare a formal payment demand for review",
                "escalation_preparation": "Prepare escalation for review",
                "request_missing_document": "Request the missing document",
                "reconcile_payment": "Reconcile the payment",
                "request_payment_confirmation": "Request payment confirmation",
            }
            action_label = action_labels.get(recommendation.primary_action.value, recommendation.primary_action.value.replace("_", " ").title())
            rec_prose = f"Recommended next step: {action_label}. {recommendation.rationale} (Confidence: {round(recommendation.confidence * 100)}%)"

        # Build conversation history for multi-turn context
        conversation = SUPERVISOR_CONVERSATIONS.get(case_id, [])
        history_lines = []
        for msg in conversation[:-1]:  # exclude the current user message we just added
            role = "You" if msg.role == "user" else "Vasool Raja"
            history_lines.append(f"{role}: {msg.content[:300]}")
        history_text = "\n".join(history_lines[-10:]) if history_lines else "(no prior messages)"

        timeline_data = [item.model_dump(mode="json") for item in timeline[-5:]] if timeline else []
        context = f"""== CASE INFORMATION ==
Case ID: {summary['case_id']}
Customer: {summary['customer']}

== FINANCIAL STATE ==
{financial_prose}

== RECOMMENDATION ==
{rec_prose}

== EVIDENCE ==
{f'There are {len(evidence)} evidence items linked to this case.' if evidence else 'No evidence yet.'}

== RECENT INVESTIGATION EVENTS ==
{json.dumps(timeline_data, indent=2)}

== PRIOR CONVERSATION ==
{history_text}

== CURRENT USER QUESTION ==
{text}"""

        instruction = (
            "You are Vasool Raja, a receivables recovery assistant for small and medium businesses. "
            "Your job is to help business owners and finance managers understand their outstanding receivables and decide what to do. "
            "\n\nRules you must always follow:"
            "\n1. Speak in plain, clear business English. No technical jargon."
            "\n2. Never expose internal system values like PAYMENT_MISMATCH, MISSING_EVIDENCE, CONFLICT_RESOLVED, HUMAN_REVIEW_REQUIRED, etc. Use plain English instead."
            "\n3. Never invent facts. If information is not available, say so simply."
            "\n4. Explain numbers clearly. Use Indian currency formatting (e.g., ₹9.5 lakh, ₹48 lakh)."
            "\n5. Reference the prior conversation so your answer makes sense in context."
            "\n6. Keep answers focused and concise — answer exactly what was asked."
            "\n7. If the user asks what they should do, recommend a specific next step but always note that human approval is required before any formal action."
            "\n8. If the user asks 'why', explain the reason in one or two clear sentences."
            "\n9. Never use agent names (Document Intelligence Agent, etc.) when talking to the user — say 'we checked' or 'the records show' instead."
            "\n10. Mention evidence or documents when relevant, but describe them plainly (e.g., 'the invoice', 'the bank records', 'the contract')."
        )

        try:
            client = genai.Client(
                api_key=get_settings().gemini_api_key,
                http_options=types.HttpOptions(timeout=15_000),
            )
            response = client.models.generate_content(
                model=get_settings().gemini_model,
                contents=context,
                config=types.GenerateContentConfig(
                    system_instruction=instruction,
                    temperature=0.25,
                    max_output_tokens=600,
                ),
            )
            answer = response.text if response else None
            if answer:
                GeminiCircuitBreaker.record_success()
                # Determine which tools were implicitly used
                tools_used = ["ai_powered_analysis"]
                if any(w in text.lower() for w in ("evidence", "prove", "document", "support")):
                    tools_used.append("get_evidence")
                if any(w in text.lower() for w in ("recommend", "action", "do", "should", "next")):
                    tools_used.append("get_recommendation")
                if any(w in text.lower() for w in ("verify", "check", "confirm", "outstanding", "how much", "amount")):
                    tools_used.append("calculate_current_outstanding")
                if any(w in text.lower() for w in ("conflict", "dispute", "disagree", "mismatch")):
                    tools_used.append("get_conflicts")

                # Return top evidence document IDs if available
                evidence_ids = []
                if evidence:
                    for item in evidence[:5]:
                        if hasattr(item, 'document_id'):
                            evidence_ids.append(item.document_id)
                        elif isinstance(item, dict) and 'document_id' in item:
                            evidence_ids.append(item['document_id'])

                return answer, tools_used, evidence_ids
        except Exception as exc:
            GeminiCircuitBreaker.record_failure(exc)
            return None, [], []

        return None, [], []
    
    def _keyword_answer(self, case_id: str, text: str) -> tuple[str, list[str], list[str]]:
        query = text.casefold().strip()
        if "which cases need" in query and "investigat" in query:
            cases = self.tools.get_attention_cases()
            labels = ", ".join(item["case_id"] for item in cases[:12]) or "none"
            return f"Cases requiring investigation or action: {labels}.", ["get_attention_cases"], []
        if "which cases" in query and "missing evidence" in query:
            cases = self.tools.get_cases_with_missing_evidence()
            labels = ", ".join(item["case_id"] for item in cases) or "none"
            return f"Cases with missing evidence: {labels}.", ["get_cases_with_missing_evidence"], []
        if "payment mismatch" in query or "payment mismatches" in query:
            cases = self.tools.get_payment_mismatch_cases()
            labels = ", ".join(item["case_id"] for item in cases) or "none"
            return f"Cases with payment reconciliation mismatches: {labels}.", ["get_payment_mismatch_cases"], []
        if "which cases" in query and "unresolved conflict" in query:
            cases = self.tools.get_unresolved_conflict_cases()
            labels = ", ".join(item["case_id"] for item in cases) or "none"
            return f"Cases with unresolved conflicts: {labels}.", ["get_unresolved_conflict_cases"], []
        if "money" in query and "at risk" in query:
            summary = self.tools.get_dashboard_statistics()
            return f"Current verified money at risk is {summary['total_outstanding']} across {summary['attention_cases']} attention cases.", ["get_dashboard_statistics"], []
        if "requires my approval" in query or "require my approval" in query:
            summary = self.tools.get_dashboard_statistics()
            return f"{summary['pending_approval']} investigated cases currently require a human approval decision.", ["get_dashboard_statistics"], []
        if "highest-risk" in query or "highest risk" in query:
            cases = self.tools.get_high_risk_cases()
            labels = ", ".join(item["case_id"] for item in cases) or "none currently classified high risk"
            return f"High-risk cases: {labels}.", ["get_high_risk_cases"], []
        if "over 90" in query or "older than 90" in query:
            cases = self.tools.get_cases_overdue(90)
            labels = ", ".join(item["case_id"] for item in cases) or "none in the investigated set"
            return f"Investigated cases over 90 days overdue: {labels}.", ["get_cases_overdue"], []
        if "run verification" in query or "verify again" in query:
            finding = self.tools.rerun_verification(case_id)
            amount = finding.financial_state.verified_outstanding if finding.financial_state else "unavailable"
            return f"Verification reran from preserved evidence. Status: {finding.status.value}; verified outstanding: {amount}.", ["rerun_verification"], self._verification_evidence(finding)
        if "recalculate" in query or "how much" in query or "outstanding" in query:
            state = self.tools.calculate_current_outstanding(case_id)
            if state is None:
                return "No verified financial state is available yet. Start the investigation first.", ["calculate_current_outstanding"], []
            return (
                f"The verified amount to recover is {_plain_inr(state.verified_outstanding)}. "
                f"This is the original invoice of {_plain_inr(state.invoice_principal)}, minus "
                f"{_plain_inr(state.verified_payments)} in confirmed payments, "
                f"{_plain_inr(state.approved_credits)} in approved credits, and "
                f"{_plain_inr(state.verified_contractual_deductions)} in verified contract deductions.",
                ["calculate_current_outstanding"], [],
            )
        if "document agent" in query or "document intelligence" in query:
            findings = [
                item for item in DOCUMENT_FINDINGS.values() if item.case_id == case_id
            ]
            if not findings:
                return "No Document Intelligence finding is available yet.", ["get_document_findings"], []
            completed = sum(item.extraction_status == "completed" for item in findings)
            low_confidence = sum(item.classification_confidence < 0.7 for item in findings)
            ids = [citation.evidence_id for item in findings for citation in item.evidence]
            return (
                f"Document Intelligence processed {len(findings)} documents; {completed} completed and "
                f"{low_confidence} require confidence review.",
                ["get_document_findings"], ids[:8],
            )
        if "payment agent" in query or "payment reconciliation" in query or "payment mismatch" in query:
            finding = self.tools.get_payment_summary(case_id)
            if finding is None:
                return "No Payment Reconciliation finding is available yet.", ["get_payment_summary"], []
            summary = finding.financial_summary
            ids = [citation.evidence_id for citation in finding.evidence]
            return (
                f"Payment Reconciliation verified {summary.verified_payments} in payments and "
                f"{summary.approved_credits} in credits. Unapplied payments are "
                f"{summary.unapplied_payments}; current outstanding is {summary.verified_outstanding}.",
                ["get_payment_summary"], ids[:8],
            )
        if "evidence" in query and any(word in query for word in ("contradict", "support", "claim", "customer")):
            claims = self.tools.get_evidence_for_claim(case_id, query)
            if not claims:
                return "No matching Evidence Agent claim is available yet.", ["get_evidence_for_claim"], []
            relevant = [
                claim for claim in claims
                if claim["status"] in {"contradicted", "conflicting", "ambiguous", "missing_evidence"}
            ] or claims
            summary = "; ".join(f"{item['claim']} ({item['status']})" for item in relevant[:4])
            ids = [
                link["evidence_id"] for item in relevant
                for link in (*item["supporting_evidence"], *item["contradicting_evidence"])
            ]
            return f"Evidence Agent findings: {summary}.", ["get_evidence_for_claim"], list(dict.fromkeys(ids))[:8]
        if "show" in query and "evidence" in query:
            evidence = self.tools.get_evidence(case_id)
            ids = [item["evidence_id"] for item in evidence]
            summary = "; ".join(
                f"{item['document_name']} ({item.get('section') or item.get('location') or 'source'}): {item['extracted_text'][:120]}"
                for item in evidence[:8]
            )
            return f"I found {len(evidence)} cited evidence items. {summary}", ["get_evidence"], ids[:8]
        if "evidence agent" in query:
            finding = self.tools.get_evidence_findings(case_id)
            if finding is None:
                return "No Evidence Agent finding is available yet.", ["get_evidence_findings"], []
            stats = finding.statistics
            ids = sorted({link.evidence_id for link in finding.evidence})
            return (
                f"Evidence Agent evaluated {stats.total_claims} claims: {stats.supported_claims} supported, "
                f"{stats.contradicted_claims} contradicted, {stats.conflicting_claims} conflicting, "
                f"and {stats.missing_evidence_claims} missing evidence.",
                ["get_evidence_findings"], ids[:8],
            )
        if "contract" in query or "clause" in query:
            finding = self.tools.get_contract_summary(case_id)
            if finding is None:
                return "No Contract finding is available yet.", ["get_contract_summary"], []
            supported = [rule for rule in finding.rules if rule.status.value != "not_found"]
            text_value = "; ".join(f"{rule.category.value}: {rule.status.value}" for rule in supported)
            ids = [item for rule in supported for item in rule.evidence_ids]
            return f"Based on the supplied contract: {text_value}. This is not definitive legal advice.", ["get_contract_summary"], ids
        if "missing" in query:
            finding = self.tools.get_verification(case_id)
            values = finding.missing_evidence if finding else ["Verification has not run."]
            return f"Missing evidence: {'; '.join(values) if values else 'none identified' }.", ["get_verification"], []
        if "conflict" in query or "why was verification" in query:
            conflicts = self.tools.get_conflicts(case_id)
            return f"Verification was used to independently check these conflicts: {'; '.join(conflicts) if conflicts else 'no unresolved conflicts remain'}.", ["get_conflicts"], []
        if (
            "what should" in query
            or "negotiation" in query
            or "escalation" in query
            or ("recommendation" in query and ("why" in query or "rationale" in query))
            or query == "why?"
        ):
            finding = self.tools.get_recommendation(case_id)
            if finding is None:
                return "No recommendation is available yet. Start the investigation first.", ["get_recommendation"], []
            return f"Recommended action: {finding.primary_action.value}. {finding.rationale} Human approval is required.", ["get_recommendation"], finding.evidence_ids
        if "prepare" in query and ("reminder" in query or "draft" in query):
            draft = self.tools.prepare_recovery_draft(case_id)
            if draft is None:
                return "No safe external draft is available for the current recommendation; human review is required.", ["prepare_recovery_draft"], []
            return f"Draft prepared but not sent. Subject: {draft.subject}\n\n{draft.body}", ["prepare_recovery_draft"], []
        if "which agent" in query:
            findings = self.tools.get_agent_findings(case_id)
            return f"Completed agent findings: {', '.join(findings)}.", ["get_agent_findings"], []
        if "timeline" in query or "what is happening" in query or "status" in query:
            summary = self.tools.get_case_summary(case_id)
            timeline = self.tools.get_timeline(case_id)
            return (
                f"Case lifecycle: {summary['lifecycle']}. Verification: {summary['verification_status'] or 'not run'}. "
                f"Recommendation: {summary['recommended_action'] or 'not ready'}. {len(timeline)} real workflow events are recorded.",
                ["get_case_summary", "get_timeline"], [],
            )
        return (
            "I can report case status, verified outstanding, evidence, conflicts, contract clauses, recommendation rationale, rerun Verification, or prepare the approved draft type. I will not invent case facts.",
            [], [],
        )

    def apply_approval(self, case_id: str, request: SupervisorApprovalRequest) -> SupervisorRunResult:
        state = self.tools.get_case_state(case_id)
        if case_id not in RECOVERY_RECOMMENDATIONS or case_id not in SUPERVISOR_RUNS:
            raise ValueError("No recommendation is awaiting approval")
        state.human_approval = request.decision
        if request.decision == "approved":
            event_type = SupervisorEventType.APPROVED
            lifecycle = CaseLifecycle.APPROVED
            message = "The recommendation was approved. No external action was executed automatically."
        elif request.decision == "rejected":
            event_type = SupervisorEventType.REJECTED
            lifecycle = CaseLifecycle.HUMAN_REVIEW
            message = "The recommendation was rejected and returned for human review."
        else:
            event_type = SupervisorEventType.REVISION_REQUESTED
            lifecycle = CaseLifecycle.HUMAN_REVIEW
            message = "Revision was requested; the recommendation remains unexecuted."
        if request.note:
            message += f" Reviewer note: {request.note}"
        self.tools.append_event(case_id, event_type, "Supervisor", lifecycle, message)
        previous = SUPERVISOR_RUNS[case_id]
        updated = previous.model_copy(update={
            "lifecycle": lifecycle,
            "events": list(SUPERVISOR_EVENTS[case_id]),
            "supervisor_message": message,
        })
        SUPERVISOR_RUNS[case_id] = updated
        return updated

    @staticmethod
    def _verification_evidence(finding) -> list[str]:
        return sorted({evidence_id for check in finding.checks for evidence_id in check.evidence_ids})

"""Controlled real tools available to the Supervisor agent."""
from __future__ import annotations

import uuid
from pathlib import Path

from agents.contract_intelligence import ContractIntelligenceAgent
from agents.document_intelligence import DocumentIntelligenceAgent
from agents.payment_reconciliation import PaymentReconciliationAgent
from agents.recovery_strategy import RecoveryStrategistAgent
from agents.verification import VerificationAgent
from agents.evidence import EvidenceAgent
from agents.delivery_intelligence import DeliveryIntelligenceAgent
from contract_processing.loader import contract_paths
from models.domain import TimelineEvent
from payment_processing.loader import load_payment_case_from_documents
from schemas.contract_intelligence import ContractRuleStatus
from schemas.recovery_strategy import RecoveryStrategyInput
from schemas.supervisor import CaseLifecycle, SupervisorEvent, SupervisorEventType
from schemas.verification import VerificationInput, VerificationStatus
from schemas.evidence import EvidenceAgentInput
from services.demo import DATASET_ROOT
from core.settings import PROJECT_ROOT
from services.document_store import resolve_storage_key
from services.analytics import attention_cases, dashboard_summary
from services.store import (
    CASES,
    CASE_LIFECYCLES,
    CONTRACT_FINDINGS,
    DOCUMENT_FINDINGS,
    EVIDENCE_FINDINGS,
    DELIVERY_FINDINGS,
    PAYMENT_FINDINGS,
    RECOVERY_RECOMMENDATIONS,
    SUPERVISOR_EVENTS,
    VERIFICATION_FINDINGS,
)
from verification_processing.loader import source_snapshots


class SupervisorToolError(ValueError):
    pass


class SupervisorTools:
    def __init__(self):
        self.document_agent = DocumentIntelligenceAgent()
        self.payment_agent = PaymentReconciliationAgent()
        self.contract_agent = ContractIntelligenceAgent()
        self.evidence_agent = EvidenceAgent()
        self.delivery_agent = DeliveryIntelligenceAgent()
        self.verification_agent = VerificationAgent()
        self.strategy_agent = RecoveryStrategistAgent()

    def resolve_case_documents(self, case_id: str) -> dict[str, Path]:
        state = self._case(case_id)
        documents: dict[str, Path] = {}
        for metadata in state.documents:
            name = str(metadata.get("name") or "")
            details = metadata.get("metadata", {})
            storage_key = details.get("storage_key")
            if storage_key:
                documents[name] = resolve_storage_key(storage_key)
                continue
            if details.get("source") == "supplied_dataset":
                corpus_roots = {
                    "data": DATASET_ROOT,
                    "recoveros": PROJECT_ROOT / "demo_data" / "source" / "RecoverOS_Dataset" / "cases",
                    "recoveros_structured": PROJECT_ROOT / "demo_data" / "source" / "RecoverOS_Structured_Case_Dataset" / "cases",
                }
                corpus = str(details.get("corpus") or "data")
                if corpus not in corpus_roots:
                    raise SupervisorToolError("Dataset corpus is not allowlisted")
                case_root = (corpus_roots[corpus] / case_id).resolve()
                candidate = (case_root / str(details.get("relative_path", ""))).resolve()
                if case_root not in candidate.parents or candidate.name.casefold() == "ground_truth.json":
                    raise SupervisorToolError("Dataset document path is outside the safe case boundary")
                if candidate.is_file():
                    documents[name] = candidate
        if not documents:
            raise SupervisorToolError("No case-owned raw documents are available")
        return documents

    def get_case_state(self, case_id: str):
        return self._case(case_id)

    def get_case_summary(self, case_id: str) -> dict:
        state = self._case(case_id)
        verification = VERIFICATION_FINDINGS.get(case_id)
        recommendation = RECOVERY_RECOMMENDATIONS.get(case_id)
        return {
            "case_id": case_id,
            "customer": state.customer,
            "lifecycle": CASE_LIFECYCLES.get(case_id, CaseLifecycle.NEW).value,
            "document_count": len(state.documents),
            "verification_status": verification.status.value if verification else None,
            "verified_outstanding": (
                str(verification.financial_state.verified_outstanding)
                if verification and verification.financial_state else None
            ),
            "recommended_action": recommendation.primary_action.value if recommendation else None,
            "approval": state.human_approval,
        }

    def get_documents(self, case_id: str) -> list[dict]:
        return self._case(case_id).documents

    def get_evidence(self, case_id: str) -> list[dict]:
        self._case(case_id)
        citations = []
        for finding in DOCUMENT_FINDINGS.values():
            if finding.case_id == case_id:
                citations.extend(finding.evidence)
        if case_id in PAYMENT_FINDINGS:
            citations.extend(PAYMENT_FINDINGS[case_id].evidence)
        if case_id in CONTRACT_FINDINGS:
            citations.extend(CONTRACT_FINDINGS[case_id].evidence)
        unique = {item.evidence_id: item for item in citations}
        return [item.model_dump(mode="json") for item in unique.values()]

    def get_evidence_findings(self, case_id: str):
        self._case(case_id)
        return EVIDENCE_FINDINGS.get(case_id)

    def get_evidence_for_claim(self, case_id: str, query: str) -> list[dict]:
        finding = self.get_evidence_findings(case_id)
        if finding is None:
            return []
        terms = {term for term in query.casefold().split() if len(term) > 3}
        matches = [
            claim for claim in finding.findings
            if not terms or terms.intersection(claim.claim.casefold().split())
        ]
        return [claim.model_dump(mode="json") for claim in matches[:8]]

    def get_payment_summary(self, case_id: str):
        self._case(case_id)
        return PAYMENT_FINDINGS.get(case_id)

    def get_contract_summary(self, case_id: str):
        self._case(case_id)
        return CONTRACT_FINDINGS.get(case_id)

    def get_delivery_summary(self, case_id: str):
        self._case(case_id)
        return DELIVERY_FINDINGS.get(case_id)

    def get_agent_findings(self, case_id: str) -> dict:
        return self._case(case_id).agent_findings

    def get_conflicts(self, case_id: str) -> list[str]:
        self._case(case_id)
        verification = VERIFICATION_FINDINGS.get(case_id)
        if verification:
            return [*verification.resolved_conflicts, *verification.unresolved_conflicts]
        return self.detect_conflicts(case_id)

    def get_verification(self, case_id: str):
        self._case(case_id)
        return VERIFICATION_FINDINGS.get(case_id)

    def get_recommendation(self, case_id: str):
        self._case(case_id)
        return RECOVERY_RECOMMENDATIONS.get(case_id)

    def get_timeline(self, case_id: str) -> list[SupervisorEvent]:
        self._case(case_id)
        return SUPERVISOR_EVENTS.get(case_id, [])

    def get_high_risk_cases(self) -> list[dict]:
        results = []
        for case_id, recommendation in RECOVERY_RECOMMENDATIONS.items():
            factor = next(
                (item for item in recommendation.considered_factors if item.startswith("relationship_risk=")),
                "relationship_risk=unknown",
            )
            if factor.endswith("high"):
                results.append(self.get_case_summary(case_id))
        return results

    def get_cases_overdue(self, minimum_days: int) -> list[dict]:
        results = []
        for case_id, recommendation in RECOVERY_RECOMMENDATIONS.items():
            factor = next(
                (item for item in recommendation.considered_factors if item.startswith("days_overdue=")),
                None,
            )
            if factor and int(factor.split("=", 1)[1]) > minimum_days:
                results.append(self.get_case_summary(case_id))
        return results

    def get_attention_cases(self) -> list[dict]:
        return attention_cases()

    def get_dashboard_statistics(self) -> dict:
        return dashboard_summary()

    def get_cases_with_missing_evidence(self) -> list[dict]:
        return [
            self.get_case_summary(case_id) | {"missing_evidence": finding.missing_evidence}
            for case_id, finding in VERIFICATION_FINDINGS.items() if finding.missing_evidence
        ]

    def get_payment_mismatch_cases(self) -> list[dict]:
        return [
            self.get_case_summary(case_id) | {"issues": finding.unresolved_issues}
            for case_id, finding in PAYMENT_FINDINGS.items() if finding.unresolved_issues
        ]

    def get_unresolved_conflict_cases(self) -> list[dict]:
        return [
            self.get_case_summary(case_id) | {"conflicts": finding.unresolved_conflicts}
            for case_id, finding in VERIFICATION_FINDINGS.items() if finding.unresolved_conflicts
        ]

    def calculate_current_outstanding(self, case_id: str):
        verification = self.get_verification(case_id)
        return verification.financial_state if verification else None

    def run_document_agent(self, case_id: str, force: bool = False):
        state = self._case(case_id)
        documents = self.resolve_case_documents(case_id)
        findings = []
        by_name = {item.get("name"): item for item in state.documents}
        for name, path in documents.items():
            metadata = by_name.get(name, {})
            document_id = str(metadata.get("id") or f"{case_id}-{name}")
            finding = DOCUMENT_FINDINGS.get(document_id)
            if force or finding is None:
                finding = self.document_agent.analyze(case_id, path, document_id)
                DOCUMENT_FINDINGS[document_id] = finding
            findings.append(finding)
        state.agent_findings["document_intelligence"] = {
            "documents": len(findings),
            "failed": sum(item.extraction_status != "completed" for item in findings),
        }
        return findings

    def run_payment_agent(self, case_id: str, force: bool = False):
        if not force and case_id in PAYMENT_FINDINGS:
            return PAYMENT_FINDINGS[case_id]
        finding = self.payment_agent.reconcile(
            load_payment_case_from_documents(case_id, self.resolve_case_documents(case_id))
        )
        PAYMENT_FINDINGS[case_id] = finding
        self._case(case_id).agent_findings["payment_reconciliation"] = finding.model_dump(mode="json")
        return finding

    def run_contract_agent(self, case_id: str, force: bool = False):
        if not force and case_id in CONTRACT_FINDINGS:
            return CONTRACT_FINDINGS[case_id]
        documents = self.resolve_case_documents(case_id)
        paths = [path for name, path in documents.items() if "contract" in name.casefold()]
        finding = self.contract_agent.analyze_paths(case_id, paths)
        CONTRACT_FINDINGS[case_id] = finding
        self._case(case_id).agent_findings["contract_intelligence"] = finding.model_dump(mode="json")
        return finding

    def run_evidence_agent(self, case_id: str, force: bool = False):
        if not force and case_id in EVIDENCE_FINDINGS:
            return EVIDENCE_FINDINGS[case_id]
        state = self._case(case_id)
        document_findings = [
            finding for finding in DOCUMENT_FINDINGS.values() if finding.case_id == case_id
        ]
        if not document_findings or case_id not in PAYMENT_FINDINGS:
            raise SupervisorToolError("Document and Payment findings are required before Evidence analysis")
        finding = self.evidence_agent.analyze(EvidenceAgentInput(
            case_id=case_id,
            document_findings=document_findings,
            payment_finding=PAYMENT_FINDINGS[case_id],
            contract_finding=CONTRACT_FINDINGS.get(case_id),
        ))
        EVIDENCE_FINDINGS[case_id] = finding
        state.agent_findings["evidence"] = finding.model_dump(mode="json")
        return finding

    def run_delivery_agent(self, case_id: str, force: bool = False):
        if not force and case_id in DELIVERY_FINDINGS:
            return DELIVERY_FINDINGS[case_id]
        findings = [item for item in DOCUMENT_FINDINGS.values() if item.case_id == case_id]
        if not findings:
            raise SupervisorToolError("Document findings are required before Delivery analysis")
        finding = self.delivery_agent.analyze(case_id, findings)
        DELIVERY_FINDINGS[case_id] = finding
        self._case(case_id).agent_findings["delivery_intelligence"] = finding.model_dump(mode="json")
        return finding

    def run_verification_agent(self, case_id: str, force: bool = False):
        if not force and case_id in VERIFICATION_FINDINGS:
            return VERIFICATION_FINDINGS[case_id]
        state = self._case(case_id)
        documents = self.resolve_case_documents(case_id)
        paths = list(documents.values())
        alias = {path.name: name for name, path in documents.items()}
        document_findings = [
            DOCUMENT_FINDINGS[item["id"]]
            for item in state.documents
            if item.get("id") in DOCUMENT_FINDINGS
        ]
        finding = self.verification_agent.verify(VerificationInput(
            case_id=case_id,
            document_findings=document_findings,
            payment_finding=PAYMENT_FINDINGS.get(case_id),
            contract_finding=CONTRACT_FINDINGS.get(case_id),
            evidence_finding=EVIDENCE_FINDINGS.get(case_id),
            sources=source_snapshots(paths, alias),
        ))
        VERIFICATION_FINDINGS[case_id] = finding
        state.agent_findings["verification"] = finding.model_dump(mode="json")
        return finding

    def run_strategy_agent(self, case_id: str, context: dict, force: bool = False):
        if not force and case_id in RECOVERY_RECOMMENDATIONS:
            return RECOVERY_RECOMMENDATIONS[case_id]
        verification = VERIFICATION_FINDINGS.get(case_id)
        if verification is None:
            raise SupervisorToolError("Verification is required before strategy")
        finding = self.strategy_agent.recommend(RecoveryStrategyInput(
            case_id=case_id,
            verification_finding=verification,
            payment_finding=PAYMENT_FINDINGS.get(case_id),
            contract_finding=CONTRACT_FINDINGS.get(case_id),
            **context,
        ))
        RECOVERY_RECOMMENDATIONS[case_id] = finding
        self._case(case_id).agent_findings["recovery_strategy"] = finding.model_dump(mode="json")
        return finding

    def rerun_verification(self, case_id: str):
        return self.run_verification_agent(case_id, force=True)

    def prepare_recovery_draft(self, case_id: str):
        recommendation = self.get_recommendation(case_id)
        return recommendation.draft if recommendation else None

    def request_human_review(self, case_id: str, reason: str) -> SupervisorEvent:
        return self.append_event(
            case_id,
            SupervisorEventType.APPROVAL_REQUIRED,
            "Supervisor",
            CaseLifecycle.HUMAN_REVIEW,
            reason,
        )

    def detect_conflicts(self, case_id: str) -> list[str]:
        conflicts: list[str] = []
        payment = PAYMENT_FINDINGS.get(case_id)
        contract = CONTRACT_FINDINGS.get(case_id)
        if payment and payment.unresolved_issues:
            conflicts.extend(payment.unresolved_issues)
        if contract:
            if contract.analysis_status == "missing_contract":
                conflicts.append("Contract evidence is missing.")
            conflicts.extend(
                f"Ambiguous contract rule: {rule.category.value}"
                for rule in contract.rules if rule.status == ContractRuleStatus.AMBIGUOUS
            )
        evidence = EVIDENCE_FINDINGS.get(case_id)
        if evidence:
            conflicts.extend(
                claim.claim for claim in evidence.findings
                if claim.status.value in {"contradicted", "conflicting", "ambiguous", "missing_evidence"}
            )
        delivery = DELIVERY_FINDINGS.get(case_id)
        if delivery and delivery.requires_review:
            conflicts.extend(delivery.missing_information)
        return conflicts

    def append_event(
        self,
        case_id: str,
        event_type: SupervisorEventType,
        agent: str,
        lifecycle: CaseLifecycle,
        message: str,
        evidence_ids: list[str] | None = None,
        **audit,
    ) -> SupervisorEvent:
        state = self._case(case_id)
        event = SupervisorEvent(
            event_id=f"event-{uuid.uuid4()}",
            case_id=case_id,
            event_type=event_type,
            agent=agent,
            lifecycle=lifecycle,
            message=message,
            evidence_ids=evidence_ids or [],
            **audit,
        )
        SUPERVISOR_EVENTS.setdefault(case_id, []).append(event)
        CASE_LIFECYCLES[case_id] = lifecycle
        state.timeline.append(TimelineEvent(agent=agent, status=event_type.value, message=message))
        return event

    @staticmethod
    def _case(case_id: str):
        if case_id not in CASES:
            raise SupervisorToolError("Case not found")
        return CASES[case_id]

"""Adapters from tested domain findings to the shared Update 1.1 result shape."""
from __future__ import annotations

from statistics import fmean

from schemas.agent_output import AgentName, AgentResultStatus, StructuredAgentResult, StructuredFinding
from schemas.contract_intelligence import ContractFinding, ContractRuleStatus
from schemas.document_intelligence import DocumentFinding
from schemas.delivery_intelligence import DeliveryFinding
from schemas.evidence import EvidenceFinding
from schemas.payment_reconciliation import PaymentFinding
from schemas.recovery_strategy import RecoveryRecommendation
from schemas.supervisor import SupervisorRunResult
from schemas.verification import VerificationFinding, VerificationStatus


def _mean(values: list[float]) -> float:
    return round(fmean(values), 4) if values else 0.0


def document_result(case_id: str, findings: list[DocumentFinding]) -> StructuredAgentResult:
    evidence_ids = [item.evidence_id for finding in findings for item in finding.evidence]
    errors = [error for finding in findings for error in finding.errors]
    warnings = [warning for finding in findings for warning in finding.warnings]
    failed = sum(finding.extraction_status != "completed" for finding in findings)
    missing = sum(len(finding.missing_fields) for finding in findings)
    return StructuredAgentResult(
        agent_name=AgentName.DOCUMENT,
        case_id=case_id,
        status=AgentResultStatus.FAILED if findings and failed == len(findings) else (
            AgentResultStatus.NEEDS_REVIEW if failed or missing else AgentResultStatus.COMPLETED
        ),
        summary=f"Processed {len(findings)} documents and extracted {sum(len(item.fields) for item in findings)} cited fields.",
        findings=[
            StructuredFinding(
                subject=item.document_name,
                status=item.extraction_status,
                detail=f"Classified as {item.document_type.value}; {len(item.fields)} fields extracted.",
                evidence_ids=[evidence.evidence_id for evidence in item.evidence],
                confidence=item.classification_confidence,
            ) for item in findings
        ],
        statistics={
            "documents_processed": len(findings),
            "fields_extracted": sum(len(item.fields) for item in findings),
            "missing_fields": missing,
            "failed_documents": failed,
            "prompt_injection_flags": sum(item.prompt_injection_detected for item in findings),
        },
        evidence_ids=evidence_ids,
        warnings=warnings,
        errors=errors,
        confidence=_mean([item.classification_confidence for item in findings]),
        requires_review=bool(failed or missing),
        provider=("gemini+validated_rules" if any("gemini" in item.extraction_provider for item in findings) else "deterministic_rules"),
    )


def payment_result(finding: PaymentFinding) -> StructuredAgentResult:
    dispositions = [*finding.payments, *finding.credits]
    evidence_ids = [item.evidence_id for item in finding.evidence]
    return StructuredAgentResult(
        agent_name=AgentName.PAYMENT,
        case_id=finding.case_id,
        status=AgentResultStatus.NEEDS_REVIEW if finding.unresolved_issues else AgentResultStatus.COMPLETED,
        summary=f"Verified outstanding is {finding.financial_summary.verified_outstanding}; {len(finding.unresolved_issues)} reconciliation issues remain.",
        findings=[
            StructuredFinding(
                subject=getattr(item, "payment_id", getattr(item, "credit_id", "transaction")),
                status=item.decision.value,
                detail=item.reason,
                evidence_ids=item.evidence_ids,
                confidence=getattr(item, "match_confidence", 1.0),
            ) for item in dispositions
        ],
        statistics={
            "invoice_amount": float(finding.financial_summary.invoice_amount),
            "verified_payments": float(finding.financial_summary.verified_payments),
            "approved_credits": float(finding.financial_summary.approved_credits),
            "outstanding": float(finding.financial_summary.verified_outstanding),
            "transactions": len(finding.payments),
            "credits": len(finding.credits),
            "unresolved_issues": len(finding.unresolved_issues),
        },
        evidence_ids=evidence_ids,
        warnings=list(finding.unresolved_issues),
        confidence=_mean([getattr(item, "match_confidence", 1.0) for item in dispositions]) if dispositions else 1.0,
        requires_review=bool(finding.unresolved_issues),
        provider="deterministic_financial_engine",
    )


def contract_result(finding: ContractFinding) -> StructuredAgentResult:
    active = [item for item in finding.rules if item.status != ContractRuleStatus.NOT_FOUND]
    ambiguous = [item for item in active if item.status == ContractRuleStatus.AMBIGUOUS]
    return StructuredAgentResult(
        agent_name=AgentName.CONTRACT,
        case_id=finding.case_id,
        status=AgentResultStatus.FAILED if finding.analysis_status == "failed" else (
            AgentResultStatus.NEEDS_REVIEW if finding.analysis_status != "completed" else AgentResultStatus.COMPLETED
        ),
        summary=f"Found {len(active)} commercial rules; {len(ambiguous)} are ambiguous.",
        findings=[StructuredFinding(
            subject=item.category.value,
            status=item.status.value,
            detail=item.interpretation,
            evidence_ids=item.evidence_ids,
            confidence=item.confidence,
        ) for item in active],
        statistics={
            "rules_found": len(active),
            "supported_rules": sum(item.status == ContractRuleStatus.SUPPORTED for item in active),
            "ambiguous_rules": len(ambiguous),
            "missing_categories": len(finding.missing_categories),
        },
        evidence_ids=[item.evidence_id for item in finding.evidence],
        warnings=list(finding.unresolved_issues),
        confidence=_mean([item.confidence for item in active]),
        requires_review=finding.analysis_status != "completed",
        provider="deterministic_clause_rules",
    )


def delivery_result(finding: DeliveryFinding) -> StructuredAgentResult:
    status = AgentResultStatus.NEEDS_REVIEW if finding.requires_review else AgentResultStatus.COMPLETED
    detail = (
        f"Promised {finding.expected_delivery_date or 'unknown'}; "
        f"actual {finding.actual_delivery_date or 'unknown'}; "
        f"delay {finding.delay_days if finding.delay_days is not None else 'unknown'} day(s)."
    )
    return StructuredAgentResult(
        agent_name=AgentName.DELIVERY,
        case_id=finding.case_id,
        status=status,
        summary=finding.semantic_summary or "Delivery evidence was analyzed.",
        findings=[StructuredFinding(
            subject="delivery_performance",
            status="needs_review" if finding.requires_review else "established",
            detail=detail,
            evidence_ids=finding.evidence_ids,
            confidence=finding.confidence,
        )],
        statistics={
            "delivery_delay_days": finding.delay_days or 0,
            "ordered_quantity": finding.quantity_ordered or "unknown",
            "delivered_quantity": finding.quantity_delivered or "unknown",
            "missing_information": len(finding.missing_information),
        },
        evidence_ids=finding.evidence_ids,
        warnings=[*finding.warnings, *finding.missing_information],
        confidence=finding.confidence,
        requires_review=finding.requires_review,
        provider=finding.reasoning_provider,
    )


def verification_result(finding: VerificationFinding) -> StructuredAgentResult:
    review = finding.status in {
        VerificationStatus.CONFLICT_UNRESOLVED,
        VerificationStatus.INSUFFICIENT_EVIDENCE,
        VerificationStatus.HUMAN_REVIEW_REQUIRED,
    }
    evidence_ids = sorted({value for check in finding.checks for value in check.evidence_ids})
    return StructuredAgentResult(
        agent_name=AgentName.VERIFICATION,
        case_id=finding.case_id,
        status=AgentResultStatus.NEEDS_REVIEW if review else AgentResultStatus.COMPLETED,
        summary=f"Verification status is {finding.status.value}; {len(finding.unresolved_conflicts)} conflicts remain unresolved.",
        findings=[StructuredFinding(
            subject=item.subject,
            status=item.status.value,
            detail=item.conclusion,
            evidence_ids=item.evidence_ids,
            confidence=1.0 if not item.requires_human_review else 0.5,
        ) for item in finding.checks],
        statistics={
            "checks": len(finding.checks),
            "resolved_conflicts": len(finding.resolved_conflicts),
            "unresolved_conflicts": len(finding.unresolved_conflicts),
            "missing_evidence": len(finding.missing_evidence),
            "citation_validity": (
                finding.evidence_audit.valid_citations / finding.evidence_audit.total_citations
                if finding.evidence_audit.total_citations else 1.0
            ),
        },
        evidence_ids=evidence_ids,
        warnings=[*finding.unresolved_conflicts, *finding.missing_evidence],
        confidence=(finding.evidence_audit.valid_citations / finding.evidence_audit.total_citations if finding.evidence_audit.total_citations else 1.0),
        requires_review=review,
        provider="deterministic_independent_verification",
    )


def evidence_result(finding: EvidenceFinding) -> StructuredAgentResult:
    return StructuredAgentResult(
        agent_name=AgentName.EVIDENCE,
        case_id=finding.case_id,
        status=AgentResultStatus.NEEDS_REVIEW if finding.requires_review else AgentResultStatus.COMPLETED,
        summary=finding.summary,
        findings=[StructuredFinding(
            subject=item.subject,
            status=item.status.value,
            detail=item.reasoning,
            evidence_ids=[link.evidence_id for link in (*item.supporting_evidence, *item.contradicting_evidence)],
            confidence=item.confidence,
        ) for item in finding.findings],
        statistics={
            "total_claims": finding.statistics.total_claims,
            "supported_claims": finding.statistics.supported_claims,
            "contradicted_claims": finding.statistics.contradicted_claims,
            "conflicting_claims": finding.statistics.conflicting_claims,
            "ambiguous_claims": finding.statistics.ambiguous_claims,
            "missing_evidence_claims": finding.statistics.missing_evidence_claims,
            "supporting_links": finding.statistics.supporting_links,
            "contradicting_links": finding.statistics.contradicting_links,
        },
        evidence_ids=sorted({item.evidence_id for item in finding.evidence}),
        warnings=finding.warnings,
        errors=finding.errors,
        confidence=finding.confidence,
        requires_review=finding.requires_review,
        provider=finding.reasoning_provider,
    )


def recovery_result(finding: RecoveryRecommendation) -> StructuredAgentResult:
    return StructuredAgentResult(
        agent_name=AgentName.RECOVERY,
        case_id=finding.case_id,
        status=AgentResultStatus.NEEDS_REVIEW if finding.primary_action.value == "human_review" else AgentResultStatus.COMPLETED,
        summary=f"Recommended action: {finding.primary_action.value}. {finding.rationale}",
        findings=[StructuredFinding(
            subject="recommended_action", status=finding.primary_action.value,
            detail=finding.rationale, evidence_ids=finding.evidence_ids, confidence=finding.confidence,
        )],
        statistics={"alternatives": len(finding.alternatives), "prerequisites": len(finding.prerequisites)},
        evidence_ids=finding.evidence_ids,
        warnings=finding.prerequisites,
        confidence=finding.confidence,
        requires_review=True,
        provider="deterministic_safety_policy",
    )


def supervisor_result(finding: SupervisorRunResult) -> StructuredAgentResult:
    recommendation = finding.recommendation
    return StructuredAgentResult(
        agent_name=AgentName.SUPERVISOR,
        case_id=finding.case_id,
        status=AgentResultStatus.NEEDS_REVIEW if finding.approval_required else AgentResultStatus.COMPLETED,
        summary=finding.supervisor_message,
        findings=([StructuredFinding(
            subject="recommendation", status=recommendation.primary_action.value,
            detail=recommendation.rationale, evidence_ids=recommendation.evidence_ids,
            confidence=recommendation.confidence,
        )] if recommendation else []),
        statistics={"workflow_steps": len(finding.route), "tools_used": len(finding.tools_used), "events": len(finding.events)},
        evidence_ids=recommendation.evidence_ids if recommendation else [],
        confidence=recommendation.confidence if recommendation else 0.0,
        requires_review=finding.approval_required,
        provider="langgraph+controlled_tools",
    )

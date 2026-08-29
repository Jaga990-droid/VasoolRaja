from pathlib import Path

import pytest

from agents.contract_intelligence import ContractIntelligenceAgent
from contract_processing.loader import contract_paths
from evaluation.contract_evaluator import run_contract_benchmark
from schemas.contract_intelligence import ContractRuleCategory, ContractRuleStatus


ROOT = Path(__file__).resolve().parents[2]
RECOVER_OS = ROOT / "demo_data" / "source" / "RecoverOS_Dataset" / "cases"
DATA = ROOT / "demo_data" / "source" / "data"


def analyze(case_id: str):
    return ContractIntelligenceAgent().analyze_paths(case_id, contract_paths(RECOVER_OS / case_id))


def rule(result, category: ContractRuleCategory):
    return next(item for item in result.rules if item.category == category)


def test_rec_2001_extracts_supported_terms_with_clause_citations():
    result = analyze("REC-2001")

    assert result.analysis_status == "completed"
    assert result.contract_references == ["CONTRACT-2001"]
    assert rule(result, ContractRuleCategory.PAYMENT_TERMS).status == ContractRuleStatus.SUPPORTED
    assert "60" in rule(result, ContractRuleCategory.PAYMENT_TERMS).structured_value
    assert rule(result, ContractRuleCategory.QUALITY_ACCEPTANCE).status == ContractRuleStatus.SUPPORTED
    assert rule(result, ContractRuleCategory.DISPUTE_WINDOW).structured_value.replace("\n", " ") == "15 calendar days"
    assert all(item.document_name and item.page and item.section and item.extracted_text for item in result.evidence)


def test_invalid_deduction_case_preserves_the_contractual_basis():
    result = analyze("REC-2003")

    deduction = rule(result, ContractRuleCategory.DEDUCTIONS)
    late_delivery = rule(result, ContractRuleCategory.LATE_DELIVERY_CONDITIONS)
    assert deduction.status == ContractRuleStatus.SUPPORTED
    assert "without contractual basis" in deduction.interpretation
    assert late_delivery.status == ContractRuleStatus.SUPPORTED


def test_valid_late_delivery_penalty_is_extracted_without_calculating_legal_entitlement():
    result = analyze("REC-2004")

    penalty = rule(result, ContractRuleCategory.PENALTIES)
    assert penalty.status == ContractRuleStatus.SUPPORTED
    assert penalty.structured_value == "2% of order value per week"
    assert "definitive legal advice" in result.disclaimer


def test_credit_note_rule_requires_explicit_approval_in_rec_2006():
    result = analyze("REC-2006")

    credit = rule(result, ContractRuleCategory.CREDIT_NOTE_CONDITIONS)
    assert credit.status == ContractRuleStatus.SUPPORTED
    credit_quotes = [
        evidence.extracted_text for evidence in result.evidence if evidence.evidence_id in credit.evidence_ids
    ]
    assert any("ONLY once their status is\nAPPROVED" in quote for quote in credit_quotes)


def test_expired_contract_validity_window_is_extracted_in_rec_2010():
    result = analyze("REC-2010")

    validity = rule(result, ContractRuleCategory.CONTRACT_VALIDITY)
    assert validity.status == ContractRuleStatus.SUPPORTED
    assert validity.structured_value == "01 January 2026 to 30 June 2026"
    assert "renewal or extension" in validity.interpretation


def test_missing_contract_keeps_every_rule_not_found():
    result = analyze("REC-2009")

    assert result.analysis_status == "missing_contract"
    assert all(item.status == ContractRuleStatus.NOT_FOUND for item in result.rules)
    assert result.evidence == []


@pytest.mark.skipif(not (DATA / "case_001" / "contract.json").is_file(), reason="Optional data corpus is not installed")
def test_structured_json_contract_extracts_interest_sla_and_arbitration():
    result = ContractIntelligenceAgent().analyze_paths(
        "case_001", [DATA / "case_001" / "contract.json"]
    )

    assert rule(result, ContractRuleCategory.PAYMENT_TERMS).status == ContractRuleStatus.SUPPORTED
    assert "18.0" in rule(result, ContractRuleCategory.LATE_PAYMENT_INTEREST).structured_value
    assert rule(result, ContractRuleCategory.SLA_CONDITIONS).status == ContractRuleStatus.SUPPORTED
    assert rule(result, ContractRuleCategory.ESCALATION).status == ContractRuleStatus.SUPPORTED
    assert rule(result, ContractRuleCategory.ARBITRATION_RECOVERY).status == ContractRuleStatus.SUPPORTED


def test_not_found_rules_are_explicit_and_have_no_fake_evidence():
    result = analyze("REC-2005")
    termination = rule(result, ContractRuleCategory.TERMINATION)

    assert termination.status == ContractRuleStatus.NOT_FOUND
    assert termination.evidence_ids == []
    assert termination.confidence == 0


def test_every_interpreted_supported_rule_points_to_existing_evidence():
    result = analyze("REC-2007")
    evidence_ids = {item.evidence_id for item in result.evidence}

    for item in result.rules:
        if item.status != ContractRuleStatus.NOT_FOUND:
            assert item.evidence_ids
            assert set(item.evidence_ids) <= evidence_ids
            assert item.interpretation.startswith("Based on the supplied contract")


def test_private_contract_benchmark_meets_completion_thresholds():
    report = run_contract_benchmark()

    assert report.clause_retrieval_accuracy == 1.0
    assert report.rule_interpretation_accuracy == 1.0
    assert report.scenario_accuracy == 1.0
    assert report.missing_contract_accuracy == 1.0
    assert report.citation_accuracy == 1.0
    assert report.unsupported_claim_rate == 0.0

from fastapi.testclient import TestClient

from main import app, evidence_agent
from core.gemini_reasoner import GeminiReasoningResult
from services.store import (
    CASES,
    CONTRACT_FINDINGS,
    DOCUMENT_FINDINGS,
    DELIVERY_FINDINGS,
    EVIDENCE_FINDINGS,
    PAYMENT_FINDINGS,
    RECOVERY_RECOMMENDATIONS,
    CASE_LIFECYCLES,
    SUPERVISOR_CONVERSATIONS,
    SUPERVISOR_EVENTS,
    SUPERVISOR_RUNS,
    VERIFICATION_FINDINGS,
    RECOVERY_CASE_STATES,
)


client = TestClient(app)


def setup_function():
    CASES.clear()
    DOCUMENT_FINDINGS.clear()
    DELIVERY_FINDINGS.clear()
    EVIDENCE_FINDINGS.clear()
    PAYMENT_FINDINGS.clear()
    CONTRACT_FINDINGS.clear()
    VERIFICATION_FINDINGS.clear()
    RECOVERY_RECOMMENDATIONS.clear()
    CASE_LIFECYCLES.clear()
    SUPERVISOR_CONVERSATIONS.clear()
    SUPERVISOR_EVENTS.clear()
    SUPERVISOR_RUNS.clear()
    RECOVERY_CASE_STATES.clear()


def test_demo_seed_quarantines_ground_truth_and_label_data():
    seeded = client.post("/api/v1/demo/seed")

    assert seeded.status_code == 200
    cases = seeded.json()
    assert len(cases) == 10
    assert {case["case_id"] for case in cases} == {f"REC-{number}" for number in range(2001, 2011)}
    serialised = str(cases).lower()
    assert "ground_truth" not in serialised
    assert "verified_outstanding" not in serialised
    assert all(document["name"] != "ground_truth.json" for case in cases for document in case["documents"])


def test_demo_analyze_investigates_all_ten_cases_automatically():
    response = client.post("/api/v1/demo/analyze")

    assert response.status_code == 200
    result = response.json()
    assert result["total_cases"] == result["completed_cases"] == 10
    assert result["failed_cases"] == 0
    assert result["analysis_complete"] is True
    assert len(result["cases"]) == 10
    assert len(SUPERVISOR_RUNS) == 10


def test_upload_preserves_document_and_returns_structured_finding_with_case_isolation():
    created = client.post("/api/v1/cases", json={"customer": "Test MSME"})
    case_id = created.json()["case_id"]
    content = b"Invoice Number: INV-UPLOAD\nSeller: Test Seller\nBuyer: Test Buyer\nTotal Amount: INR 100\n"

    response = client.post(
        f"/api/v1/cases/{case_id}/documents",
        files={"file": ("invoice.txt", content, "text/plain")},
    )

    assert response.status_code == 200
    body = response.json()
    assert body["finding"]["document_type"] == "invoice"
    assert body["finding"]["fields"]
    assert "storage_key" in body["document"]
    assert "path" not in body["document"]
    finding = client.get(f"/api/v1/cases/{case_id}/documents/{body['document']['id']}/finding")
    assert finding.status_code == 200

    other_case_id = client.post("/api/v1/cases", json={"customer": "Other MSME"}).json()["case_id"]
    assert client.get(f"/api/v1/cases/{other_case_id}/documents/{body['document']['id']}/finding").status_code == 404


def test_full_workflow_requires_case_owned_raw_documents():
    case_id = client.post("/api/v1/cases", json={"customer": "Test MSME"}).json()["case_id"]

    result = client.post(f"/api/v1/cases/{case_id}/investigate")

    assert result.status_code == 409


def test_payment_reconciliation_endpoint_is_typed_stored_and_case_isolated():
    created = client.post(
        "/api/v1/cases",
        json={
            "customer": "Payment Test MSME",
            "invoice": {
                "number": "INV-API",
                "amount": "1000.00",
                "issue_date": "2026-07-01",
                "due_date": "2026-07-31",
            },
        },
    )
    case_id = created.json()["case_id"]
    payload = {
        "case_id": case_id,
        "invoice_number": "INV-API",
        "invoice_amount": "1000.00",
        "payments": [{
            "payment_id": "PAY-API",
            "amount": "250.00",
            "payment_date": "2026-07-10",
            "invoice_reference": "INV-API",
            "bank_reference": "UTR-API",
            "status": "COMPLETED",
            "source_document_id": "doc-payments",
            "source_document_name": "payments.csv",
            "source_row": 2,
            "raw_text": "PAY-API,2026-07-10,250.00,INV-API,UTR-API,COMPLETED",
        }],
    }

    response = client.post(f"/api/v1/cases/{case_id}/payments/reconcile", json=payload)

    assert response.status_code == 200
    assert response.json()["financial_summary"]["verified_payments"] == "250.00"
    assert response.json()["financial_summary"]["verified_outstanding"] == "750.00"
    assert client.get(f"/api/v1/cases/{case_id}/payments/finding").status_code == 200
    assert "payment_reconciliation" in client.get(f"/api/v1/cases/{case_id}").json()["agent_findings"]

    other_case_id = client.post("/api/v1/cases", json={"customer": "Other"}).json()["case_id"]
    assert client.get(f"/api/v1/cases/{other_case_id}/payments/finding").status_code == 404
    mismatched = {**payload, "case_id": other_case_id}
    assert client.post(f"/api/v1/cases/{case_id}/payments/reconcile", json=mismatched).status_code == 409


def test_contract_analysis_uses_preserved_original_and_is_case_isolated():
    case_id = client.post("/api/v1/cases", json={"customer": "Contract Test MSME"}).json()["case_id"]
    content = (
        b"SUPPLY AGREEMENT\nContract Reference: CONTRACT-API\n\n"
        b"PAYMENT TERMS\nNet 30 from invoice date.\n\n"
        b"DISPUTE WINDOW\nAny dispute must be raised within 15 calendar days.\n"
    )
    uploaded = client.post(
        f"/api/v1/cases/{case_id}/documents",
        files={"file": ("contract.txt", content, "text/plain")},
    )
    document_id = uploaded.json()["document"]["id"]

    response = client.post(
        f"/api/v1/cases/{case_id}/contracts/analyze",
        json={"document_ids": [document_id]},
    )

    assert response.status_code == 200
    body = response.json()
    assert body["contract_references"] == ["CONTRACT-API"]
    assert any(rule["category"] == "payment_terms" and rule["status"] == "supported" for rule in body["rules"])
    assert client.get(f"/api/v1/cases/{case_id}/contracts/finding").status_code == 200
    assert "contract_intelligence" in client.get(f"/api/v1/cases/{case_id}").json()["agent_findings"]

    other_case_id = client.post("/api/v1/cases", json={"customer": "Other"}).json()["case_id"]
    assert client.get(f"/api/v1/cases/{other_case_id}/contracts/finding").status_code == 404
    assert client.post(
        f"/api/v1/cases/{other_case_id}/contracts/analyze", json={"document_ids": [document_id]}
    ).status_code == 404


def test_contract_analysis_rejects_non_contract_document():
    case_id = client.post("/api/v1/cases", json={"customer": "Contract Test MSME"}).json()["case_id"]
    uploaded = client.post(
        f"/api/v1/cases/{case_id}/documents",
        files={"file": ("invoice.txt", b"Invoice Number: INV-X\nTotal Amount: INR 100\n", "text/plain")},
    )
    document_id = uploaded.json()["document"]["id"]

    response = client.post(
        f"/api/v1/cases/{case_id}/contracts/analyze", json={"document_ids": [document_id]}
    )

    assert response.status_code == 422


def test_verification_endpoint_rechecks_preserved_sources_and_stores_verified_state():
    case_id = client.post("/api/v1/cases", json={"customer": "Verification Test MSME"}).json()["case_id"]
    uploads = {
        "invoice.txt": b"""INVOICE
Invoice Number: INV-VERIFY
Invoice Date: 01 July 2026
PO Number: PO-VERIFY
Quantity: 10
Unit Price: INR 100
Total (excl. tax): INR 1000
Grand Total: INR 1180
""",
        "purchase_order.txt": b"""PURCHASE ORDER
PO Number: PO-VERIFY
PO Date: 20 June 2026
Quantity: 10
Unit Price: INR 100
""",
        "contract.txt": b"""SUPPLY AGREEMENT
Contract Reference: CONTRACT-VERIFY
PAYMENT TERMS
Net 30 from invoice date.
""",
        "payments.csv": b"""transaction_id,date,amount,invoice_reference,utr,status
TX-VERIFY,2026-07-10,400,INV-VERIFY,UTR-VERIFY,COMPLETED
""",
    }
    document_ids = {}
    for name, content in uploads.items():
        response = client.post(
            f"/api/v1/cases/{case_id}/documents",
            files={"file": (name, content, "text/plain")},
        )
        assert response.status_code == 200
        document_ids[name] = response.json()["document"]["id"]

    payment_response = client.post(
        f"/api/v1/cases/{case_id}/payments/reconcile",
        json={
            "case_id": case_id,
            "invoice_number": "INV-VERIFY",
            "invoice_amount": "1000",
            "payments": [{
                "payment_id": "TX-VERIFY",
                "amount": "400",
                "payment_date": "2026-07-10",
                "invoice_reference": "INV-VERIFY",
                "bank_reference": "UTR-VERIFY",
                "status": "COMPLETED",
                "source_document_id": document_ids["payments.csv"],
                "source_document_name": "payments.csv",
                "source_row": 2,
                "raw_text": "TX-VERIFY,2026-07-10,400,INV-VERIFY,UTR-VERIFY,COMPLETED",
            }],
        },
    )
    assert payment_response.status_code == 200
    contract_response = client.post(
        f"/api/v1/cases/{case_id}/contracts/analyze",
        json={"document_ids": [document_ids["contract.txt"]]},
    )
    assert contract_response.status_code == 200

    response = client.post(f"/api/v1/cases/{case_id}/verify")

    assert response.status_code == 200
    body = response.json()
    assert body["status"] == "verified"
    assert body["financial_state"]["verified_outstanding"] == "600"
    assert body["evidence_audit"]["valid_citations"] == body["evidence_audit"]["total_citations"]
    assert client.get(f"/api/v1/cases/{case_id}/verification").status_code == 200
    assert "verification" in client.get(f"/api/v1/cases/{case_id}").json()["agent_findings"]

    other_case_id = client.post("/api/v1/cases", json={"customer": "Other"}).json()["case_id"]
    assert client.get(f"/api/v1/cases/{other_case_id}/verification").status_code == 404


def test_verification_requires_payment_and_contract_findings():
    case_id = client.post("/api/v1/cases", json={"customer": "Unready"}).json()["case_id"]

    response = client.post(f"/api/v1/cases/{case_id}/verify")

    assert response.status_code == 409


def test_strategy_endpoint_uses_verified_state_and_never_executes_draft():
    from tests.agents.test_recovery_strategy import strategy_input

    case_id = client.post("/api/v1/cases", json={"customer": "Strategy Test MSME"}).json()["case_id"]
    prepared = strategy_input("REC-2001", days_overdue=45)
    prepared.verification_finding.case_id = case_id
    prepared.payment_finding.case_id = case_id
    prepared.contract_finding.case_id = case_id
    VERIFICATION_FINDINGS[case_id] = prepared.verification_finding
    PAYMENT_FINDINGS[case_id] = prepared.payment_finding
    CONTRACT_FINDINGS[case_id] = prepared.contract_finding

    response = client.post(
        f"/api/v1/cases/{case_id}/strategy",
        json={
            "days_overdue": 45,
            "relationship_risk": "medium",
            "dispute_status": "none",
            "previous_attempts": [],
        },
    )

    assert response.status_code == 200
    body = response.json()
    assert body["primary_action"] == "payment_followup"
    assert body["requires_human_approval"] is True
    assert body["consequential_action_executed"] is False
    assert body["draft"]["execution_status"] == "not_executed"
    assert client.get(f"/api/v1/cases/{case_id}/strategy").status_code == 200
    assert "recovery_strategy" in client.get(f"/api/v1/cases/{case_id}").json()["agent_findings"]

    other_case_id = client.post("/api/v1/cases", json={"customer": "Other"}).json()["case_id"]
    assert client.get(f"/api/v1/cases/{other_case_id}/strategy").status_code == 404


def test_strategy_requires_verification():
    case_id = client.post("/api/v1/cases", json={"customer": "Unverified"}).json()["case_id"]

    response = client.post(f"/api/v1/cases/{case_id}/strategy", json={"days_overdue": 20})

    assert response.status_code == 409


def test_supervisor_investigation_chat_events_and_approval_endpoints():
    from tests.agents.test_supervisor import register_case

    register_case("REC-2003")

    investigation = client.post(
        "/api/v1/cases/REC-2003/investigate",
        json={
            "objective": "Investigate and recommend a safe next action",
            "days_overdue": 19,
            "relationship_risk": "medium",
            "dispute_status": "open",
            "previous_attempts": [],
        },
    )

    assert investigation.status_code == 200
    body = investigation.json()
    assert body["route"] == [
        "document", "contract", "delivery", "payment", "evidence",
        "verification", "strategy", "request_approval",
    ]
    assert body["recommendation"]["primary_action"] == "negotiate"
    assert body["approval_required"] is True
    assert client.get("/api/v1/cases/REC-2003/events").json()
    assert client.get("/api/v1/cases/REC-2003/supervisor").status_code == 200
    state = client.get("/api/v1/cases/REC-2003/supervisor/state")
    assert state.status_code == 200
    assert state.json()["state_version"] == "agentic-v2"
    delivery = client.get("/api/v1/cases/REC-2003/agents/delivery_intelligence/result")
    assert delivery.status_code == 200
    assert delivery.json()["agent_name"] == "delivery_intelligence"

    summary = client.get("/api/v1/dashboard/summary")
    attention = client.get("/api/v1/dashboard/attention")
    aging = client.get("/api/v1/dashboard/aging")
    issues = client.get("/api/v1/dashboard/issues")
    assert summary.status_code == attention.status_code == aging.status_code == issues.status_code == 200
    assert summary.json()["total_cases"] == 1
    assert attention.json()[0]["case_id"] == "REC-2003"
    assert {item["bucket"] for item in aging.json()} == {"Current", "1-30", "31-60", "61-90", "90+"}
    assert client.get("/api/v1/agents/evidence/stats").status_code == 200

    class NoGemini:
        def reason(self, **kwargs):
            return GeminiReasoningResult(None)

    evidence_agent.reasoner = NoGemini()
    evidence = client.post("/api/v1/cases/REC-2003/evidence/analyze")
    assert evidence.status_code == 200
    assert evidence.json()["agent_name"] == "evidence"
    assert evidence.json()["statistics"]["cross_document_claims"] >= 1
    assert client.get("/api/v1/cases/REC-2003/evidence/finding").status_code == 200

    for name in ("document_intelligence", "payment_reconciliation", "contract_intelligence", "evidence", "verification", "recovery_strategy", "supervisor"):
        structured = client.get(f"/api/v1/cases/REC-2003/agents/{name}/result")
        assert structured.status_code == 200
        assert structured.json()["agent_name"] == name
        assert structured.json()["summary"]

    chat = client.post(
        "/api/v1/cases/REC-2003/supervisor/chat",
        json={"message": "How much is actually outstanding?"},
    )
    assert chat.status_code == 200
    assert chat.json()["message"]["tools_used"] == ["calculate_current_outstanding"]
    assert "INR 1,00,000" in chat.json()["message"]["content"]
    assert len(client.get("/api/v1/cases/REC-2003/supervisor/conversation").json()) == 2

    approval = client.post(
        "/api/v1/cases/REC-2003/supervisor/approval",
        json={"decision": "approved", "note": "Finance reviewed the recommendation"},
    )
    assert approval.status_code == 200
    assert approval.json()["lifecycle"] == "approved"
    assert approval.json()["recommendation"]["consequential_action_executed"] is False

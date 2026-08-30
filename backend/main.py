"""FastAPI entry point for the approved document-ingestion phase."""
from __future__ import annotations

import uuid
from threading import Lock

from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

from agents.document_intelligence import DocumentIntelligenceAgent
from agents.contract_intelligence import ContractIntelligenceAgent
from agents.payment_reconciliation import PaymentReconciliationAgent
from agents.verification import VerificationAgent
from agents.recovery_strategy import RecoveryStrategistAgent
from agents.supervisor import SupervisorAgent
from agents.evidence import EvidenceAgent
from core.settings import get_settings
from document_processing.parser import DocumentValidationError
from models.domain import CaseState, ContractTerms, CreditNote, Invoice, Payment
from schemas.document_intelligence import DocumentFinding
from schemas.contract_intelligence import ContractAnalysisRequest, ContractFinding
from schemas.payment_reconciliation import PaymentFinding, PaymentReconciliationInput
from schemas.verification import VerificationFinding, VerificationInput
from schemas.recovery_strategy import RecoveryContextRequest, RecoveryRecommendation, RecoveryStrategyInput
from schemas.supervisor import (
    SupervisorApprovalRequest,
    SupervisorChatMessage,
    SupervisorChatRequest,
    SupervisorChatResponse,
    SupervisorEvent,
    RecoveryCaseState,
    SupervisorRunRequest,
    SupervisorRunResult,
)
from schemas.agent_output import AgentName, StructuredAgentResult
from schemas.evidence import EvidenceAgentInput, EvidenceFinding
from services.demo import make_demo_cases
from services.document_store import StoredDocument, resolve_storage_key, store_document
from services.store import (
    CASES,
    CONTRACT_FINDINGS,
    DOCUMENT_FINDINGS,
    EVIDENCE_FINDINGS,
    DELIVERY_FINDINGS,
    PAYMENT_FINDINGS,
    RECOVERY_RECOMMENDATIONS,
    SUPERVISOR_CONVERSATIONS,
    SUPERVISOR_EVENTS,
    SUPERVISOR_RUNS,
    VERIFICATION_FINDINGS,
    RECOVERY_CASE_STATES,
)
from verification_processing.loader import source_snapshots
from services.supervisor_tools import SupervisorToolError
from services.structured_outputs import (
    contract_result, delivery_result, document_result, evidence_result, payment_result, recovery_result,
    supervisor_result, verification_result,
)
from services.analytics import (
    agent_stats, aging_buckets, attention_cases, dashboard_summary, evidence_health,
    issue_distribution, payment_health,
)


app = FastAPI(title="Vasool Raja API", version="0.1.0")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:5173", "http://localhost:5174"],
    allow_methods=["*"],
    allow_headers=["*"],
)
document_agent = DocumentIntelligenceAgent()
payment_agent = PaymentReconciliationAgent()
contract_agent = ContractIntelligenceAgent()
verification_agent = VerificationAgent()
recovery_strategist = RecoveryStrategistAgent()
supervisor_agent = SupervisorAgent()
evidence_agent = EvidenceAgent()
dataset_analysis_lock = Lock()


class CaseCreate(BaseModel):
    customer: str
    invoice: Invoice | None = None
    payments: list[Payment] = Field(default_factory=list)
    credit_notes: list[CreditNote] = Field(default_factory=list)
    contract: ContractTerms | None = None
    disputes: list[str] = Field(default_factory=list)


class Approval(BaseModel):
    decision: str


class UploadedDocument(BaseModel):
    id: str
    name: str
    size: int
    mime_type: str
    sha256: str
    storage_key: str

    @classmethod
    def from_stored(cls, stored: StoredDocument) -> "UploadedDocument":
        return cls(
            id=stored.document_id,
            name=stored.original_name,
            size=stored.size,
            mime_type=stored.mime_type,
            sha256=stored.sha256,
            storage_key=stored.storage_key,
        )


class DocumentUploadResponse(BaseModel):
    document: UploadedDocument
    finding: DocumentFinding


class DatasetCaseStatus(BaseModel):
    case_id: str
    customer: str
    lifecycle: str
    verification_status: str | None = None
    recommended_action: str | None = None


class DatasetAnalysisResult(BaseModel):
    total_cases: int
    completed_cases: int
    failed_cases: int
    analysis_complete: bool
    cases: list[DatasetCaseStatus]
    errors: list[str] = Field(default_factory=list)


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok"}


@app.post("/api/v1/demo/seed", response_model=list[CaseState])
def seed_demo() -> list[CaseState]:
    """Seed safe raw-document manifests, never dataset labels or ground truth."""
    for state in make_demo_cases():
        CASES[state.case_id] = state
    return list(CASES.values())


def _clear_runtime_stores() -> None:
    from services.store import CASE_LIFECYCLES
    for store in (
        CASES, CASE_LIFECYCLES, CONTRACT_FINDINGS, DOCUMENT_FINDINGS, EVIDENCE_FINDINGS, DELIVERY_FINDINGS,
        PAYMENT_FINDINGS, RECOVERY_RECOMMENDATIONS, SUPERVISOR_CONVERSATIONS,
        SUPERVISOR_EVENTS, SUPERVISOR_RUNS, VERIFICATION_FINDINGS, RECOVERY_CASE_STATES,
    ):
        store.clear()


@app.post("/api/v1/demo/analyze", response_model=DatasetAnalysisResult)
def analyze_supplied_dataset() -> DatasetAnalysisResult:
    """Idempotently seed and investigate only the ten approved REC dataset cases."""
    with dataset_analysis_lock:
        expected = {f"REC-{number}" for number in range(2001, 2011)}
        already_complete = set(CASES) == expected and expected.issubset(SUPERVISOR_RUNS)
        if not already_complete:
            _clear_runtime_stores()
            for state in make_demo_cases():
                CASES[state.case_id] = state
            errors: list[str] = []
            for case_id in sorted(CASES):
                try:
                    supervisor_agent.run(case_id, SupervisorRunRequest(days_overdue=45))
                except (SupervisorToolError, ValueError) as exc:
                    errors.append(f"{case_id}: {exc}")
        else:
            errors = []

        statuses = [
            DatasetCaseStatus(
                case_id=case_id,
                customer=CASES[case_id].customer,
                lifecycle=SUPERVISOR_RUNS[case_id].lifecycle.value if case_id in SUPERVISOR_RUNS else "analysis_failed",
                verification_status=(
                    VERIFICATION_FINDINGS[case_id].status.value if case_id in VERIFICATION_FINDINGS else None
                ),
                recommended_action=(
                    RECOVERY_RECOMMENDATIONS[case_id].primary_action.value
                    if case_id in RECOVERY_RECOMMENDATIONS else None
                ),
            )
            for case_id in sorted(CASES)
        ]
        completed = sum(case_id in SUPERVISOR_RUNS for case_id in CASES)
        return DatasetAnalysisResult(
            total_cases=len(CASES),
            completed_cases=completed,
            failed_cases=len(CASES) - completed,
            analysis_complete=completed == len(CASES) == 10,
            cases=statuses,
            errors=errors,
        )


@app.get("/api/v1/dashboard/summary")
def dashboard_summary_api() -> dict:
    return dashboard_summary()


@app.get("/api/v1/dashboard/attention")
def dashboard_attention_api() -> list[dict]:
    return attention_cases()


@app.get("/api/v1/dashboard/aging")
def dashboard_aging_api() -> list[dict]:
    return aging_buckets()


@app.get("/api/v1/dashboard/issues")
def dashboard_issues_api() -> list[dict]:
    return issue_distribution()


@app.get("/api/v1/dashboard/evidence-health")
def dashboard_evidence_health_api() -> dict:
    return evidence_health()


@app.get("/api/v1/dashboard/payment-health")
def dashboard_payment_health_api() -> dict:
    return payment_health()


@app.get("/api/v1/agents/{agent_name}/stats")
def agent_stats_api(agent_name: str) -> dict:
    try:
        return agent_stats(agent_name)
    except ValueError as exc:
        raise HTTPException(404, str(exc)) from exc


@app.post("/api/v1/cases", response_model=CaseState)
def create_case(data: CaseCreate) -> CaseState:
    state = CaseState(
        case_id=str(uuid.uuid4()),
        customer=data.customer,
        invoice=data.invoice,
        payments=data.payments,
        credit_notes=data.credit_notes,
        contract=data.contract,
        disputes=data.disputes,
    )
    CASES[state.case_id] = state
    return state


@app.get("/api/v1/cases", response_model=list[CaseState])
def cases() -> list[CaseState]:
    return list(CASES.values())


def get_case(case_id: str) -> CaseState:
    if case_id not in CASES:
        raise HTTPException(404, "Case not found")
    return CASES[case_id]


def get_case_document(case: CaseState, document_id: str) -> dict:
    for document in case.documents:
        if document.get("id") == document_id:
            return document
    raise HTTPException(404, "Document not found for this case")


@app.get("/api/v1/cases/{case_id}", response_model=CaseState)
def case(case_id: str) -> CaseState:
    return get_case(case_id)


@app.post("/api/v1/cases/{case_id}/documents", response_model=DocumentUploadResponse)
async def upload(case_id: str, file: UploadFile = File(...)) -> DocumentUploadResponse:
    """Persist an original upload and immediately return its validated finding."""
    state = get_case(case_id)
    content = await file.read()
    if len(content) > get_settings().max_upload_bytes:
        raise HTTPException(413, "File too large")
    try:
        stored = store_document(case_id, file.filename or "", content)
    except (DocumentValidationError, ValueError) as exc:
        raise HTTPException(415, str(exc)) from exc

    finding = document_agent.analyze(case_id, stored.path, stored.document_id)
    document = UploadedDocument.from_stored(stored)
    state.documents.append({
        "id": document.id,
        "name": document.name,
        "size": document.size,
        "metadata": {
            "mime_type": document.mime_type,
            "sha256": document.sha256,
            "storage_key": document.storage_key,
        },
    })
    DOCUMENT_FINDINGS[document.id] = finding
    return DocumentUploadResponse(document=document, finding=finding)


@app.get("/api/v1/cases/{case_id}/documents")
def documents(case_id: str) -> list[dict]:
    return get_case(case_id).documents


@app.get("/api/v1/cases/{case_id}/documents/{document_id}/finding", response_model=DocumentFinding)
def document_finding(case_id: str, document_id: str) -> DocumentFinding:
    get_case_document(get_case(case_id), document_id)
    if document_id not in DOCUMENT_FINDINGS:
        raise HTTPException(404, "Document has no completed extraction finding")
    return DOCUMENT_FINDINGS[document_id]


@app.post("/api/v1/cases/{case_id}/payments/reconcile", response_model=PaymentFinding)
def reconcile_payments(case_id: str, data: PaymentReconciliationInput) -> PaymentFinding:
    """Reconcile supplied raw payment records using deterministic financial rules."""
    state = get_case(case_id)
    if data.case_id != case_id:
        raise HTTPException(409, "Request case_id does not match the URL case_id")
    if state.invoice is not None and (
        data.invoice_number != state.invoice.number or data.invoice_amount != state.invoice.amount
    ):
        raise HTTPException(409, "Reconciliation invoice does not match the case invoice")
    finding = payment_agent.reconcile(data)
    PAYMENT_FINDINGS[case_id] = finding
    state.agent_findings["payment_reconciliation"] = finding.model_dump(mode="json")
    return finding


@app.get("/api/v1/cases/{case_id}/payments/finding", response_model=PaymentFinding)
def payment_finding(case_id: str) -> PaymentFinding:
    get_case(case_id)
    if case_id not in PAYMENT_FINDINGS:
        raise HTTPException(404, "Case has no completed payment reconciliation finding")
    return PAYMENT_FINDINGS[case_id]


@app.post("/api/v1/cases/{case_id}/contracts/analyze", response_model=ContractFinding)
def analyze_contracts(case_id: str, data: ContractAnalysisRequest) -> ContractFinding:
    state = get_case(case_id)
    paths = []
    for document_id in data.document_ids:
        metadata = get_case_document(state, document_id)
        document_finding_value = DOCUMENT_FINDINGS.get(document_id)
        if document_finding_value is None:
            raise HTTPException(409, f"Document {document_id} has no completed extraction")
        if document_finding_value.document_type.value != "contract":
            raise HTTPException(422, f"Document {document_id} is not classified as a contract")
        storage_key = metadata.get("metadata", {}).get("storage_key")
        if not storage_key:
            raise HTTPException(409, f"Document {document_id} has no resolvable original")
        try:
            paths.append(resolve_storage_key(storage_key))
        except ValueError as exc:
            raise HTTPException(409, str(exc)) from exc
    finding = contract_agent.analyze_paths(case_id, paths)
    CONTRACT_FINDINGS[case_id] = finding
    state.agent_findings["contract_intelligence"] = finding.model_dump(mode="json")
    return finding


@app.get("/api/v1/cases/{case_id}/contracts/finding", response_model=ContractFinding)
def contract_finding(case_id: str) -> ContractFinding:
    get_case(case_id)
    if case_id not in CONTRACT_FINDINGS:
        raise HTTPException(404, "Case has no completed contract intelligence finding")
    return CONTRACT_FINDINGS[case_id]


@app.post("/api/v1/cases/{case_id}/evidence/analyze", response_model=EvidenceFinding)
def analyze_evidence(case_id: str) -> EvidenceFinding:
    """Run or refresh the Evidence Agent for this case."""
    state = get_case(case_id)
    document_findings = [item for item in DOCUMENT_FINDINGS.values() if item.case_id == case_id]
    if not document_findings:
        raise HTTPException(409, "Document Intelligence must be completed before Evidence analysis")
    if case_id not in PAYMENT_FINDINGS:
        raise HTTPException(409, "Payment Reconciliation must be completed before Evidence analysis")
    finding = evidence_agent.analyze(EvidenceAgentInput(
        case_id=case_id,
        document_findings=document_findings,
        payment_finding=PAYMENT_FINDINGS[case_id],
        contract_finding=CONTRACT_FINDINGS.get(case_id),
    ))
    EVIDENCE_FINDINGS[case_id] = finding
    state.agent_findings["evidence"] = finding.model_dump(mode="json")
    return finding


@app.get("/api/v1/cases/{case_id}/evidence/finding", response_model=EvidenceFinding)
def evidence_finding(case_id: str) -> EvidenceFinding:
    get_case(case_id)
    if case_id not in EVIDENCE_FINDINGS:
        raise HTTPException(404, "Case has no Evidence Agent finding")
    return EVIDENCE_FINDINGS[case_id]


@app.get("/api/v1/cases/{case_id}/agents/{agent_name}/result", response_model=StructuredAgentResult)
def structured_agent_result(case_id: str, agent_name: AgentName) -> StructuredAgentResult:
    """Present existing domain output through the shared Update 1.1 structure."""
    get_case(case_id)
    if agent_name == AgentName.DOCUMENT:
        values = [item for item in DOCUMENT_FINDINGS.values() if item.case_id == case_id]
        if values:
            return document_result(case_id, values)
    elif agent_name == AgentName.PAYMENT and case_id in PAYMENT_FINDINGS:
        return payment_result(PAYMENT_FINDINGS[case_id])
    elif agent_name == AgentName.CONTRACT and case_id in CONTRACT_FINDINGS:
        return contract_result(CONTRACT_FINDINGS[case_id])
    elif agent_name == AgentName.DELIVERY and case_id in DELIVERY_FINDINGS:
        return delivery_result(DELIVERY_FINDINGS[case_id])
    elif agent_name == AgentName.EVIDENCE and case_id in EVIDENCE_FINDINGS:
        return evidence_result(EVIDENCE_FINDINGS[case_id])
    elif agent_name == AgentName.VERIFICATION and case_id in VERIFICATION_FINDINGS:
        return verification_result(VERIFICATION_FINDINGS[case_id])
    elif agent_name == AgentName.RECOVERY and case_id in RECOVERY_RECOMMENDATIONS:
        return recovery_result(RECOVERY_RECOMMENDATIONS[case_id])
    elif agent_name == AgentName.SUPERVISOR and case_id in SUPERVISOR_RUNS:
        return supervisor_result(SUPERVISOR_RUNS[case_id])
    raise HTTPException(404, f"Case has no {agent_name.value} result")


@app.get("/api/v1/cases/{case_id}/supervisor/state", response_model=RecoveryCaseState)
def supervisor_case_state(case_id: str) -> RecoveryCaseState:
    """Return the canonical auditable orchestration state for a case."""
    get_case(case_id)
    if case_id not in RECOVERY_CASE_STATES:
        raise HTTPException(404, "Case has not been investigated by the Supervisor")
    return RECOVERY_CASE_STATES[case_id]


@app.post("/api/v1/cases/{case_id}/verify", response_model=VerificationFinding)
def verify_case(case_id: str) -> VerificationFinding:
    state = get_case(case_id)
    if case_id not in PAYMENT_FINDINGS:
        raise HTTPException(409, "Payment reconciliation must be completed before verification")
    if case_id not in CONTRACT_FINDINGS:
        raise HTTPException(409, "Contract intelligence must be completed before verification")
    paths = []
    document_findings = []
    original_name_by_stored_name = {}
    for metadata in state.documents:
        document_id = metadata.get("id")
        finding = DOCUMENT_FINDINGS.get(document_id)
        storage_key = metadata.get("metadata", {}).get("storage_key")
        if finding is None or not storage_key:
            continue
        try:
            path = resolve_storage_key(storage_key)
            paths.append(path)
            original_name_by_stored_name[path.name] = metadata.get("name", path.name)
        except ValueError as exc:
            raise HTTPException(409, str(exc)) from exc
        document_findings.append(finding)
    if not paths:
        raise HTTPException(409, "No preserved raw source documents are available for verification")
    try:
        finding = verification_agent.verify(VerificationInput(
            case_id=case_id,
            document_findings=document_findings,
            payment_finding=PAYMENT_FINDINGS[case_id],
            contract_finding=CONTRACT_FINDINGS[case_id],
            evidence_finding=EVIDENCE_FINDINGS.get(case_id),
            sources=source_snapshots(paths, original_name_by_stored_name),
        ))
    except ValueError as exc:
        raise HTTPException(409, str(exc)) from exc
    VERIFICATION_FINDINGS[case_id] = finding
    state.agent_findings["verification"] = finding.model_dump(mode="json")
    return finding


@app.get("/api/v1/cases/{case_id}/verification", response_model=VerificationFinding)
def verification_finding(case_id: str) -> VerificationFinding:
    get_case(case_id)
    if case_id not in VERIFICATION_FINDINGS:
        raise HTTPException(404, "Case has no completed verification finding")
    return VERIFICATION_FINDINGS[case_id]


@app.post("/api/v1/cases/{case_id}/strategy", response_model=RecoveryRecommendation)
def prepare_recovery_strategy(case_id: str, data: RecoveryContextRequest) -> RecoveryRecommendation:
    state = get_case(case_id)
    verification = VERIFICATION_FINDINGS.get(case_id)
    if verification is None:
        raise HTTPException(409, "Verification must be completed before recovery strategy")
    try:
        recommendation = recovery_strategist.recommend(RecoveryStrategyInput(
            case_id=case_id,
            verification_finding=verification,
            payment_finding=PAYMENT_FINDINGS.get(case_id),
            contract_finding=CONTRACT_FINDINGS.get(case_id),
            **data.model_dump(),
        ))
    except ValueError as exc:
        raise HTTPException(409, str(exc)) from exc
    RECOVERY_RECOMMENDATIONS[case_id] = recommendation
    state.agent_findings["recovery_strategy"] = recommendation.model_dump(mode="json")
    return recommendation


@app.get("/api/v1/cases/{case_id}/strategy", response_model=RecoveryRecommendation)
def recovery_strategy(case_id: str) -> RecoveryRecommendation:
    get_case(case_id)
    if case_id not in RECOVERY_RECOMMENDATIONS:
        raise HTTPException(404, "Case has no prepared recovery strategy")
    return RECOVERY_RECOMMENDATIONS[case_id]


@app.post("/api/v1/cases/{case_id}/investigate", response_model=SupervisorRunResult)
def run(case_id: str, data: SupervisorRunRequest | None = None) -> SupervisorRunResult:
    state = get_case(case_id)
    if not state.documents:
        raise HTTPException(409, "Case has no source documents to investigate")
    try:
        return supervisor_agent.run(case_id, data or SupervisorRunRequest(days_overdue=0))
    except (SupervisorToolError, ValueError) as exc:
        raise HTTPException(409, str(exc)) from exc


@app.get("/api/v1/cases/{case_id}/supervisor", response_model=SupervisorRunResult)
def supervisor_run(case_id: str) -> SupervisorRunResult:
    get_case(case_id)
    if case_id not in SUPERVISOR_RUNS:
        raise HTTPException(404, "Case has no Supervisor investigation")
    return SUPERVISOR_RUNS[case_id]


@app.get("/api/v1/cases/{case_id}/events", response_model=list[SupervisorEvent])
def supervisor_events(case_id: str) -> list[SupervisorEvent]:
    get_case(case_id)
    return SUPERVISOR_EVENTS.get(case_id, [])


@app.post("/api/v1/cases/{case_id}/supervisor/chat", response_model=SupervisorChatResponse)
def supervisor_chat(case_id: str, data: SupervisorChatRequest) -> SupervisorChatResponse:
    get_case(case_id)
    try:
        return supervisor_agent.chat(case_id, data.message)
    except (SupervisorToolError, ValueError) as exc:
        raise HTTPException(409, str(exc)) from exc


@app.get("/api/v1/cases/{case_id}/supervisor/conversation", response_model=list[SupervisorChatMessage])
def supervisor_conversation(case_id: str) -> list[SupervisorChatMessage]:
    get_case(case_id)
    return SUPERVISOR_CONVERSATIONS.get(case_id, [])


@app.post("/api/v1/cases/{case_id}/supervisor/approval", response_model=SupervisorRunResult)
def supervisor_approval(case_id: str, data: SupervisorApprovalRequest) -> SupervisorRunResult:
    get_case(case_id)
    try:
        return supervisor_agent.apply_approval(case_id, data)
    except (SupervisorToolError, ValueError) as exc:
        raise HTTPException(409, str(exc)) from exc


@app.get("/api/v1/cases/{case_id}/timeline")
def timeline(case_id: str):
    return get_case(case_id).timeline


@app.get("/api/v1/cases/{case_id}/evidence")
def evidence(case_id: str):
    get_case(case_id)
    return supervisor_agent.tools.get_evidence(case_id)


@app.get("/api/v1/cases/{case_id}/recommendation")
def recommendation(case_id: str):
    get_case(case_id)
    return RECOVERY_RECOMMENDATIONS.get(case_id)


@app.post("/api/v1/cases/{case_id}/approve", response_model=CaseState)
def approve(case_id: str, data: Approval) -> CaseState:
    state = get_case(case_id)
    state.human_approval = data.decision
    return state

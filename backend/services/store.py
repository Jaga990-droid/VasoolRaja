from models.domain import CaseState
from schemas.document_intelligence import DocumentFinding
from schemas.contract_intelligence import ContractFinding
from schemas.payment_reconciliation import PaymentFinding
from schemas.verification import VerificationFinding
from schemas.recovery_strategy import RecoveryRecommendation
from schemas.supervisor import CaseLifecycle, SupervisorChatMessage, SupervisorEvent, SupervisorRunResult
from schemas.evidence import EvidenceFinding
from schemas.delivery_intelligence import DeliveryFinding
from schemas.supervisor import RecoveryCaseState

CASES: dict[str, CaseState]={}
DOCUMENT_FINDINGS: dict[str, DocumentFinding]={}
PAYMENT_FINDINGS: dict[str, PaymentFinding]={}
CONTRACT_FINDINGS: dict[str, ContractFinding]={}
EVIDENCE_FINDINGS: dict[str, EvidenceFinding]={}
DELIVERY_FINDINGS: dict[str, DeliveryFinding]={}
VERIFICATION_FINDINGS: dict[str, VerificationFinding]={}
RECOVERY_RECOMMENDATIONS: dict[str, RecoveryRecommendation]={}
SUPERVISOR_RUNS: dict[str, SupervisorRunResult]={}
SUPERVISOR_EVENTS: dict[str, list[SupervisorEvent]]={}
SUPERVISOR_CONVERSATIONS: dict[str, list[SupervisorChatMessage]]={}
CASE_LIFECYCLES: dict[str, CaseLifecycle]={}
RECOVERY_CASE_STATES: dict[str, RecoveryCaseState]={}

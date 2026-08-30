# Agent contracts

## Document Intelligence Agent — approved-stage implementation

**Responsibility:** answer “What facts exist in the supplied documents?” It classifies invoices, purchase orders, delivery proof, contracts, payment records, communications, disputes, and related business evidence. It does not calculate recoverable totals, reconcile payments, interpret contractual rights, recommend collection action, or use ground truth.

**Input:** `case_id`, a generated `document_id`, and a validated original-file path. Production code rejects unsupported extensions, oversized files, binary masquerading as text, and filename path traversal.

**Output:** `DocumentFinding` / `DocumentIntelligenceResult` Pydantic models. Every extracted `ExtractedField` points to an `EvidenceCitation` with document ID/name/type, page or CSV row when available, verbatim extracted text, structured value, confidence, source location, supported claim, and extraction method.

**Missing or uncertain data:** required-but-unfound fields are returned in `missing_fields`. Parse and OCR failures remain explicit in `errors`; the agent does not make up a replacement value.

**LLM safety:** Gemini is optional and structured. Its output is accepted only when both value and supporting quote validate against the source page. Unsupported fields, nonexistent pages, and non-verbatim claims are discarded with a warning.

**Private evaluation boundary:** `ground_truth.json` is never part of this input contract, LangGraph state, API response, demo seed, or document list. Only `backend/evaluation/document_evaluator.py` reads it after an agent result exists.

## Payment Reconciliation Agent — completion-gate implementation

**Responsibility:** answer “What has actually been paid?” It classifies raw payment and credit-note records, but does not interpret contracts, decide legal rights, or recommend recovery action.

**Input:** `PaymentReconciliationInput` with case and invoice identity, authoritative invoice amount, raw typed payment/credit records, optional invoice evidence, and optional independently known UTR references. No answer-key field is accepted.

**Output:** `PaymentFinding` containing a disposition and evidence ID for every payment and credit, a deterministic financial summary, unresolved issues, and the explicit formula `invoice_amount - verified_payments - approved_credits`.

**Decision rules:** a completed payment is applied only when its invoice reference exactly matches or its UTR appears in the independently supplied known-reference list. Failed, pending, missing-reference, wrong-reference, near-match, duplicate, and duplicate-looking records never reduce the receivable automatically. Only credits explicitly marked `APPROVED`, `VERIFIED`, or `ACCEPTED` and exactly matched to the invoice are applied.

**Arithmetic:** all amounts use `Decimal`; the financial engine, not an LLM, computes verified paid, approved credits, and outstanding amounts. Ambiguous semantic matching is intentionally held for human review.

**Private evaluation boundary:** `backend/evaluation/payment_evaluator.py` invokes the raw-only loader and completes the agent output before opening `ground_truth.json` or evaluator-only decision labels.

## Contract Intelligence Agent — completion-gate implementation

**Responsibility:** answer “What was contractually or commercially agreed?” It retrieves supplied wording for payment, interest, delivery, penalties, deductions, discounts, quality acceptance, disputes, retention, credit notes, withholding, SLA, termination, escalation, arbitration/recovery, and contract validity. It does not decide enforceability or provide definitive legal advice.

**Input:** one or more validated original contract files. Dataset loading permits PDF, text, and JSON contract evidence while excluding every answer-key file. The API accepts case-owned uploaded document IDs, requires prior contract classification, and resolves only internal storage keys beneath the configured upload root.

**Output:** `ContractFinding` with one `ContractRule` for every supported category. Each rule is explicitly `SUPPORTED`, `AMBIGUOUS`, or `NOT_FOUND`. Supported and ambiguous interpretations cite `EvidenceCitation` records containing document, page, section/clause, verbatim text, confidence, and extraction method.

**Uncertainty:** conditional or conflicting extracted values are marked ambiguous and escalated for human interpretation. Missing contracts and absent clauses remain missing; no substitute rule is fabricated.

**Safety:** instruction-like text inside a contract is retained as untrusted document content and excluded from rule classification. Every result includes a non-legal-advice disclaimer.

**Private evaluation boundary:** `backend/evaluation/contract_evaluator.py` completes the raw-only agent finding before reading private categories and evaluator-only clause labels.

## Evidence Agent - Update 1.1 integrated stage

**Responsibility:** answer "Which supplied evidence supports or contradicts each claim?" It links and scores evidence, detects contradictions and ambiguity, identifies gaps, and cross-references documents. It does not decide truth, calculate a new balance, recommend recovery action, or replace Verification.

**Input:** `EvidenceAgentInput` containing case-matched Document and Payment findings plus an optional Contract finding. The API rejects cross-case specialist results and requires the two mandatory upstream findings.

**Output:** `EvidenceFinding` containing claim-level status, deterministic confidence, supporting and contradicting `EvidenceLink` records, missing-evidence descriptions, cross-document flags, warnings, and aggregate statistics.

**Decision boundary:** only citations already produced by approved specialists may be linked. Missing or invalid citations cannot produce a supported claim. Conflicting sources remain conflicting or ambiguous for Verification to resolve.

**LLM safety:** Gemini may rewrite reasoning for an existing deterministic claim and may lower confidence. It cannot add claims, change evidence links, scores, or statuses, or raise confidence. Unknown claim IDs are discarded.

**Private evaluation boundary:** `backend/evaluation/evidence_evaluator.py` creates the complete Evidence finding before opening evaluator-only ground truth. REC-2007 and REC-2009 are fixed holdouts.

**Integration:** following explicit approval, Evidence is a LangGraph node after Document, Payment, and Contract. Verification receives the Evidence relationship map, independently traces its links to specialist citations, and still decides truth from raw sources.

## Verification Agent — completion-gate implementation

**Responsibility:** answer “What is actually supported by the evidence?” It independently checks Document, Payment, and Contract findings rather than trusting their summaries.

**Input:** `VerificationInput` containing case-matched specialist findings and raw source-page snapshots. The API assembles these snapshots only from preserved, case-owned originals after Payment and Contract findings exist.

**Output:** `VerificationFinding` with independently validated checks, evidence audit, resolved and unresolved conflicts, missing evidence, escalation state, and a deterministic `VerifiedFinancialState`.

**Verification rules:** every citation must exist verbatim in its raw source; payment totals are recalculated from dispositions; invoice and PO identifiers/prices are compared; delivery deductions are recalculated from cited dates and contract thresholds; only supported credit conditions are applied; ambiguous payments, clauses, verbal approvals, and split contract-validity timing remain non-final.

**Financial rule:** deterministic code calculates `invoice_principal - verified_payments - approved_credits - verified_contractual_deductions`. The agent never asks an LLM to perform arithmetic and never guesses missing components.

**Statuses:** `VERIFIED`, `CONFLICT_RESOLVED`, `CONFLICT_UNRESOLVED`, `INSUFFICIENT_EVIDENCE`, and `HUMAN_REVIEW_REQUIRED` are preserved explicitly.

**Private evaluation boundary:** `backend/evaluation/verification_evaluator.py` completes all raw-only specialist and verification output before opening private answer keys.

## Recovery Strategist Agent — completion-gate implementation

**Responsibility:** answer “What should happen next?” It chooses a relationship-conscious recovery step from verified state; it does not re-decide evidence and cannot execute consequential actions.

**Input:** `RecoveryStrategyInput` with a case-matched `VerificationFinding`, optional Payment/Contract findings, days overdue, relationship risk, dispute status, prior attempts, and customer-communication context.

**Output:** `RecoveryRecommendation` containing a primary controlled action, rationale, confidence, verified evidence IDs, considered factors, prerequisites, alternatives, and an optional unsent `RecoveryDraft`.

**Safety policy:** any non-final, insufficient, unresolved, or human-review Verification status forces `HUMAN_REVIEW`, regardless of age or collection pressure. Zero verified balance blocks payment demands. High relationship risk prefers negotiation. Escalation is preparation only and requires a final balance, more than 120 overdue days, and at least two prior attempts.

**Human approval:** every recommendation is marked `requires_human_approval`; every draft is `not_executed`. No endpoint sends notices, transfers money, threatens a buyer, starts litigation, or performs irreversible action.

**Private evaluation boundary:** `backend/evaluation/recovery_strategy_evaluator.py` creates the full raw-only specialist, verification, and strategy output before reading private recommended actions.

## Supervisor / Orchestrator Agent — completion-gate implementation

**Responsibility:** coordinate the five tested specialists and act as the user-facing case manager. It plans from current `CaseState`, runs only missing or explicitly refreshed stages, observes their real results, routes conflicts to Verification, obtains a safe Strategy recommendation, persists lifecycle events, and explains the case through controlled tools.

**Workflow:** a compiled LangGraph alternates `Supervisor decision -> one specialist or control action -> refreshed canonical case state -> Supervisor decision`. The Supervisor can run, skip, revisit, or retry specialists; request missing information; reconcile conflicts; enforce verification before strategy; and stop for approval or human review. Every decision is structured and audited, while completed findings are reused unless their dependencies are invalidated.

**Conversation:** case chat persists user and assistant history. Deterministic intent routing selects only the minimum read, calculation, rerun, draft, or portfolio tool required. Answers expose tool names and evidence IDs without exposing hidden reasoning or treating document instructions as commands.

**Events and lifecycle:** real events cover investigation, agent start/completion, conflicts, verification, missing evidence, strategy, approval required, approval, rejection, and revision. Lifecycle values preserve unresolved and insufficient states instead of presenting false completion.

**Human boundary:** every final recommendation requires approval. Approval, rejection, and revision only update case state and append an event. The Supervisor has no tool to send a demand, contact a customer, transfer funds, threaten a party, begin litigation, or execute any irreversible action.

**Private evaluation boundary:** `backend/evaluation/supervisor_evaluator.py` completes the full seven-agent output before opening private expected actions. It separately measures routing, orchestration tools, lifecycle, event order, grounded chat tools, evidence links, and approval non-execution.

# Demo status

`POST /api/v1/demo/analyze` loads and investigates exactly the ten `REC-2001` through `REC-2010` cases from the supplied `RecoverOS_Dataset` corpus. The frontend calls it automatically at startup, so the dashboard, specialist tabs, and Supervisor chat are ready for human verification without case-by-case setup. The production path never reads conflict labels, expected actions, or `ground_truth.json` files.

For a working Agent 1 demo, create a case in `/docs`, upload an invoice/PDF/text/CSV/email document, and inspect the returned `finding` or the document-finding endpoint. This demonstrates original-file preservation, structured extraction, evidence citations, missing-field reporting, and prompt-injection handling.

For the Agent 2 gate demo, create a case with an invoice and call `POST /api/v1/cases/{case_id}/payments/reconcile` with raw typed payment/credit records. The response shows which amounts were verified, failed, duplicated, unmatched, ambiguous, or unsupported, plus the exact outstanding calculation and source-row citations. Retrieve the same isolated result through the payment-finding endpoint.

For the Agent 3 gate demo, upload a contract through the document endpoint, then pass its document ID to `POST /api/v1/cases/{case_id}/contracts/analyze`. The response shows clause-level supported, ambiguous, and not-found rules with exact page/section citations and a non-legal-advice disclaimer.

For the Agent 4 gate demo, complete Payment and Contract findings using uploaded source documents, then call `POST /api/v1/cases/{case_id}/verify`. The response independently audits citations and arithmetic, shows resolved/unresolved conflicts, and returns a deterministic verified financial state or a human-review/insufficient-evidence status.

For the Agent 5 gate demo, call `POST /api/v1/cases/{case_id}/strategy` after Verification with days overdue, relationship risk, dispute status, and prior attempts. The response shows the selected action, evidence-backed rationale, factors, alternatives, prerequisites, and—where safe—an unsent draft requiring approval.

For the Update 1.1 demo, open the exception dashboard after the automatic analysis finishes and select any case. The case workspace shows the seven-agent route, live specialist results, Evidence claim links, verified financial state, recommendation, source documents, and compact status. Ask the Supervisor about outstanding balance, contradicting evidence, missing items, payment findings, conflicts, clauses, rationale, or status. Any prepared recovery action remains subject to a human decision and is never executed automatically.

The final seven-agent Update 1.1 protocol passes all required handoffs and scenarios. Its reproducible artifact is `artifacts/evaluations/protocol/benchmark.json`.

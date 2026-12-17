# ROADMAP

Zero-cost, sandbox-only payments orchestration and ledger platform. Design rules and limits are in
[PLAN.md](PLAN.md); evidence is in `docs/research/`. Each row below is one GitHub issue with scope
and a proof. P0 blocks trust in the payment path, P1 makes it production-style, P2 is advanced.
Existing issues from the original backlog are marked `existing`.

## Release train

| Release                           | Outcome                                                                                                               | Issues | P0  |
| --------------------------------- | --------------------------------------------------------------------------------------------------------------------- | ------ | --- |
| R0 Containment                    | Make the live code safe: no route can send mail, take a payment or log in unsafely. Test-only guard on.               | 4      | 2   |
| R1 Executable foundation          | Migrations, tenant and actor model, integer minor-unit money, logs, Docker, CI on real Postgres.                      | 11     | 4   |
| R2 Security and authorization     | Tenant isolation, hashed API keys, RBAC, sessions, rate limits, key lifecycle, threat model.                          | 14     | 6   |
| R3 Payment domain and ledger      | Intents, attempts, provider operations, state machines, idempotency, double-entry ledger, outbox and inbox, audit.    | 17     | 10  |
| R4 Providers and rails            | Fake provider with fault injection, one sandbox adapter, signed webhooks, unknown-outcome resolver, UPI lab.          | 13     | 5   |
| R5 Risk, ML and AI                | Rules first, then a shadow-mode ML scorer with fallback, review queue, read-only LLM explainer.                       | 10     | 1   |
| R6 Operations, scale and evidence | Reconciliation, settlement, SLOs, dashboard, load tests, restore drill, runbooks, evidence pack.                      | 19     | 2   |
| R7 Zero-cost expansion            | Subscriptions, payouts, FX, KYB and AML workflow, multi-region and ledger-engine studies, all simulated and labelled. | 10     | 0   |

Exit gate per release: every P0 issue closed with its proof passing in CI on real Postgres, a
report committed under `docs/reports/`, and the release milestone closed.

## Feature rollout by release

### R0 Containment

Make the live code safe: no route can send mail, take a payment or log in unsafely. Test-only guard on.

| Priority | Domain                       | Feature                                                                                                                 |
| -------- | ---------------------------- | ----------------------------------------------------------------------------------------------------------------------- |
| P0       | Cybersecurity, Payments core | [#38](https://github.com/CodersAcademy006/Payment-s-Pipeline/issues/38) Fail-closed test-only mode                      |
| P0       | Cybersecurity                | [#39](https://github.com/CodersAcademy006/Payment-s-Pipeline/issues/39) Remove debug server and add JSON error handling |
| existing | Payments core, Cybersecurity | [#4](https://github.com/CodersAcademy006/Payment-s-Pipeline/issues/4) /payment/process marks everything Success         |
| existing | Cybersecurity                | [#22](https://github.com/CodersAcademy006/Payment-s-Pipeline/issues/22) Hardcoded SMTP login                            |

### R1 Executable foundation

Migrations, tenant and actor model, integer minor-unit money, logs, Docker, CI on real Postgres.

| Priority | Domain                                                    | Feature                                                                                                                                  |
| -------- | --------------------------------------------------------- | ---------------------------------------------------------------------------------------------------------------------------------------- |
| P0       | Operations and reliability, Payments core                 | [#40](https://github.com/CodersAcademy006/Payment-s-Pipeline/issues/40) Alembic migrations as the only schema bootstrap                  |
| P0       | Testing and quality, Cybersecurity                        | [#47](https://github.com/CodersAcademy006/Payment-s-Pipeline/issues/47) CI hardening and real-Postgres concurrency harness               |
| P0       | Cybersecurity, Developer experience and docs              | [#43](https://github.com/CodersAcademy006/Payment-s-Pipeline/issues/43) Config and secrets handling                                      |
| P0       | Cybersecurity, Payments core                              | [#41](https://github.com/CodersAcademy006/Payment-s-Pipeline/issues/41) Tenant and actor model                                           |
| existing | Operations and reliability                                | [#32](https://github.com/CodersAcademy006/Payment-s-Pipeline/issues/32) Migrations and deploy path                                       |
| existing | Payments core, Ledger and accounting                      | [#6](https://github.com/CodersAcademy006/Payment-s-Pipeline/issues/6) Money as integer minor units                                       |
| existing | Developer experience and docs                             | [#14](https://github.com/CodersAcademy006/Payment-s-Pipeline/issues/14) README, setup guide and API docs                                 |
| P1       | Developer experience and docs                             | [#46](https://github.com/CodersAcademy006/Payment-s-Pipeline/issues/46) API conventions: OpenAPI, /v1, cursor pagination, error contract |
| P1       | Operations and reliability, Developer experience and docs | [#45](https://github.com/CodersAcademy006/Payment-s-Pipeline/issues/45) Docker Compose stack with health and readiness                   |
| P1       | Payments core                                             | [#42](https://github.com/CodersAcademy006/Payment-s-Pipeline/issues/42) Replace Postgres enums with text plus CHECK or reference tables  |
| P1       | Operations and reliability, Cybersecurity                 | [#44](https://github.com/CodersAcademy006/Payment-s-Pipeline/issues/44) Structured JSON logs, correlation IDs and redaction              |

### R2 Security and authorization

Tenant isolation, hashed API keys, RBAC, sessions, rate limits, key lifecycle, threat model.

| Priority | Domain                                                     | Feature                                                                                                                                         |
| -------- | ---------------------------------------------------------- | ----------------------------------------------------------------------------------------------------------------------------------------------- |
| P0       | Cybersecurity                                              | [#51](https://github.com/CodersAcademy006/Payment-s-Pipeline/issues/51) Argon2id passwords, NIST-style rules, enumeration-safe auth (covers #2) |
| P0       | Cybersecurity                                              | [#48](https://github.com/CodersAcademy006/Payment-s-Pipeline/issues/48) Merchant API keys: hashed, scoped, prefixed, rotatable                  |
| P0       | Cybersecurity, Testing and quality                         | [#49](https://github.com/CodersAcademy006/Payment-s-Pipeline/issues/49) Object-level authorization and tenant isolation tests                   |
| P0       | Cybersecurity                                              | [#50](https://github.com/CodersAcademy006/Payment-s-Pipeline/issues/50) RBAC for merchant, operator and system actors                           |
| P0       | Cybersecurity, Operations and reliability                  | [#53](https://github.com/CodersAcademy006/Payment-s-Pipeline/issues/53) Rate limiting and abuse controls on Valkey                              |
| P0       | Cybersecurity                                              | [#52](https://github.com/CodersAcademy006/Payment-s-Pipeline/issues/52) Sessions: short-lived JWT, rotating refresh in httpOnly cookie, CSRF    |
| existing | Cybersecurity                                              | [#3](https://github.com/CodersAcademy006/Payment-s-Pipeline/issues/3) No auth on payment endpoints                                              |
| existing | Cybersecurity                                              | [#2](https://github.com/CodersAcademy006/Payment-s-Pipeline/issues/2) Passwords stored in plaintext                                             |
| existing | Cybersecurity                                              | [#29](https://github.com/CodersAcademy006/Payment-s-Pipeline/issues/29) Security hardening                                                      |
| P1       | Cybersecurity                                              | [#55](https://github.com/CodersAcademy006/Payment-s-Pipeline/issues/55) Key management: key IDs, rotation, envelope encryption helper           |
| P1       | Cybersecurity                                              | [#57](https://github.com/CodersAcademy006/Payment-s-Pipeline/issues/57) SSRF-safe outbound HTTP client                                          |
| P1       | Cybersecurity                                              | [#56](https://github.com/CodersAcademy006/Payment-s-Pipeline/issues/56) Security headers, CORS policy and cookie hardening                      |
| P1       | Cybersecurity, Testing and quality, Compliance and privacy | [#58](https://github.com/CodersAcademy006/Payment-s-Pipeline/issues/58) Threat model and OWASP API Top 10 test suite                            |
| P1       | Cybersecurity                                              | [#54](https://github.com/CodersAcademy006/Payment-s-Pipeline/issues/54) Two-factor auth: encrypted secrets, replay protection, recovery codes   |

### R3 Payment domain and ledger

Intents, attempts, provider operations, state machines, idempotency, double-entry ledger, outbox and inbox, audit.

| Priority | Domain                                     | Feature                                                                                                                                      |
| -------- | ------------------------------------------ | -------------------------------------------------------------------------------------------------------------------------------------------- |
| P0       | Cybersecurity, Ledger and accounting       | [#67](https://github.com/CodersAcademy006/Payment-s-Pipeline/issues/67) Append-only audit log with system actors and DB immutability         |
| P0       | Cybersecurity, Compliance and privacy      | [#69](https://github.com/CodersAcademy006/Payment-s-Pipeline/issues/69) Card data guard: allowlisted payment method fields, no PAN or CVV    |
| P0       | Payments core                              | [#60](https://github.com/CodersAcademy006/Payment-s-Pipeline/issues/60) Card-like state machine with DB-backed transitions                   |
| P0       | Ledger and accounting                      | [#63](https://github.com/CodersAcademy006/Payment-s-Pipeline/issues/63) Chart of accounts, fee and GST posting, rounding policy              |
| P0       | Payments core                              | [#59](https://github.com/CodersAcademy006/Payment-s-Pipeline/issues/59) Domain model: orders, payment intents, attempts, provider operations |
| P0       | Payments core, Cybersecurity               | [#62](https://github.com/CodersAcademy006/Payment-s-Pipeline/issues/62) Idempotency v2 (covers #7)                                           |
| P0       | Ledger and accounting, Testing and quality | [#64](https://github.com/CodersAcademy006/Payment-s-Pipeline/issues/64) Ledger zero-sum enforcement and property tests                       |
| P0       | Testing and quality                        | [#71](https://github.com/CodersAcademy006/Payment-s-Pipeline/issues/71) Postgres concurrency and crash test suite                            |
| P0       | Operations and reliability, Payments core  | [#68](https://github.com/CodersAcademy006/Payment-s-Pipeline/issues/68) Transactional outbox and inbox                                       |
| P0       | Payments core, UPI and rails               | [#61](https://github.com/CodersAcademy006/Payment-s-Pipeline/issues/61) UPI payment-method lifecycle as its own state machine                |
| existing | Cybersecurity, Ledger and accounting       | [#28](https://github.com/CodersAcademy006/Payment-s-Pipeline/issues/28) Audit log on every state change                                      |
| existing | Ledger and accounting                      | [#24](https://github.com/CodersAcademy006/Payment-s-Pipeline/issues/24) Double-entry ledger                                                  |
| existing | Payments core                              | [#26](https://github.com/CodersAcademy006/Payment-s-Pipeline/issues/26) Refunds and disputes                                                 |
| existing | Payments core                              | [#7](https://github.com/CodersAcademy006/Payment-s-Pipeline/issues/7) State machine and idempotency keys                                     |
| P1       | Payments core, Ledger and accounting       | [#65](https://github.com/CodersAcademy006/Payment-s-Pipeline/issues/65) Capture, refund and void aggregate invariants                        |
| P1       | Compliance and privacy, Cybersecurity      | [#70](https://github.com/CodersAcademy006/Payment-s-Pipeline/issues/70) Data retention and erasure design                                    |
| P1       | Payments core                              | [#66](https://github.com/CodersAcademy006/Payment-s-Pipeline/issues/66) Dispute workflow: evidence, deadlines, financial outcome             |

### R4 Providers and rails

Fake provider with fault injection, one sandbox adapter, signed webhooks, unknown-outcome resolver, UPI lab.

| Priority | Domain                                                    | Feature                                                                                                                                                     |
| -------- | --------------------------------------------------------- | ----------------------------------------------------------------------------------------------------------------------------------------------------------- |
| P0       | Testing and quality, Payments core                        | [#73](https://github.com/CodersAcademy006/Payment-s-Pipeline/issues/73) Deterministic fake provider with fault injection                                    |
| P0       | Cybersecurity, Payments core                              | [#75](https://github.com/CodersAcademy006/Payment-s-Pipeline/issues/75) Inbound webhook verification and inbox dedupe                                       |
| P0       | Operations and reliability, Ledger and accounting         | [#82](https://github.com/CodersAcademy006/Payment-s-Pipeline/issues/82) Minimal reconciliation spec: mismatch classes as an oracle                          |
| P0       | Payments core, Developer experience and docs              | [#72](https://github.com/CodersAcademy006/Payment-s-Pipeline/issues/72) Provider adapter interface and contract test suite                                  |
| P0       | Operations and reliability, Payments core                 | [#74](https://github.com/CodersAcademy006/Payment-s-Pipeline/issues/74) Unknown-outcome resolver                                                            |
| existing | Payments core                                             | [#8](https://github.com/CodersAcademy006/Payment-s-Pipeline/issues/8) Real gateway in test mode with signed webhooks                                        |
| existing | Operations and reliability                                | [#31](https://github.com/CodersAcademy006/Payment-s-Pipeline/issues/31) Receipts and failure notifications                                                  |
| P1       | Payments core                                             | [#78](https://github.com/CodersAcademy006/Payment-s-Pipeline/issues/78) 3DS and requires_action flow                                                        |
| P1       | Developer experience and docs, Operations and reliability | [#77](https://github.com/CodersAcademy006/Payment-s-Pipeline/issues/77) Outbound merchant webhooks                                                          |
| P1       | Operations and reliability, Developer experience and docs | [#81](https://github.com/CodersAcademy006/Payment-s-Pipeline/issues/81) Receipts and failure notifications from outbox events (covers #31)                  |
| P1       | Payments core                                             | [#76](https://github.com/CodersAcademy006/Payment-s-Pipeline/issues/76) Sandbox provider adapter (Razorpay or Cashfree): hosted checkout                    |
| P1       | UPI and rails, Payments core                              | [#79](https://github.com/CodersAcademy006/Payment-s-Pipeline/issues/79) UPI lab: payer app, PSP, NPCI-like switch, issuer and beneficiary banks (simulated) |
| P2       | UPI and rails                                             | [#80](https://github.com/CodersAcademy006/Payment-s-Pipeline/issues/80) UPI provider UAT integration behind the adapter                                     |

### R5 Risk, ML and AI

Rules first, then a shadow-mode ML scorer with fallback, review queue, read-only LLM explainer.

| Priority | Domain                                | Feature                                                                                                                                        |
| -------- | ------------------------------------- | ---------------------------------------------------------------------------------------------------------------------------------------------- |
| P0       | AI and ML, Payments core              | [#83](https://github.com/CodersAcademy006/Payment-s-Pipeline/issues/83) Risk decision log and policy versioning                                |
| existing | AI and ML, Payments core              | [#27](https://github.com/CodersAcademy006/Payment-s-Pipeline/issues/27) Rule-based fraud and risk checks                                       |
| P1       | AI and ML                             | [#86](https://github.com/CodersAcademy006/Payment-s-Pipeline/issues/86) Fraud dataset pipeline and baseline model                              |
| P1       | AI and ML                             | [#87](https://github.com/CodersAcademy006/Payment-s-Pipeline/issues/87) Gradient-boosted model training and evaluation                         |
| P1       | AI and ML, Operations and reliability | [#84](https://github.com/CodersAcademy006/Payment-s-Pipeline/issues/84) Manual review queue with analyst notes and override history            |
| P1       | AI and ML, Operations and reliability | [#88](https://github.com/CodersAcademy006/Payment-s-Pipeline/issues/88) Shadow-mode scorer with latency budget and rule fallback               |
| P1       | AI and ML, Testing and quality        | [#85](https://github.com/CodersAcademy006/Payment-s-Pipeline/issues/85) Synthetic transaction and fraud scenario generator                     |
| P2       | AI and ML, Operations and reliability | [#89](https://github.com/CodersAcademy006/Payment-s-Pipeline/issues/89) Drift and score-distribution monitoring                                |
| P2       | AI and ML, Cybersecurity              | [#90](https://github.com/CodersAcademy006/Payment-s-Pipeline/issues/90) LLM exception explainer (read-only)                                    |
| P2       | AI and ML, Operations and reliability | [#91](https://github.com/CodersAcademy006/Payment-s-Pipeline/issues/91) Statistical anomaly detection on settlement and reconciliation streams |

### R6 Operations, scale and evidence

Reconciliation, settlement, SLOs, dashboard, load tests, restore drill, runbooks, evidence pack.

| Priority | Domain                                                    | Feature                                                                                                                                                                      |
| -------- | --------------------------------------------------------- | ---------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| P0       | Testing and quality, Developer experience and docs        | [#103](https://github.com/CodersAcademy006/Payment-s-Pipeline/issues/103) Flagship end-to-end scenario script                                                                |
| P0       | Operations and reliability, Ledger and accounting         | [#93](https://github.com/CodersAcademy006/Payment-s-Pipeline/issues/93) Full three-way reconciliation and exception queue (covers #25)                                       |
| existing | Frontend and dashboards                                   | [#23](https://github.com/CodersAcademy006/Payment-s-Pipeline/issues/23) Dashboard calls missing endpoints                                                                    |
| existing | Frontend and dashboards                                   | [#13](https://github.com/CodersAcademy006/Payment-s-Pipeline/issues/13) Frontend components are stubs                                                                        |
| existing | Operations and reliability                                | [#30](https://github.com/CodersAcademy006/Payment-s-Pipeline/issues/30) Observability                                                                                        |
| existing | Operations and reliability, Ledger and accounting         | [#25](https://github.com/CodersAcademy006/Payment-s-Pipeline/issues/25) Reconciliation against settlement reports                                                            |
| P1       | Frontend and dashboards, Cybersecurity                    | [#98](https://github.com/CodersAcademy006/Payment-s-Pipeline/issues/98) Admin console: four-eyes refunds, audit viewer, review queue                                         |
| P1       | Operations and reliability                                | [#101](https://github.com/CodersAcademy006/Payment-s-Pipeline/issues/101) Backup and restore drill with ledger verification                                                  |
| P1       | Developer experience and docs, Compliance and privacy     | [#105](https://github.com/CodersAcademy006/Payment-s-Pipeline/issues/105) Evidence pack: ADRs, ledger spec, data dictionary, failure-mode analysis, provider contract        |
| P1       | Frontend and dashboards, Developer experience and docs    | [#96](https://github.com/CodersAcademy006/Payment-s-Pipeline/issues/96) Frontend foundation: buildable app, router, cookie auth, typed API client                            |
| P1       | Operations and reliability                                | [#94](https://github.com/CodersAcademy006/Payment-s-Pipeline/issues/94) Operational queues, SLIs and SLOs, alert rules (covers #30)                                          |
| P1       | Frontend and dashboards, Operations and reliability       | [#97](https://github.com/CodersAcademy006/Payment-s-Pipeline/issues/97) Operations dashboard: executive, operational, diagnostic views (covers #13, #23)                     |
| P1       | Compliance and privacy                                    | [#104](https://github.com/CodersAcademy006/Payment-s-Pipeline/issues/104) Regulatory position and data inventory                                                             |
| P1       | Operations and reliability, Developer experience and docs | [#102](https://github.com/CodersAcademy006/Payment-s-Pipeline/issues/102) Runbooks for stuck payments, duplicate events, delayed settlement, recon failure, ledger imbalance |
| P1       | Operations and reliability, Ledger and accounting         | [#92](https://github.com/CodersAcademy006/Payment-s-Pipeline/issues/92) Settlement batches, lines and payout records                                                         |
| P1       | Operations and reliability, Testing and quality           | [#99](https://github.com/CodersAcademy006/Payment-s-Pipeline/issues/99) k6 load tests with environment-tagged reports                                                        |
| P2       | Testing and quality, Operations and reliability           | [#106](https://github.com/CodersAcademy006/Payment-s-Pipeline/issues/106) Chaos and fault-injection harness                                                                  |
| P2       | Operations and reliability                                | [#95](https://github.com/CodersAcademy006/Payment-s-Pipeline/issues/95) OpenTelemetry tracing across API, workers and providers                                              |
| P2       | Operations and reliability                                | [#100](https://github.com/CodersAcademy006/Payment-s-Pipeline/issues/100) Scaling document                                                                                   |

### R7 Zero-cost expansion

Subscriptions, payouts, FX, KYB and AML workflow, multi-region and ledger-engine studies, all simulated and labelled.

| Priority | Domain                                             | Feature                                                                                                                                            |
| -------- | -------------------------------------------------- | -------------------------------------------------------------------------------------------------------------------------------------------------- |
| P2       | Compliance and privacy, AI and ML                  | [#111](https://github.com/CodersAcademy006/Payment-s-Pipeline/issues/111) AML scenario generation and case management                              |
| P2       | Payments core, Ledger and accounting               | [#109](https://github.com/CodersAcademy006/Payment-s-Pipeline/issues/109) FX simulation with quotes and locked rates                               |
| P2       | Compliance and privacy, Operations and reliability | [#114](https://github.com/CodersAcademy006/Payment-s-Pipeline/issues/114) ISO 20022 style bank files for payouts and statements                    |
| P2       | Ledger and accounting, Operations and reliability  | [#113](https://github.com/CodersAcademy006/Payment-s-Pipeline/issues/113) Ledger engine study: Formance and TigerBeetle versus our Postgres ledger |
| P2       | Payments core                                      | [#116](https://github.com/CodersAcademy006/Payment-s-Pipeline/issues/116) Marketplace splits                                                       |
| P2       | Compliance and privacy                             | [#110](https://github.com/CodersAcademy006/Payment-s-Pipeline/issues/110) Merchant KYB workflow and sanctions screening interface                  |
| P2       | Operations and reliability                         | [#112](https://github.com/CodersAcademy006/Payment-s-Pipeline/issues/112) Multi-region simulation                                                  |
| P2       | Payments core, Operations and reliability          | [#108](https://github.com/CodersAcademy006/Payment-s-Pipeline/issues/108) Payout simulation with maker-checker                                     |
| P2       | Payments core                                      | [#115](https://github.com/CodersAcademy006/Payment-s-Pipeline/issues/115) Second provider and routing                                              |
| P2       | Payments core                                      | [#107](https://github.com/CodersAcademy006/Payment-s-Pipeline/issues/107) Subscriptions and dunning with a controllable test clock                 |

## Feature rollout by domain

### Payments core

| Release | Priority | Feature                                                                                                                                                     |
| ------- | -------- | ----------------------------------------------------------------------------------------------------------------------------------------------------------- |
| R0      | P0       | [#38](https://github.com/CodersAcademy006/Payment-s-Pipeline/issues/38) Fail-closed test-only mode                                                          |
| R0      | existing | [#4](https://github.com/CodersAcademy006/Payment-s-Pipeline/issues/4) /payment/process marks everything Success                                             |
| R1      | P0       | [#40](https://github.com/CodersAcademy006/Payment-s-Pipeline/issues/40) Alembic migrations as the only schema bootstrap                                     |
| R1      | P0       | [#41](https://github.com/CodersAcademy006/Payment-s-Pipeline/issues/41) Tenant and actor model                                                              |
| R1      | existing | [#6](https://github.com/CodersAcademy006/Payment-s-Pipeline/issues/6) Money as integer minor units                                                          |
| R1      | P1       | [#42](https://github.com/CodersAcademy006/Payment-s-Pipeline/issues/42) Replace Postgres enums with text plus CHECK or reference tables                     |
| R3      | P0       | [#60](https://github.com/CodersAcademy006/Payment-s-Pipeline/issues/60) Card-like state machine with DB-backed transitions                                  |
| R3      | P0       | [#59](https://github.com/CodersAcademy006/Payment-s-Pipeline/issues/59) Domain model: orders, payment intents, attempts, provider operations                |
| R3      | P0       | [#62](https://github.com/CodersAcademy006/Payment-s-Pipeline/issues/62) Idempotency v2 (covers #7)                                                          |
| R3      | P0       | [#68](https://github.com/CodersAcademy006/Payment-s-Pipeline/issues/68) Transactional outbox and inbox                                                      |
| R3      | P0       | [#61](https://github.com/CodersAcademy006/Payment-s-Pipeline/issues/61) UPI payment-method lifecycle as its own state machine                               |
| R3      | existing | [#26](https://github.com/CodersAcademy006/Payment-s-Pipeline/issues/26) Refunds and disputes                                                                |
| R3      | existing | [#7](https://github.com/CodersAcademy006/Payment-s-Pipeline/issues/7) State machine and idempotency keys                                                    |
| R3      | P1       | [#65](https://github.com/CodersAcademy006/Payment-s-Pipeline/issues/65) Capture, refund and void aggregate invariants                                       |
| R3      | P1       | [#66](https://github.com/CodersAcademy006/Payment-s-Pipeline/issues/66) Dispute workflow: evidence, deadlines, financial outcome                            |
| R4      | P0       | [#73](https://github.com/CodersAcademy006/Payment-s-Pipeline/issues/73) Deterministic fake provider with fault injection                                    |
| R4      | P0       | [#75](https://github.com/CodersAcademy006/Payment-s-Pipeline/issues/75) Inbound webhook verification and inbox dedupe                                       |
| R4      | P0       | [#72](https://github.com/CodersAcademy006/Payment-s-Pipeline/issues/72) Provider adapter interface and contract test suite                                  |
| R4      | P0       | [#74](https://github.com/CodersAcademy006/Payment-s-Pipeline/issues/74) Unknown-outcome resolver                                                            |
| R4      | existing | [#8](https://github.com/CodersAcademy006/Payment-s-Pipeline/issues/8) Real gateway in test mode with signed webhooks                                        |
| R4      | P1       | [#78](https://github.com/CodersAcademy006/Payment-s-Pipeline/issues/78) 3DS and requires_action flow                                                        |
| R4      | P1       | [#76](https://github.com/CodersAcademy006/Payment-s-Pipeline/issues/76) Sandbox provider adapter (Razorpay or Cashfree): hosted checkout                    |
| R4      | P1       | [#79](https://github.com/CodersAcademy006/Payment-s-Pipeline/issues/79) UPI lab: payer app, PSP, NPCI-like switch, issuer and beneficiary banks (simulated) |
| R5      | P0       | [#83](https://github.com/CodersAcademy006/Payment-s-Pipeline/issues/83) Risk decision log and policy versioning                                             |
| R5      | existing | [#27](https://github.com/CodersAcademy006/Payment-s-Pipeline/issues/27) Rule-based fraud and risk checks                                                    |
| R7      | P2       | [#109](https://github.com/CodersAcademy006/Payment-s-Pipeline/issues/109) FX simulation with quotes and locked rates                                        |
| R7      | P2       | [#116](https://github.com/CodersAcademy006/Payment-s-Pipeline/issues/116) Marketplace splits                                                                |
| R7      | P2       | [#108](https://github.com/CodersAcademy006/Payment-s-Pipeline/issues/108) Payout simulation with maker-checker                                              |
| R7      | P2       | [#115](https://github.com/CodersAcademy006/Payment-s-Pipeline/issues/115) Second provider and routing                                                       |
| R7      | P2       | [#107](https://github.com/CodersAcademy006/Payment-s-Pipeline/issues/107) Subscriptions and dunning with a controllable test clock                          |

### Ledger and accounting

| Release | Priority | Feature                                                                                                                                            |
| ------- | -------- | -------------------------------------------------------------------------------------------------------------------------------------------------- |
| R1      | existing | [#6](https://github.com/CodersAcademy006/Payment-s-Pipeline/issues/6) Money as integer minor units                                                 |
| R3      | P0       | [#67](https://github.com/CodersAcademy006/Payment-s-Pipeline/issues/67) Append-only audit log with system actors and DB immutability               |
| R3      | P0       | [#63](https://github.com/CodersAcademy006/Payment-s-Pipeline/issues/63) Chart of accounts, fee and GST posting, rounding policy                    |
| R3      | P0       | [#64](https://github.com/CodersAcademy006/Payment-s-Pipeline/issues/64) Ledger zero-sum enforcement and property tests                             |
| R3      | existing | [#28](https://github.com/CodersAcademy006/Payment-s-Pipeline/issues/28) Audit log on every state change                                            |
| R3      | existing | [#24](https://github.com/CodersAcademy006/Payment-s-Pipeline/issues/24) Double-entry ledger                                                        |
| R3      | P1       | [#65](https://github.com/CodersAcademy006/Payment-s-Pipeline/issues/65) Capture, refund and void aggregate invariants                              |
| R4      | P0       | [#82](https://github.com/CodersAcademy006/Payment-s-Pipeline/issues/82) Minimal reconciliation spec: mismatch classes as an oracle                 |
| R6      | P0       | [#93](https://github.com/CodersAcademy006/Payment-s-Pipeline/issues/93) Full three-way reconciliation and exception queue (covers #25)             |
| R6      | existing | [#25](https://github.com/CodersAcademy006/Payment-s-Pipeline/issues/25) Reconciliation against settlement reports                                  |
| R6      | P1       | [#92](https://github.com/CodersAcademy006/Payment-s-Pipeline/issues/92) Settlement batches, lines and payout records                               |
| R7      | P2       | [#109](https://github.com/CodersAcademy006/Payment-s-Pipeline/issues/109) FX simulation with quotes and locked rates                               |
| R7      | P2       | [#113](https://github.com/CodersAcademy006/Payment-s-Pipeline/issues/113) Ledger engine study: Formance and TigerBeetle versus our Postgres ledger |

### Cybersecurity

| Release | Priority | Feature                                                                                                                                         |
| ------- | -------- | ----------------------------------------------------------------------------------------------------------------------------------------------- |
| R0      | P0       | [#38](https://github.com/CodersAcademy006/Payment-s-Pipeline/issues/38) Fail-closed test-only mode                                              |
| R0      | P0       | [#39](https://github.com/CodersAcademy006/Payment-s-Pipeline/issues/39) Remove debug server and add JSON error handling                         |
| R0      | existing | [#4](https://github.com/CodersAcademy006/Payment-s-Pipeline/issues/4) /payment/process marks everything Success                                 |
| R0      | existing | [#22](https://github.com/CodersAcademy006/Payment-s-Pipeline/issues/22) Hardcoded SMTP login                                                    |
| R1      | P0       | [#47](https://github.com/CodersAcademy006/Payment-s-Pipeline/issues/47) CI hardening and real-Postgres concurrency harness                      |
| R1      | P0       | [#43](https://github.com/CodersAcademy006/Payment-s-Pipeline/issues/43) Config and secrets handling                                             |
| R1      | P0       | [#41](https://github.com/CodersAcademy006/Payment-s-Pipeline/issues/41) Tenant and actor model                                                  |
| R1      | P1       | [#44](https://github.com/CodersAcademy006/Payment-s-Pipeline/issues/44) Structured JSON logs, correlation IDs and redaction                     |
| R2      | P0       | [#51](https://github.com/CodersAcademy006/Payment-s-Pipeline/issues/51) Argon2id passwords, NIST-style rules, enumeration-safe auth (covers #2) |
| R2      | P0       | [#48](https://github.com/CodersAcademy006/Payment-s-Pipeline/issues/48) Merchant API keys: hashed, scoped, prefixed, rotatable                  |
| R2      | P0       | [#49](https://github.com/CodersAcademy006/Payment-s-Pipeline/issues/49) Object-level authorization and tenant isolation tests                   |
| R2      | P0       | [#50](https://github.com/CodersAcademy006/Payment-s-Pipeline/issues/50) RBAC for merchant, operator and system actors                           |
| R2      | P0       | [#53](https://github.com/CodersAcademy006/Payment-s-Pipeline/issues/53) Rate limiting and abuse controls on Valkey                              |
| R2      | P0       | [#52](https://github.com/CodersAcademy006/Payment-s-Pipeline/issues/52) Sessions: short-lived JWT, rotating refresh in httpOnly cookie, CSRF    |
| R2      | existing | [#3](https://github.com/CodersAcademy006/Payment-s-Pipeline/issues/3) No auth on payment endpoints                                              |
| R2      | existing | [#2](https://github.com/CodersAcademy006/Payment-s-Pipeline/issues/2) Passwords stored in plaintext                                             |
| R2      | existing | [#29](https://github.com/CodersAcademy006/Payment-s-Pipeline/issues/29) Security hardening                                                      |
| R2      | P1       | [#55](https://github.com/CodersAcademy006/Payment-s-Pipeline/issues/55) Key management: key IDs, rotation, envelope encryption helper           |
| R2      | P1       | [#57](https://github.com/CodersAcademy006/Payment-s-Pipeline/issues/57) SSRF-safe outbound HTTP client                                          |
| R2      | P1       | [#56](https://github.com/CodersAcademy006/Payment-s-Pipeline/issues/56) Security headers, CORS policy and cookie hardening                      |
| R2      | P1       | [#58](https://github.com/CodersAcademy006/Payment-s-Pipeline/issues/58) Threat model and OWASP API Top 10 test suite                            |
| R2      | P1       | [#54](https://github.com/CodersAcademy006/Payment-s-Pipeline/issues/54) Two-factor auth: encrypted secrets, replay protection, recovery codes   |
| R3      | P0       | [#67](https://github.com/CodersAcademy006/Payment-s-Pipeline/issues/67) Append-only audit log with system actors and DB immutability            |
| R3      | P0       | [#69](https://github.com/CodersAcademy006/Payment-s-Pipeline/issues/69) Card data guard: allowlisted payment method fields, no PAN or CVV       |
| R3      | P0       | [#62](https://github.com/CodersAcademy006/Payment-s-Pipeline/issues/62) Idempotency v2 (covers #7)                                              |
| R3      | existing | [#28](https://github.com/CodersAcademy006/Payment-s-Pipeline/issues/28) Audit log on every state change                                         |
| R3      | P1       | [#70](https://github.com/CodersAcademy006/Payment-s-Pipeline/issues/70) Data retention and erasure design                                       |
| R4      | P0       | [#75](https://github.com/CodersAcademy006/Payment-s-Pipeline/issues/75) Inbound webhook verification and inbox dedupe                           |
| R5      | P2       | [#90](https://github.com/CodersAcademy006/Payment-s-Pipeline/issues/90) LLM exception explainer (read-only)                                     |
| R6      | P1       | [#98](https://github.com/CodersAcademy006/Payment-s-Pipeline/issues/98) Admin console: four-eyes refunds, audit viewer, review queue            |

### AI and ML

| Release | Priority | Feature                                                                                                                                        |
| ------- | -------- | ---------------------------------------------------------------------------------------------------------------------------------------------- |
| R5      | P0       | [#83](https://github.com/CodersAcademy006/Payment-s-Pipeline/issues/83) Risk decision log and policy versioning                                |
| R5      | existing | [#27](https://github.com/CodersAcademy006/Payment-s-Pipeline/issues/27) Rule-based fraud and risk checks                                       |
| R5      | P1       | [#86](https://github.com/CodersAcademy006/Payment-s-Pipeline/issues/86) Fraud dataset pipeline and baseline model                              |
| R5      | P1       | [#87](https://github.com/CodersAcademy006/Payment-s-Pipeline/issues/87) Gradient-boosted model training and evaluation                         |
| R5      | P1       | [#84](https://github.com/CodersAcademy006/Payment-s-Pipeline/issues/84) Manual review queue with analyst notes and override history            |
| R5      | P1       | [#88](https://github.com/CodersAcademy006/Payment-s-Pipeline/issues/88) Shadow-mode scorer with latency budget and rule fallback               |
| R5      | P1       | [#85](https://github.com/CodersAcademy006/Payment-s-Pipeline/issues/85) Synthetic transaction and fraud scenario generator                     |
| R5      | P2       | [#89](https://github.com/CodersAcademy006/Payment-s-Pipeline/issues/89) Drift and score-distribution monitoring                                |
| R5      | P2       | [#90](https://github.com/CodersAcademy006/Payment-s-Pipeline/issues/90) LLM exception explainer (read-only)                                    |
| R5      | P2       | [#91](https://github.com/CodersAcademy006/Payment-s-Pipeline/issues/91) Statistical anomaly detection on settlement and reconciliation streams |
| R7      | P2       | [#111](https://github.com/CodersAcademy006/Payment-s-Pipeline/issues/111) AML scenario generation and case management                          |

### Operations and reliability

| Release | Priority | Feature                                                                                                                                                                      |
| ------- | -------- | ---------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| R1      | P0       | [#40](https://github.com/CodersAcademy006/Payment-s-Pipeline/issues/40) Alembic migrations as the only schema bootstrap                                                      |
| R1      | existing | [#32](https://github.com/CodersAcademy006/Payment-s-Pipeline/issues/32) Migrations and deploy path                                                                           |
| R1      | P1       | [#45](https://github.com/CodersAcademy006/Payment-s-Pipeline/issues/45) Docker Compose stack with health and readiness                                                       |
| R1      | P1       | [#44](https://github.com/CodersAcademy006/Payment-s-Pipeline/issues/44) Structured JSON logs, correlation IDs and redaction                                                  |
| R2      | P0       | [#53](https://github.com/CodersAcademy006/Payment-s-Pipeline/issues/53) Rate limiting and abuse controls on Valkey                                                           |
| R3      | P0       | [#68](https://github.com/CodersAcademy006/Payment-s-Pipeline/issues/68) Transactional outbox and inbox                                                                       |
| R4      | P0       | [#82](https://github.com/CodersAcademy006/Payment-s-Pipeline/issues/82) Minimal reconciliation spec: mismatch classes as an oracle                                           |
| R4      | P0       | [#74](https://github.com/CodersAcademy006/Payment-s-Pipeline/issues/74) Unknown-outcome resolver                                                                             |
| R4      | existing | [#31](https://github.com/CodersAcademy006/Payment-s-Pipeline/issues/31) Receipts and failure notifications                                                                   |
| R4      | P1       | [#77](https://github.com/CodersAcademy006/Payment-s-Pipeline/issues/77) Outbound merchant webhooks                                                                           |
| R4      | P1       | [#81](https://github.com/CodersAcademy006/Payment-s-Pipeline/issues/81) Receipts and failure notifications from outbox events (covers #31)                                   |
| R5      | P1       | [#84](https://github.com/CodersAcademy006/Payment-s-Pipeline/issues/84) Manual review queue with analyst notes and override history                                          |
| R5      | P1       | [#88](https://github.com/CodersAcademy006/Payment-s-Pipeline/issues/88) Shadow-mode scorer with latency budget and rule fallback                                             |
| R5      | P2       | [#89](https://github.com/CodersAcademy006/Payment-s-Pipeline/issues/89) Drift and score-distribution monitoring                                                              |
| R5      | P2       | [#91](https://github.com/CodersAcademy006/Payment-s-Pipeline/issues/91) Statistical anomaly detection on settlement and reconciliation streams                               |
| R6      | P0       | [#93](https://github.com/CodersAcademy006/Payment-s-Pipeline/issues/93) Full three-way reconciliation and exception queue (covers #25)                                       |
| R6      | existing | [#30](https://github.com/CodersAcademy006/Payment-s-Pipeline/issues/30) Observability                                                                                        |
| R6      | existing | [#25](https://github.com/CodersAcademy006/Payment-s-Pipeline/issues/25) Reconciliation against settlement reports                                                            |
| R6      | P1       | [#101](https://github.com/CodersAcademy006/Payment-s-Pipeline/issues/101) Backup and restore drill with ledger verification                                                  |
| R6      | P1       | [#94](https://github.com/CodersAcademy006/Payment-s-Pipeline/issues/94) Operational queues, SLIs and SLOs, alert rules (covers #30)                                          |
| R6      | P1       | [#97](https://github.com/CodersAcademy006/Payment-s-Pipeline/issues/97) Operations dashboard: executive, operational, diagnostic views (covers #13, #23)                     |
| R6      | P1       | [#102](https://github.com/CodersAcademy006/Payment-s-Pipeline/issues/102) Runbooks for stuck payments, duplicate events, delayed settlement, recon failure, ledger imbalance |
| R6      | P1       | [#92](https://github.com/CodersAcademy006/Payment-s-Pipeline/issues/92) Settlement batches, lines and payout records                                                         |
| R6      | P1       | [#99](https://github.com/CodersAcademy006/Payment-s-Pipeline/issues/99) k6 load tests with environment-tagged reports                                                        |
| R6      | P2       | [#106](https://github.com/CodersAcademy006/Payment-s-Pipeline/issues/106) Chaos and fault-injection harness                                                                  |
| R6      | P2       | [#95](https://github.com/CodersAcademy006/Payment-s-Pipeline/issues/95) OpenTelemetry tracing across API, workers and providers                                              |
| R6      | P2       | [#100](https://github.com/CodersAcademy006/Payment-s-Pipeline/issues/100) Scaling document                                                                                   |
| R7      | P2       | [#114](https://github.com/CodersAcademy006/Payment-s-Pipeline/issues/114) ISO 20022 style bank files for payouts and statements                                              |
| R7      | P2       | [#113](https://github.com/CodersAcademy006/Payment-s-Pipeline/issues/113) Ledger engine study: Formance and TigerBeetle versus our Postgres ledger                           |
| R7      | P2       | [#112](https://github.com/CodersAcademy006/Payment-s-Pipeline/issues/112) Multi-region simulation                                                                            |
| R7      | P2       | [#108](https://github.com/CodersAcademy006/Payment-s-Pipeline/issues/108) Payout simulation with maker-checker                                                               |

### Testing and quality

| Release | Priority | Feature                                                                                                                       |
| ------- | -------- | ----------------------------------------------------------------------------------------------------------------------------- |
| R1      | P0       | [#47](https://github.com/CodersAcademy006/Payment-s-Pipeline/issues/47) CI hardening and real-Postgres concurrency harness    |
| R2      | P0       | [#49](https://github.com/CodersAcademy006/Payment-s-Pipeline/issues/49) Object-level authorization and tenant isolation tests |
| R2      | P1       | [#58](https://github.com/CodersAcademy006/Payment-s-Pipeline/issues/58) Threat model and OWASP API Top 10 test suite          |
| R3      | P0       | [#64](https://github.com/CodersAcademy006/Payment-s-Pipeline/issues/64) Ledger zero-sum enforcement and property tests        |
| R3      | P0       | [#71](https://github.com/CodersAcademy006/Payment-s-Pipeline/issues/71) Postgres concurrency and crash test suite             |
| R4      | P0       | [#73](https://github.com/CodersAcademy006/Payment-s-Pipeline/issues/73) Deterministic fake provider with fault injection      |
| R5      | P1       | [#85](https://github.com/CodersAcademy006/Payment-s-Pipeline/issues/85) Synthetic transaction and fraud scenario generator    |
| R6      | P0       | [#103](https://github.com/CodersAcademy006/Payment-s-Pipeline/issues/103) Flagship end-to-end scenario script                 |
| R6      | P1       | [#99](https://github.com/CodersAcademy006/Payment-s-Pipeline/issues/99) k6 load tests with environment-tagged reports         |
| R6      | P2       | [#106](https://github.com/CodersAcademy006/Payment-s-Pipeline/issues/106) Chaos and fault-injection harness                   |

### Compliance and privacy

| Release | Priority | Feature                                                                                                                                                               |
| ------- | -------- | --------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| R2      | P1       | [#58](https://github.com/CodersAcademy006/Payment-s-Pipeline/issues/58) Threat model and OWASP API Top 10 test suite                                                  |
| R3      | P0       | [#69](https://github.com/CodersAcademy006/Payment-s-Pipeline/issues/69) Card data guard: allowlisted payment method fields, no PAN or CVV                             |
| R3      | P1       | [#70](https://github.com/CodersAcademy006/Payment-s-Pipeline/issues/70) Data retention and erasure design                                                             |
| R6      | P1       | [#105](https://github.com/CodersAcademy006/Payment-s-Pipeline/issues/105) Evidence pack: ADRs, ledger spec, data dictionary, failure-mode analysis, provider contract |
| R6      | P1       | [#104](https://github.com/CodersAcademy006/Payment-s-Pipeline/issues/104) Regulatory position and data inventory                                                      |
| R7      | P2       | [#111](https://github.com/CodersAcademy006/Payment-s-Pipeline/issues/111) AML scenario generation and case management                                                 |
| R7      | P2       | [#114](https://github.com/CodersAcademy006/Payment-s-Pipeline/issues/114) ISO 20022 style bank files for payouts and statements                                       |
| R7      | P2       | [#110](https://github.com/CodersAcademy006/Payment-s-Pipeline/issues/110) Merchant KYB workflow and sanctions screening interface                                     |

### UPI and rails

| Release | Priority | Feature                                                                                                                                                     |
| ------- | -------- | ----------------------------------------------------------------------------------------------------------------------------------------------------------- |
| R3      | P0       | [#61](https://github.com/CodersAcademy006/Payment-s-Pipeline/issues/61) UPI payment-method lifecycle as its own state machine                               |
| R4      | P1       | [#79](https://github.com/CodersAcademy006/Payment-s-Pipeline/issues/79) UPI lab: payer app, PSP, NPCI-like switch, issuer and beneficiary banks (simulated) |
| R4      | P2       | [#80](https://github.com/CodersAcademy006/Payment-s-Pipeline/issues/80) UPI provider UAT integration behind the adapter                                     |

### Frontend and dashboards

| Release | Priority | Feature                                                                                                                                                  |
| ------- | -------- | -------------------------------------------------------------------------------------------------------------------------------------------------------- |
| R6      | existing | [#23](https://github.com/CodersAcademy006/Payment-s-Pipeline/issues/23) Dashboard calls missing endpoints                                                |
| R6      | existing | [#13](https://github.com/CodersAcademy006/Payment-s-Pipeline/issues/13) Frontend components are stubs                                                    |
| R6      | P1       | [#98](https://github.com/CodersAcademy006/Payment-s-Pipeline/issues/98) Admin console: four-eyes refunds, audit viewer, review queue                     |
| R6      | P1       | [#96](https://github.com/CodersAcademy006/Payment-s-Pipeline/issues/96) Frontend foundation: buildable app, router, cookie auth, typed API client        |
| R6      | P1       | [#97](https://github.com/CodersAcademy006/Payment-s-Pipeline/issues/97) Operations dashboard: executive, operational, diagnostic views (covers #13, #23) |

### Developer experience and docs

| Release | Priority | Feature                                                                                                                                                                      |
| ------- | -------- | ---------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| R1      | P0       | [#43](https://github.com/CodersAcademy006/Payment-s-Pipeline/issues/43) Config and secrets handling                                                                          |
| R1      | existing | [#14](https://github.com/CodersAcademy006/Payment-s-Pipeline/issues/14) README, setup guide and API docs                                                                     |
| R1      | P1       | [#46](https://github.com/CodersAcademy006/Payment-s-Pipeline/issues/46) API conventions: OpenAPI, /v1, cursor pagination, error contract                                     |
| R1      | P1       | [#45](https://github.com/CodersAcademy006/Payment-s-Pipeline/issues/45) Docker Compose stack with health and readiness                                                       |
| R4      | P0       | [#72](https://github.com/CodersAcademy006/Payment-s-Pipeline/issues/72) Provider adapter interface and contract test suite                                                   |
| R4      | P1       | [#77](https://github.com/CodersAcademy006/Payment-s-Pipeline/issues/77) Outbound merchant webhooks                                                                           |
| R4      | P1       | [#81](https://github.com/CodersAcademy006/Payment-s-Pipeline/issues/81) Receipts and failure notifications from outbox events (covers #31)                                   |
| R6      | P0       | [#103](https://github.com/CodersAcademy006/Payment-s-Pipeline/issues/103) Flagship end-to-end scenario script                                                                |
| R6      | P1       | [#105](https://github.com/CodersAcademy006/Payment-s-Pipeline/issues/105) Evidence pack: ADRs, ledger spec, data dictionary, failure-mode analysis, provider contract        |
| R6      | P1       | [#96](https://github.com/CodersAcademy006/Payment-s-Pipeline/issues/96) Frontend foundation: buildable app, router, cookie auth, typed API client                            |
| R6      | P1       | [#102](https://github.com/CodersAcademy006/Payment-s-Pipeline/issues/102) Runbooks for stuck payments, duplicate events, delayed settlement, recon failure, ledger imbalance |

## Cross-cutting rules

- Every feature ships with the proof written in its issue; a check that was not run is not a pass.
- Every run and claim gets a report under `docs/reports/` (tables, raw output, environment).
- No release starts its P1 work while a P0 of the previous release is open.
- Anything simulated is labelled as simulated in the docs and the UI.
- Licences are checked before any dependency or dataset is added; non-commercial data is marked.

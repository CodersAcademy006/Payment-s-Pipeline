# Design review, 2026-12-17

Inputs: a code audit (run, not only read), an independent reviewer pass, web research on production
payment systems, and a second-opinion review. Every claim below is marked as verified by running
code, sourced, or unverified. Tracking issue: #37.

## 1. Code audit (verified by running)

- `Transaction.create_transaction()` raises `InvalidTransactionState` (status validator reads `None`).
- `POST /payment/process` raises the same error and takes `user_id` from the body.
- `POST /auth/login` raises `InvalidRequestError` (filters a `password` column that does not exist).
- A fresh app has no tables (nothing but the test fixture calls `create_all`); register raises
  `OperationalError`.
- Idempotency: expired keys are still served; user B reusing user A's key receives A's response.
- Full list of 44 further findings: see the reviewer report summarised in issue #37 and the
  per-feature issues in the R0 to R3 milestones.

## 2. What the research says a real pipeline needs

Consensus across Stripe documentation, AWS guidance and practitioner write-ups (secondary sources are
marked in issue bodies):

- Idempotency keyed per merchant and operation, with request hash and in-flight state.
- Append-only double-entry ledger; corrections by compensating entries; balances derived.
- Explicit state machines; an `unknown` outcome resolved by querying the provider.
- Transactional outbox for events; at-least-once delivery with idempotent consumers; inbox for
  inbound provider events.
- Refunds, disputes, settlements and payouts as their own entities.
- Reconciliation from the start, with an exception queue and aging.
- Webhook verification: raw-body HMAC, constant-time compare, timestamp window, event-ID dedupe,
  confirm via API before releasing value (OWASP webhook cheat sheet, Razorpay docs).
- Hot accounts: batch writes per account (Uber engineering, 250 ms windows) or a purpose-built
  ledger database (TigerBeetle, replicated not partitioned).
- Fraud scoring under a latency budget with a rule fallback (Stripe states under 100 ms).

## 3. Second-opinion review: what changed in the plan

Adopted:

1. Separate order, payment intent, payment attempt and provider operation; do not use one
   transactions table.
2. UPI intent and QR get their own state machine, not authorize and capture.
3. Settlement is separate from payment state; success is not settlement.
4. Outbox and inbox move into the payment core release, before the first provider integration.
5. Minimal but real tenant isolation and object-level authorization before any payment endpoint;
   fancy login features come later.
6. Fake provider with fault injection first, one sandbox adapter second, no more until the adapter
   boundary proves itself.
7. Deterministic rules and manual review before ML; ML runs in shadow mode first.
8. Reconciliation, metrics, restore drills and runbooks start early, not at the end.
9. Fail-closed test mode: `ALLOW_LIVE=false`, reject live credentials and non-sandbox hosts.
10. SSRF-safe outbound client for merchant webhook URLs.
11. Use one flagship scenario (UPI timeout, duplicate webhook, delayed settlement, partial refund,
    cross-merchant access attempt, worker crash) as the demonstration of correctness.

Corrections to our own earlier claims:

- Postgres enums can be extended with `ALTER TYPE ... ADD VALUE`; removal and reordering are the
  real problem. The plan still moves to text plus CHECK or reference tables.
- `NUMERIC` is exact. Integer minor units are chosen for a clearer contract, not because `NUMERIC`
  is unsafe. Rates use explicit decimal arithmetic.
- A row-level CHECK cannot enforce a journal sum; a deferred constraint trigger or a single posting
  procedure is needed. Avoid hiding all domain rules in triggers.
- The regulatory perimeter: the project is a simulator, not a payment aggregator, PSP, TPAP or NPCI
  participant, and must not claim to be.

## 4. Free and open-source options (licences from secondary sources; verify on the repositories)

| Need             | Option                          | Licence                           | Notes                                                                                     |
| ---------------- | ------------------------------- | --------------------------------- | ----------------------------------------------------------------------------------------- |
| Ledger study     | TigerBeetle, Formance, Blnk     | Apache-2.0, MIT, Apache-2.0 core  | Study and benchmark; our Postgres ledger stays first                                      |
| Orchestration    | Hyperswitch (Juspay)            | Apache-2.0                        | Reference design for the provider interface; 300+ connectors claimed                      |
| ISO 8583         | jPOS                            | AGPL-3.0                          | Library, not a simulator; review AGPL before use                                          |
| ISO 20022        | Prowide ISO 20022               | Apache-2.0                        | Message parsing only                                                                      |
| Subscriptions    | Kill Bill                       | Apache-2.0                        | Optional separate service                                                                 |
| AML data         | IBM AMLSim                      | Apache-2.0                        | Synthetic scenarios only                                                                  |
| Sanctions        | OpenSanctions / yente           | Software MIT, data CC BY-NC 4.0   | Non-commercial only                                                                       |
| Cache and limit  | Valkey                          | BSD-3-Clause                      | Not a source of truth                                                                     |
| ML               | XGBoost, LightGBM, scikit-learn | Apache-2.0, MIT, BSD-3-Clause     | Quality depends on labels                                                                 |
| UPI sandboxes    | Cashfree, PhonePe UAT, PayU     | Vendor sandboxes, SDKs Apache-2.0 | Proprietary but free; feature enablement can change                                       |
| UPI via Razorpay | Test VPAs                       | Vendor                            | Docs state UPI intent and QR are live-mode only; unsuitable under a no-real-money rule    |
| UPI network      | none found                      | -                                 | No maintained open-source NPCI-conformant simulator found; build a labelled synthetic lab |

UPI collect: PayU documentation reports NPCI deprecated collect for ordinary P2M from 2026-02-28.
This is a vendor statement; verify against the NPCI circular before relying on it.

## 5. Unverified items

- Exact RBI payment aggregator numbers and timelines (secondary summaries only).
- NIST 800-63B password rule details (from memory).
- Licence text of the PaySim dataset and the IEEE-CIS competition data.
- Current availability of each provider sandbox feature.

# PLAN

Goal: a payment orchestration and ledger platform that demonstrates correct financial invariants
under retries, concurrency, delayed provider responses, duplicate events and reconciliation
failures. Constraint: total cost 0. Free and open source only, sandbox and test modes only, no real
money. Feature rollout by domain is in [ROADMAP.md](ROADMAP.md). Tracking issue: #37. Evidence for
every design decision is in `docs/research/`.

Baseline audited 2026-12-17: the app boots and 7 tests pass, but every payment-path function crashes
or is unsafe, a fresh install has no tables, and idempotency leaks data across users.

## Design rules

- Money is integer minor units plus an ISO 4217 exponent. Rates are integer basis points or explicit
  decimals. Rounding rules are documented.
- The ledger is the source of truth. Balances are derived. Entries are append-only. Corrections are
  compensating journals. Zero sum per currency is enforced in Postgres.
- Order, payment intent, payment attempt and provider operation are separate records. Settlement and
  payout are separate from payment state. Refunds and disputes are separate entities.
- Card-like payments and UPI have different state machines. An `unknown` outcome is a first-class
  state resolved by querying the provider. Success is never inferred from a redirect or callback.
- Every state change is one DB transaction: row change, ledger entries, audit row, outbox row.
  Inbound provider events go through an inbox with dedupe.
- The gateway is behind an interface. Never hold a DB transaction across a network call.
- No card data on our servers (hosted checkout, tokens only), enforced at the API and the DB.
- Every tenant-owned row carries merchant_id; every route authorizes the object, not just the caller.
- Test mode only. Live credentials and non-sandbox hosts are rejected at startup.
- Text columns with CHECK constraints or reference tables, not native Postgres enums.
- Every run and claim gets a report under `docs/reports/`.

## Releases

Each release is a GitHub milestone; each feature is one issue with scope and a proof.

| Release | Name                           | Outcome                                                                                             |
| ------- | ------------------------------ | --------------------------------------------------------------------------------------------------- |
| R0      | Containment                    | No route can send mail, take a payment or log in unsafely; test-only guard on                       |
| R1      | Executable foundation          | Migrations, tenant and actor model, minor-unit money, logs, Docker, CI on real Postgres             |
| R2      | Security and authorization     | Tenant isolation, hashed API keys, RBAC, sessions, rate limits, key lifecycle, threat model         |
| R3      | Payment domain and ledger      | Intents, attempts, state machines, idempotency, ledger, outbox and inbox, audit, card data guard    |
| R4      | Providers and rails            | Fake provider with faults, one sandbox adapter, webhooks, unknown resolver, UPI lab                 |
| R5      | Risk, ML and AI                | Rules, review queue, shadow-mode ML scorer with fallback, read-only LLM explainer                   |
| R6      | Operations, scale and evidence | Reconciliation, settlement, SLOs, dashboard, load tests, restore drill, runbooks, flagship scenario |
| R7      | Zero-cost expansion            | Subscriptions, payouts, FX, KYB and AML workflow, multi-region and ledger-engine studies            |

Order is fixed: R0 to R7. Parallel work inside a release is fine; two people on one file is not.
One branch and PR per issue group, one commit per change, issue referenced in every commit.

## Rules of work

- Two failed tries on one step: stop, note what failed, re-plan.
- Each issue lists a proof that could fail; a green check that was not run is not a pass.
- Reconciliation, metrics and restore drills start in R4 to R6 but are designed from R3.
- README is rewritten to match this plan when R0 ships.

## Known limits (stated up front)

- Billions of requests cannot be proven on one machine. We design for it and publish measured
  numbers with their environment.
- The fraud model trains on public or synthetic data, not production traffic.
- This is a simulator. It is not a payment aggregator, PSP, TPAP, bank or NPCI participant, and it
  claims no certification. Real UPI needs a sponsor PSP bank and NPCI onboarding.
- Real KYC, FX execution, real payouts and independent failure domains are out of scope; they are
  simulated and labelled as simulations.

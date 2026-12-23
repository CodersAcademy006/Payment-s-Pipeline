"""Builds questions.json. Ids are stable; only ever append, never renumber.
Run: python3 tools/discovery/build_questions.py"""

import json
import os

C = {}


def cat(name, rows):
    C[name] = rows


cat(
    "1. Vision and identity",
    [
        (
            "vis-01",
            "What is this project for: portfolio, learning, a real product, or a mix?",
            "Scope, proof standard and 'done' all depend on it.",
            "SETTLED: portfolio plus learning, sandbox only.",
        ),
        (
            "vis-02",
            "Name the one person you picture using this. Job title, what they do on Monday morning.",
            "A system for 'developers and merchants and banks' has no design centre.",
            "One persona: a backend developer evaluating payment infrastructure.",
        ),
        (
            "vis-03",
            "Finish the sentence: 'This is the only payments project where you can see ____'.",
            "Differentiation for a portfolio is one memorable provable claim.",
            "'every money movement replayed and proven balanced under injected failure'.",
        ),
        (
            "vis-04",
            "Which label fits: payment gateway, orchestrator, ledger service, or simulator? Pick one primary.",
            "Each label implies different features. The plan says orchestration plus ledger, not PSP.",
            "Orchestrator plus ledger, with a provider simulator as a test tool.",
        ),
        (
            "vis-05",
            "What would a hiring manager at a payments company need to see in 10 minutes to be impressed?",
            "Forces the demo to be designed, not discovered.",
            "One page: architecture, an invariant report, a failure-injection run.",
        ),
        (
            "vis-06",
            "What does success look like at 6 months, 1 year, 3 years?",
            "Without a horizon every feature looks equally urgent.",
            "6 months: ledger plus checkout proven. 1 year: wallet, providers, risk shadow mode. 3 years: only decide after validation.",
        ),
        (
            "vis-07",
            "What would make you abandon or radically change this project?",
            "Kill criteria written now prevent sunk-cost drift later.",
            "Example: no working ledger with passing invariants after 4 months.",
        ),
        (
            "vis-08",
            "How many hours per week can you really give this, and for how long before something else (OSS, ScoreOne, job search) takes priority?",
            "Roadmap size must match capacity or R0 to R7 stays a wish list.",
            "Plan for the lower number.",
        ),
        (
            "vis-09",
            "Is the 'India first' angle (UPI, INR, RBI) part of the identity, or just the default currency?",
            "It changes which rails and regulations you must read.",
            "India-flavoured defaults, global architecture.",
        ),
    ],
)

cat(
    "2. Payments domain scope",
    [
        (
            "dom-01",
            "Which flows are in scope: merchant checkout, wallet/P2P, or both?",
            "Decides the first state machines.",
            "SETTLED: both on one ledger kernel.",
        ),
        (
            "dom-02",
            "In which order do the flows get built?",
            "Parallel flows before the kernel is proven is the main way to split effort.",
            "SETTLED: kernel, then checkout, then wallet.",
        ),
        (
            "dom-03",
            "Which ecosystem roles do you simulate yourself (acquirer, issuer, network, PSP), and which do you only call through an adapter?",
            "Simulating a card network is a different project from orchestrating providers.",
            "Simulate only a generic 'provider' with failure modes; model issuer/acquirer as data in provider responses.",
        ),
        (
            "dom-04",
            "Which payment methods ship in v1: cards (synthetic), UPI-style, bank transfer, wallet balance? Which are only extension points?",
            "Each method has its own state graph and failure modes.",
            "v1: card-like and wallet balance. UPI-style and bank transfer as adapters in R5.",
        ),
        (
            "dom-05",
            "Do you model 3-D Secure or OTP style authentication, or treat authentication as a provider outcome?",
            "Authentication adds the requires_action state and redirect/webhook timing.",
            "Model as provider outcome with a requires_action state; no real 3DS.",
        ),
        (
            "dom-06",
            "Do you separate authorization from capture (two-step) in v1, or auto-capture only?",
            "Two-step doubles the state space but is the core of card payment realism.",
            "Support both; auto-capture is just authorize plus immediate capture.",
        ),
        (
            "dom-07",
            "Are partial captures and multiple captures per authorization allowed?",
            "Changes how amounts are tracked per intent.",
            "Allow partial capture, forbid over-capture, defer multi-capture.",
        ),
        (
            "dom-08",
            "Are marketplaces or split payments (one payment, several payees) in scope?",
            "Splits change the journal shape and settlement.",
            "Out of scope until the ledger is proven; keep journal lines generic so it fits later.",
        ),
        (
            "dom-09",
            "Subscriptions, recurring billing, saved payment methods: in or out?",
            "Needs tokens, scheduling and mandate concepts.",
            "Out of v1. Record as deferred.",
        ),
        (
            "dom-10",
            "Which provider failure modes does the simulator need on day one?",
            "Defines the fake provider and the failure-injection suite.",
            "Timeout, duplicate webhook, late webhook, out-of-order events, wrong amount, unknown outcome.",
        ),
        (
            "dom-11",
            "Do you integrate any real sandbox (Razorpay test mode, Stripe test mode) in v1?",
            "Proves the adapter interface is not shaped to the fake. Real sandboxes may need accounts and KYC.",
            "Fake provider first; one real sandbox adapter after the kernel.",
        ),
    ],
)

cat(
    "3. Payment lifecycle and state machine",
    [
        (
            "life-01",
            "Write the entities in order: order, payment intent, attempt, provider operation. What does each one own?",
            "The current code has one Transaction row doing all four jobs.",
            "Order = what is sold. Intent = intent to collect. Attempt = one try via one provider. Operation = one call (auth, capture, refund).",
        ),
        (
            "life-02",
            "List the states of a payment intent and say what each means in one line.",
            "A state without a definition becomes a bug later.",
            "requires_payment_method, requires_action, processing, authorized, captured, failed, cancelled, plus unknown.",
        ),
        (
            "life-03",
            "Is 'unknown' (we sent a request, outcome not known) a first-class state?",
            "Most payment bugs live here.",
            "Yes. It resolves only by provider query, webhook, or manual review.",
        ),
        (
            "life-04",
            "Which transitions are forbidden, and where is that enforced: code only, or also a database constraint?",
            "App-only enforcement fails under concurrent workers.",
            "Transition table in code plus a DB check or trigger on legal from/to pairs; a state-history table.",
        ),
        (
            "life-05",
            "Which states are terminal? Can a failed payment be retried as the same intent or only as a new attempt?",
            "The current model allows FAILED to PENDING, which hides retry loops.",
            "Intent stays open; each retry is a new attempt row.",
        ),
        (
            "life-06",
            "How long can an intent sit pending or requires_action before it expires, and who expires it?",
            "Needs a worker and a clock rule, and affects authorization holds.",
            "Intent expires by sweeper job; attempts time out sooner.",
        ),
        (
            "life-07",
            "What is the refund model: full, partial, multiple partials? What caps total refunds?",
            "Over-refund is a money bug.",
            "Multiple partials allowed; invariant refunded <= captured, checked in the same transaction.",
        ),
        (
            "life-08",
            "Void versus refund versus reversal: which words do you use and when?",
            "Mixing them confuses both code and docs.",
            "Void = cancel an uncaptured auth. Refund = return captured money. Reversal = ledger correction entry.",
        ),
        (
            "life-09",
            "Do you adopt an explicit state-machine library, or a plain transition dict?",
            "A dependency should earn its place.",
            "Plain dict plus tests; revisit only if transitions exceed what one screen can show.",
        ),
    ],
)

cat(
    "4. Ledger, money and accounts",
    [
        (
            "led-01",
            "Are balances derived from journal entries only, or also stored in a mutable column?",
            "A stored balance can drift from history.",
            "Derived only, with a snapshot table updated in the same transaction and checked by reconciliation.",
        ),
        (
            "led-02",
            "Currency scope: INR only, multi-currency without FX, or multi-currency with FX?",
            "Baked into every table.",
            "SETTLED: multi-currency with FX, integer minor units.",
        ),
        (
            "led-03",
            "FX rates: fixtures first, live feed, or simulated?",
            "Determinism versus realism.",
            "SETTLED: fixtures first, live feed behind an interface later.",
        ),
        (
            "led-04",
            "List the ledger accounts you expect: customer funds, merchant payable, platform fees, provider receivable, FX conversion, FX gain/loss, suspense. Which are missing?",
            "The chart of accounts is the hardest thing to change after data exists.",
            "Draft the chart on paper before any table; review it against one checkout and one refund by hand.",
        ),
        (
            "led-05",
            "What is the immutable unit: a journal (group of balanced entries) or single entries?",
            "The zero-sum rule applies per journal.",
            "Journal with 2+ entries, immutable, corrected only by reversing journals.",
        ),
        (
            "led-06",
            "Pending versus available balance: how is a hold represented?",
            "Wallet debits and authorizations both reserve money.",
            "Hold = journal entry to a holds account; release or capture moves it.",
        ),
        (
            "led-07",
            "How are fees and taxes (GST on fees) modelled?",
            "Fees complicate settlement amounts.",
            "Fee schedule as data; fee posted as its own journal lines; GST deferred but column-ready.",
        ),
        (
            "led-08",
            "Rounding rule for splits and FX conversion: who absorbs the remainder paisa?",
            "Without a rule, journals will not balance by 1 minor unit.",
            "Round half-even at one defined place; remainder goes to a named rounding account.",
        ),
        (
            "led-09",
            "Concurrency on balances: row lock, optimistic version, or serializable?",
            "Decides throughput and complexity.",
            "Row lock on the account row plus a check constraint; prove it with concurrent-debit tests.",
        ),
        (
            "led-10",
            "Which invariants must hold forever, stated as testable sentences?",
            "These become property tests and release gates.",
            "Every journal sums to zero per currency; no negative customer balance; refunded <= captured; no entry modified or deleted.",
        ),
        (
            "led-11",
            "What happens when the provider took the money but our commit failed?",
            "The central payments failure case.",
            "Intent stays unknown; reconciliation or provider query posts the missing journal; never silently dropped.",
        ),
    ],
)

cat(
    "5. API and integrations",
    [
        (
            "api-01",
            "Idempotency scope: every mutating endpoint, or payment creation only?",
            "Retried refunds and captures are the classic double-money bug.",
            "Every mutating endpoint, per-merchant key, stored request hash, same key different body gives 422.",
        ),
        (
            "api-02",
            "How long do idempotency keys live, and what is returned for a request still in flight?",
            "In-flight retries are where duplicates sneak in.",
            "24h to 7d; in-flight returns 409 with retry-after.",
        ),
        (
            "api-03",
            "API style: REST with resource IDs, or something RPC-like? Naming convention and ID format?",
            "IDs are forever.",
            "REST, prefixed opaque IDs (pay_, ord_, ref_).",
        ),
        (
            "api-04",
            "API versioning: URL (/v1), header, or date-based?",
            "Decides how breaking changes ship.",
            "URL /v1 now; revisit if you get external users.",
        ),
        (
            "api-05",
            "Error contract: what fields does every error carry?",
            "Developers judge an API by its errors.",
            "type, code, message, param, request_id; stable machine codes.",
        ),
        (
            "api-06",
            "Provider adapter interface: which methods, and does it expose provider quirks?",
            "A leaky interface couples the app to one provider.",
            "authorize, capture, refund, void, query, parse_webhook; quirks hidden inside the adapter.",
        ),
        (
            "api-07",
            "Outbound webhooks: signing scheme, retry schedule, replay protection, ordering guarantee?",
            "Merchants depend on these behaving.",
            "HMAC with timestamp, exponential retry up to 3 days, at-least-once, no ordering guarantee but sequence number included.",
        ),
        (
            "api-08",
            "Inbound webhooks: dedupe key, signature check, handling of unknown events?",
            "Replays and forgeries arrive here.",
            "Inbox table with unique provider event id; verify before parse; unknown events stored, not dropped.",
        ),
        (
            "api-09",
            "Rate limits: per merchant, per key, per IP? Where does state live?",
            "In-process limits break with more than one worker.",
            "Per key in Valkey, later; in-process for the demo with a ponytail comment.",
        ),
        (
            "api-10",
            "Is there a hosted OpenAPI doc, and is it generated from code or written first?",
            "Flask has no native OpenAPI; this is the main FastAPI argument.",
            "Keep Flask, generate spec with a small library or write by hand; revisit if painful.",
        ),
        (
            "api-11",
            "Framework: keep Flask or move to FastAPI?",
            "Switching later costs a rewrite.",
            "Keep Flask 3 for now.",
        ),
    ],
)

cat(
    "6. Database and consistency",
    [
        (
            "db-01",
            "Where is strong consistency mandatory and where is eventual fine?",
            "This one answer prevents both over- and under-engineering.",
            "Strong: ledger, state changes, idempotency. Eventual: webhooks out, notifications, analytics.",
        ),
        (
            "db-02",
            "Outbox: Postgres table plus polling worker, or a broker?",
            "A broker adds an operational system.",
            "Postgres outbox; list the conditions that would force a broker.",
        ),
        (
            "db-03",
            "Isolation level for money transactions: read committed with locks, repeatable read, or serializable?",
            "Wrong choice gives write skew or throughput collapse.",
            "Read committed plus explicit row locks and constraints; serializable only for specific invariants.",
        ),
        (
            "db-04",
            "Migrations: Alembic from day one? Who may run them in what environments?",
            "The repo creates tables with create_all today.",
            "Alembic now; create_all only in tests.",
        ),
        (
            "db-05",
            "Primary keys: UUID v4, UUID v7, ULID, or bigint plus public ID?",
            "Affects index locality and leaking counts.",
            "Bigint internal key plus prefixed public id, or UUIDv7; decide once.",
        ),
        (
            "db-06",
            "Do you use database constraints as a second line of defence (checks, exclusion, deferrable constraints)?",
            "App bugs happen; constraints stop them reaching data.",
            "Yes: amount > 0, legal currency, unique idempotency, unique provider event.",
        ),
        (
            "db-07",
            "Soft delete, hard delete, or never delete for financial records?",
            "Audit demands history.",
            "Never delete financial rows; PII handled by redaction, not deletion of the ledger.",
        ),
        (
            "db-08",
            "Test on SQLite, Postgres, or both?",
            "CI runs both today. SQLite hides locking and isolation bugs.",
            "Postgres for anything about money; SQLite only for trivial unit tests, then drop it.",
        ),
        (
            "db-09",
            "Backup and restore: what is the recovery target and how will you prove a restore works?",
            "An untested backup is not a backup.",
            "Scripted pg_dump restore test in CI or a runbook with evidence.",
        ),
        (
            "db-10",
            "Multi-tenancy: row-level merchant_id on every table, schema per tenant, or single tenant?",
            "Retrofitting tenancy is painful.",
            "merchant_id on every row, enforced in a query layer, tested for cross-tenant leaks.",
        ),
    ],
)

cat(
    "7. Failure and resilience",
    [
        (
            "fail-01",
            "The same payment request is submitted twice at the same instant. What exactly happens?",
            "Tests race conditions.",
            "One wins on the unique key; the other gets the same stored response.",
        ),
        (
            "fail-02",
            "The provider processes the charge, but our app never receives the response. What happens and how is it detected?",
            "The defining payment failure.",
            "Unknown state; timeout triggers a status query; sweeper keeps checking; reconciliation is the backstop.",
        ),
        (
            "fail-03",
            "A webhook arrives before the synchronous response. Which one wins?",
            "Ordering between channels is not guaranteed.",
            "Both write through the same state machine; the later legal transition applies, illegal ones are logged.",
        ),
        (
            "fail-04",
            "The same webhook arrives five times. Two workers pick up the same event. What stops double effects?",
            "At-least-once delivery means this will happen.",
            "Inbox unique constraint plus row-level claim (SKIP LOCKED).",
        ),
        (
            "fail-05",
            "The process crashes after the provider call but before the DB commit. How do we recover?",
            "Provider calls cannot be inside a DB transaction.",
            "Write the operation row as 'sent' before calling; on restart, sweep 'sent' operations and query the provider.",
        ),
        (
            "fail-06",
            "The database commit succeeds but the API response is lost. What does the client do?",
            "This is exactly what idempotency keys are for.",
            "Client retries with the same key and receives the stored result.",
        ),
        (
            "fail-07",
            "Two refunds for the same payment arrive concurrently and together exceed the captured amount.",
            "Classic over-refund race.",
            "Lock the payment row or use a conditional update; prove with a concurrency test.",
        ),
        (
            "fail-08",
            "A provider is down for two hours. What does the merchant see, and what does the system do?",
            "Defines degraded-mode behaviour.",
            "Fast failure with a clear error; circuit breaker; no hidden auto-switch of provider unless explicitly configured.",
        ),
        (
            "fail-09",
            "Do you build chaos or fault injection into the test suite, and how?",
            "Claims of resilience need evidence.",
            "Failure-injection hooks in the fake provider and a kill-the-worker test; saved reports.",
        ),
        (
            "fail-10",
            "What is your definition of 'financially correct' after a failure, in one sentence?",
            "Tests need a pass/fail line.",
            "Journals balance, no money created or lost, every intent in a legal state, every unknown eventually resolved or flagged.",
        ),
    ],
)

cat(
    "8. Security and compliance",
    [
        (
            "sec-01",
            "Which actors authenticate, and how: merchant API keys, dashboard users, internal workers?",
            "Different actors need different mechanisms.",
            "API keys (hashed) for merchants; short JWT plus rotating refresh for dashboard; no unauthenticated routes except health and webhooks.",
        ),
        (
            "sec-02",
            "Password hashing: Argon2id, bcrypt, or scrypt?",
            "The code uses werkzeug's default; the plan says Argon2id.",
            "Argon2id.",
        ),
        (
            "sec-03",
            "Does any real or card-shaped data ever enter the system? PAN, CVV, expiry?",
            "Sets the compliance boundary.",
            "Never real. Synthetic test numbers only; no CVV stored ever; card data replaced by tokens at the edge.",
        ),
        (
            "sec-04",
            "Where does the compliance boundary sit: do you claim anything about PCI DSS or RBI, or only 'sandbox, out of scope'?",
            "Overclaiming compliance is worse than not claiming.",
            "Document 'not a PSP, no real money, PCI/RBI not applicable', and list what would apply if that changes.",
        ),
        (
            "sec-05",
            "Secrets: how are API keys, signing keys and DB passwords stored and rotated?",
            "The notifications code hard-codes credentials.",
            "Environment only, none in git, rotation tested for webhook secrets.",
        ),
        (
            "sec-06",
            "Threat model: which attackers matter (malicious merchant, malicious customer, compromised provider, insider)?",
            "Controls follow threats.",
            "Do a short STRIDE per component; list 10 abuse cases.",
        ),
        (
            "sec-07",
            "What happens to the unauthenticated /notifications/send_email route?",
            "Open relay with placeholder credentials.",
            "Delete it; notifications go through the outbox to a logging sink.",
        ),
        (
            "sec-08",
            "Audit log: which events, who can read, can it be tampered with?",
            "Audit is evidence.",
            "Append-only table, hash-chained rows, written in the same transaction as the change.",
        ),
        (
            "sec-09",
            "Replay and tamper protection on inbound requests and webhooks?",
            "Signatures without timestamps allow replay.",
            "Timestamped HMAC with tolerance window and nonce store.",
        ),
        (
            "sec-10",
            "Dependency and supply-chain checks: which tools, and do they block merges?",
            "Cheap and credible.",
            "pip-audit and ruff in CI, Dependabot, lockfile.",
        ),
        (
            "sec-11",
            "Which Indian rules would apply if this ever handled real money (RBI payment aggregator rules, DPDP Act, data localisation)?",
            "You must separate law from engineering preference, and verify from official sources.",
            "Research item for step 3: cite RBI, NPCI, PCI SSC, MeitY only.",
        ),
    ],
)

cat(
    "9. Fraud, risk and disputes",
    [
        (
            "risk-01",
            "Rules engine first, ML in shadow mode, or ML blocking?",
            "Explainability and false-positive cost.",
            "Rules first, ML shadow mode with a comparison report, never blocking.",
        ),
        (
            "risk-02",
            "Which risk signals exist without real customers: velocity, amount, geography, device, mismatch?",
            "You need data to train anything.",
            "Generate synthetic traffic with labelled fraud patterns; document its limits.",
        ),
        (
            "risk-03",
            "What are the outcomes of a risk decision: allow, deny, review, step-up?",
            "Review and step-up change the state machine.",
            "allow, deny, review; step-up maps to requires_action.",
        ),
        (
            "risk-04",
            "Is there a manual review queue in the dashboard?",
            "Real risk teams live here.",
            "Minimal queue: approve or reject with a reason, audited.",
        ),
        (
            "risk-05",
            "Do you model disputes and chargebacks end to end: notice, evidence, representment, outcome?",
            "Chargebacks move money after settlement.",
            "Model chargeback as ledger journals plus a dispute state machine; evidence upload deferred.",
        ),
        (
            "risk-06",
            "How do you measure the risk model: precision, recall, cost per false positive?",
            "A model without a cost model proves nothing.",
            "Report precision, recall and a stated cost matrix, on synthetic data labelled as such.",
        ),
        (
            "risk-07",
            "Merchant-side risk: refund abuse, merchant limits, onboarding checks?",
            "Platforms lose money through merchants too.",
            "Per-merchant limits and refund ratio alerts; no KYC beyond a flag.",
        ),
    ],
)

cat(
    "10. Settlement and reconciliation",
    [
        (
            "rec-01",
            "Do you simulate settlement (provider paying out to merchant) in v1?",
            "Without it the ledger never closes the loop.",
            "Yes: daily simulated settlement file per provider.",
        ),
        (
            "rec-02",
            "What does a settlement file contain, and who generates it: the fake provider?",
            "Defines the input to reconciliation.",
            "Fake provider emits CSV with provider ref, amount, fee, currency, status.",
        ),
        (
            "rec-03",
            "Three-way reconciliation: internal ledger, provider report, bank statement. How many do you do?",
            "Each source adds a failure class.",
            "Two-way (ledger vs provider) in v1; bank statement as a later generated file.",
        ),
        (
            "rec-04",
            "What categories of mismatch exist, and what does each one do?",
            "Reconciliation without an exception workflow is a report.",
            "Missing internal, missing external, amount mismatch, status mismatch, duplicate; each opens an exception with a suggested adjustment journal.",
        ),
        (
            "rec-05",
            "Who may post an adjustment, and what proof do they attach?",
            "Adjustments are where fraud and errors hide.",
            "Dashboard action with reason, two-person rule optional, always a reversing journal.",
        ),
        (
            "rec-06",
            "Fee model and timing: when are fees charged, what is the settlement delay (T+1, T+2)?",
            "Sets expected cash positions.",
            "Configurable per provider; default T+1.",
        ),
        (
            "rec-07",
            "What schedule does reconciliation run on, and what happens when it fails halfway?",
            "Reconciliation must be rerunnable.",
            "Idempotent job per provider per day.",
        ),
    ],
)

cat(
    "11. Testing and quality",
    [
        (
            "test-01",
            "How do you prove 'the ledger balances' beyond a unit test?",
            "Passing tests are not correctness.",
            "Property tests with Hypothesis on random operation sequences; assert the invariants after each.",
        ),
        (
            "test-02",
            "Concurrency tests: how many parallel actors, against real Postgres?",
            "SQLite will not catch locking bugs.",
            "Threads or processes against Postgres in CI, N=50 concurrent debits.",
        ),
        (
            "test-03",
            "Do you run mutation or fault tests on the state machine?",
            "Tests that cannot fail are worthless.",
            "Enumerate all (state, event) pairs and assert the legal and illegal sets.",
        ),
        (
            "test-04",
            "What evidence counts as 'done' for a feature: tests, a saved run report, a demo, all?",
            "AGENTS rule: saved report for every claim.",
            "A saved report under docs/reports with commands, output and commit hash.",
        ),
        (
            "test-05",
            "Which tests run in CI, and which are slower nightly suites?",
            "Fast CI keeps contribution cheap.",
            "Unit, integration, contract in CI; chaos and load nightly or manual.",
        ),
        (
            "test-06",
            "Contract tests between the app and provider adapters: how?",
            "Ensures real and fake adapters behave alike.",
            "One shared test suite run against every adapter.",
        ),
        (
            "test-07",
            "Frontend testing: do you test the dashboard, and how deep?",
            "The current React code has no tests and calls routes that do not exist.",
            "A few Playwright flows against the real API; no component snapshot tests.",
        ),
        (
            "test-08",
            "Load testing: what tool and what target number?",
            "A number without a target is decoration.",
            "Locust, target stated from the scale answer, report published.",
        ),
        (
            "test-09",
            "What coverage figure, if any, do you require?",
            "Coverage can mislead.",
            "No global percent; require 100% of transition pairs and of money functions.",
        ),
    ],
)

cat(
    "12. Scale and performance",
    [
        (
            "scale-01",
            "What load are you actually designing for: transactions per second, merchants, total rows?",
            "Realistic numbers prevent premature distributed systems.",
            "Design for ~50 TPS on one Postgres; document the path beyond.",
        ),
        (
            "scale-02",
            "Which tables become hot: account balance rows, idempotency keys, outbox?",
            "Hot rows serialize writers.",
            "Identify the platform fee account as hottest; plan sharded sub-accounts later.",
        ),
        (
            "scale-03",
            "Latency budget per API call?",
            "Needed to judge provider-in-path designs.",
            "p95 under 300 ms excluding provider time.",
        ),
        (
            "scale-04",
            "What would make you move from a modular monolith to separate services?",
            "Avoids resume-driven architecture.",
            "Written triggers: separate team, separate scaling profile, separate compliance boundary.",
        ),
        (
            "scale-05",
            "Caching: where, if anywhere?",
            "Caching money data is risky.",
            "None on money paths; cache only static config and FX rates with explicit timestamps.",
        ),
        (
            "scale-06",
            "Data retention and growth: how big after one year at your target?",
            "Informs partitioning.",
            "Estimate rows per payment; partition journals by month only if needed.",
        ),
    ],
)

cat(
    "13. Infrastructure, DevOps and cost",
    [
        (
            "ops-01",
            "Demo deployment: Docker Compose locally, a free-tier host, or both?",
            "A live link is valuable for a portfolio.",
            "Compose locally plus one free-tier host; check limits and card requirement first.",
        ),
        (
            "ops-02",
            "For each external service you consider, is it free forever, free trial, or free with a card on file?",
            "The zero-cost constraint dies quietly otherwise.",
            "Keep a service table with limit, card needed, and exit plan.",
        ),
        (
            "ops-03",
            "Observability: logs, metrics, traces. Which open-source tools, and what must you be able to answer?",
            "Dashboards without questions are decoration.",
            "Structured JSON logs and request IDs first; Prometheus metrics next; traces only if needed.",
        ),
        (
            "ops-04",
            "CI: what must pass to merge, and who may merge?",
            "Auto mode cannot merge for you.",
            "lint, tests on Postgres, migration check, secret scan.",
        ),
        (
            "ops-05",
            "Environments: local, CI, demo. How are they separated and configured?",
            "Prevents test data in the demo.",
            "12-factor env config, separate DBs.",
        ),
        (
            "ops-06",
            "Health checks, readiness, graceful shutdown of workers: required?",
            "Crash-safety depends on it.",
            "Yes: workers finish or release claims on SIGTERM.",
        ),
        (
            "ops-07",
            "Disaster recovery for a demo: do you write a runbook?",
            "Part of 'professional'.",
            "One page runbook, exercised once.",
        ),
    ],
)

cat(
    "14. Frontend and product experience",
    [
        (
            "ux-01",
            "What does a merchant do in the dashboard on day one?",
            "Defines the minimum screens.",
            "See payments, open one, see its timeline and ledger entries, refund it.",
        ),
        (
            "ux-02",
            "Is there a customer-facing checkout page, or only the API?",
            "A checkout page makes the demo tangible.",
            "A tiny hosted checkout page that drives the simulator.",
        ),
        (
            "ux-03",
            "Which screens are essential: payment detail with timeline, ledger explorer, webhook log, reconciliation view, API keys?",
            "Everything else is distraction.",
            "Payment detail with timeline and ledger entries, webhook log, reconciliation exceptions.",
        ),
        (
            "ux-04",
            "Sandbox controls: can a user choose the simulator outcome per payment?",
            "That is the teaching tool.",
            "Yes: test cards or a header selects timeout, decline, unknown.",
        ),
        (
            "ux-05",
            "Do you keep the existing React code or restart?",
            "It calls nonexistent APIs and has no tests.",
            "Restart from the real API once it exists; keep nothing by default.",
        ),
        (
            "ux-06",
            "Roles in the dashboard: admin, merchant owner, viewer?",
            "RBAC tests need roles.",
            "Three roles, enforced server-side.",
        ),
        (
            "ux-07",
            "Developer experience: docs site, SDK, Postman collection?",
            "Developers judge the product by these.",
            "OpenAPI plus curl examples plus one Python quickstart.",
        ),
    ],
)

cat(
    "15. Market and competition",
    [
        (
            "mkt-01",
            "Which existing products do you compare against: Stripe, Adyen, Razorpay, open-source ledgers (Blnk, TigerBeetle, Medusa payments, Hyperswitch)?",
            "Hyperswitch is an open-source orchestrator in the same space; you must know what it does better.",
            "Research item: compare architecture, license, features, in a saved report.",
        ),
        (
            "mkt-02",
            "Is there a commercial opportunity at all, or is this portfolio only?",
            "Do not assume monetisation.",
            "Treat as portfolio now; a market test only if a real user appears.",
        ),
        (
            "mkt-03",
            "If a user existed, who and what would they pay for?",
            "Forces the buyer hypothesis.",
            "Hypothesis: a dev team that wants a local payment simulator with chaos modes.",
        ),
        (
            "mkt-04",
            "What would make adoption hard: trust, migration, compliance?",
            "Payments is a trust business.",
            "Document honestly; this is the main reason it stays open-source and sandbox.",
        ),
        (
            "mkt-05",
            "What evidence would show real demand: stars, issues, users, an inbound request?",
            "Avoid vanity metrics.",
            "Named users who ran it, not stars.",
        ),
    ],
)

cat(
    "16. Revenue and distribution",
    [
        (
            "rev-01",
            "If monetised later, which model: SaaS, open-core, support, consulting?",
            "Choose now what to keep open.",
            "Open-core only if users appear. Not a v1 concern.",
        ),
        (
            "rev-02",
            "How does the project get seen: GitHub, technical writing, talks, DEV posts?",
            "Distribution is part of a portfolio.",
            "Write 3 technical posts from real evidence reports.",
        ),
        (
            "rev-03",
            "What is the cost of your time and what is your cash runway for this?",
            "Anything past a hobby needs a number.",
            "Declare it a time-boxed project with a review date.",
        ),
        (
            "rev-04",
            "Funding: any plan or desire?",
            "Changes everything about scope.",
            "None; revisit only after validation.",
        ),
    ],
)

cat(
    "17. Open source and credibility",
    [
        (
            "oss-01",
            "Open source from day one? Which licence?",
            "Licence is hard to change later.",
            "Apache-2.0 or MIT; decide once.",
        ),
        (
            "oss-02",
            "What do CONTRIBUTING, SECURITY and CODE_OF_CONDUCT contain?",
            "Signals a maintained project.",
            "Short versions with a real security contact.",
        ),
        (
            "oss-03",
            "How do you show engineering quality: ADRs, benchmark reports, invariants dashboard?",
            "Evidence beats claims.",
            "ADR folder, docs/reports, a public invariants page.",
        ),
        (
            "oss-04",
            "Release process: semver, changelog, tags?",
            "A release is a promise.",
            "Tag per release milestone R0 to R7 with notes.",
        ),
        (
            "oss-05",
            "Issue and PR hygiene: templates, labels, review rules?",
            "You already use an issue per task.",
            "Keep the issue-per-task rule; PR template with proof section.",
        ),
        (
            "oss-06",
            "Do you disclose AI assistance in this repo?",
            "Policy decision with trust consequences.",
            "Your call; keep it consistent across README and commits.",
        ),
    ],
)

cat(
    "18. Founder decision-making",
    [
        (
            "fnd-01",
            "Tell me about a project where you changed scope mid-way. What triggered it and what did it cost?",
            "Pattern evidence beats self-description.",
            "Be specific: dates, what was dropped.",
        ),
        (
            "fnd-02",
            "When two valid designs exist, how do you choose? Speed, elegance, learning value, risk?",
            "Reveals your default bias.",
            "Name your tiebreaker and write it in the operating principles.",
        ),
        (
            "fnd-03",
            "How much technical debt will you accept, and what marks it as acceptable?",
            "Debt without a ledger is just mess.",
            "Use ponytail comments with the ceiling named; review them per release.",
        ),
        (
            "fnd-04",
            "When a planned feature takes twice its estimate, what do you do?",
            "The 'lost months' problem.",
            "Stop, cut scope or kill; do not extend silently.",
        ),
        (
            "fnd-05",
            "Do you tend to chase interesting problems over important ones? Give an example from this repo.",
            "A hard-money project has endless interesting detours.",
            "Add a rule: every detour needs an issue and a reason it blocks the MVP.",
        ),
        (
            "fnd-06",
            "What evidence would change your mind about the architecture?",
            "Beliefs without update conditions are dogma.",
            "Failing invariant tests, a measured bottleneck, or a user request.",
        ),
        (
            "fnd-07",
            "How do you separate research from implementation in time?",
            "Mixing them causes sprawl.",
            "Research is time-boxed, produces a saved report, then implementation starts.",
        ),
        (
            "fnd-08",
            "What does 'stop building and start validating' look like for you here?",
            "Without a trigger you never validate.",
            "After R4: show it to 5 engineers, collect written feedback.",
        ),
        (
            "fnd-09",
            "How should I disagree with you: bluntly in line, or with a written challenge you can sleep on?",
            "Communication preference.",
            "Blunt, brief, with evidence.",
        ),
    ],
)

cat(
    "19. Scope control and delivery",
    [
        (
            "scope-01",
            "What is the MVP in one paragraph, and what is the first demo you would show someone?",
            "Anchor for every scope argument.",
            "Create order, pay with simulated provider, see ledger balance, refund, break the provider, still balanced.",
        ),
        (
            "scope-02",
            "List non-goals explicitly: real money, real cards, KYC, tax, lending, crypto.",
            "Non-goals prevent scope creep.",
            "Write them in the charter; crypto is removed from the payment method enum.",
        ),
        (
            "scope-03",
            "What is the release gate for each of R0 to R7: which test or report must exist?",
            "Without gates, 'done' is a feeling.",
            "One saved report per release, checked into docs/reports.",
        ),
        (
            "scope-04",
            "Kill criteria: at what point do you cut a release or the project?",
            "Predeclared exits beat sunk cost.",
            "Any release that doubles its estimate is re-planned or cut.",
        ),
        (
            "scope-05",
            "Which roadmap issues (#37 to #116) do you want removed, merged or reordered after this discovery?",
            "The roadmap predates discovery.",
            "I propose a diff after your answers; no issue changes without your yes.",
        ),
        (
            "scope-06",
            "How many things may be in progress at once?",
            "Parallel work is where months vanish.",
            "One release in progress, one issue per task.",
        ),
    ],
)


def build():
    out = []
    for name, rows in C.items():
        for qid, q, why, rec in rows:
            out.append({"id": qid, "cat": name, "q": q, "why": why, "rec": rec})
    ids = [x["id"] for x in out]
    if len(ids) != len(set(ids)):
        raise ValueError("duplicate id")
    return out


if __name__ == "__main__":
    d = os.path.dirname(os.path.abspath(__file__))
    qs = build()
    with open(os.path.join(d, "questions.json"), "w") as f:
        json.dump(qs, f, ensure_ascii=False, indent=1)
    print(len(qs), "questions in", len(C), "categories")

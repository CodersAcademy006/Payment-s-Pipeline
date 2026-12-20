# Implementation reality map

Date: 2026-12-20. Commit: main at 51ef548 (after PR #119). Issue: #120.
Method: read every file; register, login and payment were also run against an in-memory app. Notifications, frontend and the state machine were read only, not run.
Read under `src/`, `tests/` and the frontend API calls. Tests were last run green on CI for PR #119 (7 passed), which says nothing about the items below.

Tags: VERIFIED (works, test could fail), TESTED-THIN (test exists, weak), PARTIAL, MOCKED, PLANNED, BROKEN (code path fails or is unsafe), UNKNOWN.

## Backend

| Feature | Tag | Evidence |
|---|---|---|
| App factory, refuses start without SECRET_KEY | VERIFIED | `app.py`; `test_app_refuses_to_start_without_secret_key` |
| Blueprint registration, table creation | TESTED-THIN | `test_blueprints_registered`, `test_all_tables_created` only check names exist |
| Password hashing on User | VERIFIED | `identity/models.py` set_password (12 char min, werkzeug hash); `test_password_is_hashed_not_stored` |
| POST /auth/register | PARTIAL (run: 201) | Constructs `User(password=...)` correctly; no validation, no duplicate handling (500 on repeat email), no test |
| POST /auth/login | BROKEN (run: 500) | Filters `User.query.filter_by(email, password=...)`; the column is `password_hash`. Never returns a token or session. No test |
| 2FA, KYC, roles on User model | PARTIAL | Model methods exist; no endpoint calls them; no test |
| POST /payment/process | BROKEN (run: 500) | Creates `Transaction(amount, user_id, status="Success")`. The state validator rejects it first ("Invalid status transition from None to Success"); required columns `currency`, `payment_method_type`, `payment_method_details`, `transaction_type` are also missing. No auth, no idempotency, no provider call. No test |
| Transaction state machine | TESTED-THIN | `@validates("status")` table exists; no test exercises it. It cannot see the initial assignment and `FAILED -> PENDING` allows silent retry loops |
| Money representation | PARTIAL | `Numeric(20,4)` plus `CurrencyCode` enum of USD, EUR, GBP, JPY. Decision is BIGINT minor units with INR; current model contradicts it |
| Authorize, capture, refund, chargeback as records | PARTIAL | `TransactionType` enum and `request_refund`, `add_chargeback` helpers on one table; no separate intent/attempt/operation records |
| Idempotency helpers | VERIFIED (unit only) | `payments/service.py`; two tests with a real DB. Not wired to any endpoint, and not atomic with the payment write |
| Idempotency column on Transaction | PARTIAL | Unique index exists; nothing sets it |
| Rate limiter | TESTED-THIN | In-process only; not wired to any endpoint |
| Audit log model | PARTIAL | `core/audit.py` 194 lines; no test; nothing writes to it from endpoints |
| Double-entry ledger | PLANNED | `ledger/` is a docstring stub |
| Providers, risk, reconciliation, workers, outbox | PLANNED | Docstring stubs only |
| POST /notifications/send_email | BROKEN | Open unauthenticated relay; hardcoded placeholder SMTP credentials to smtp.gmail.com; no test |
| Webhooks in or out | PLANNED | Does not exist |
| Alembic migrations | PLANNED | `migrations/` has only a README; schema comes from `db.create_all()` |
| Auth on any payment route | PLANNED | No token check anywhere |

## Frontend

| Feature | Tag | Evidence |
|---|---|---|
| Dashboard, AdminPanel, Login, Register components | MOCKED | 1085 lines of React; they call `/api/dashboard/*` and `/api/admin/*`, which do not exist in the backend |
| Redux transactions slice | UNKNOWN | Not exercised; no frontend tests, no run attempted |

## Mismatches between claims and behaviour
1. The Transaction docstring claims idempotency, audit logging and retry handling; none is reachable from an API route.
2. 7 green tests cover the factory, password hashing and idempotency helpers; none covers a payment, a login or a state transition.
3. The only payment endpoint cannot succeed, so no payment lifecycle exists today.
4. The frontend targets an API that has never existed.

## Consequence for the plan
The ledger kernel starts from zero. Reusable parts: app factory, password hashing, idempotency helper (to be made atomic with the write). Everything else gets rebuilt under R0 to R3 in the roadmap, so discovery decisions have no sunk cost to protect.

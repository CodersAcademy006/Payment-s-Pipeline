# Architecture overview

A payment orchestration and ledger platform, simulator only: sandbox providers, no real money. It
sits between a merchant and one or more payment providers, and its job is to stay correct when
requests are retried, providers answer late, webhooks arrive twice and workers crash.

## The one idea

Money state lives in Postgres and moves only through one transaction per change. That transaction
writes the row change, the ledger entries, an audit row and an outbox row together, or none of them.
Everything else (providers, webhooks, risk, notifications) is built around that rule.

## Request path

```
merchant -> API (auth, tenant, idempotency key)
         -> payments service (intent, attempt, state machine)
         -> risk (rules, later shadow ML)
         -> provider adapter (fake, then sandbox)   <- never inside a DB transaction
provider -> webhook inbox (verify, dedupe) -> state change + ledger + audit + outbox
outbox   -> worker -> merchant webhook, receipt
provider statement -> reconciliation -> exception queue
```

## Core records

| Record             | Role                                                                    |
| ------------------ | ----------------------------------------------------------------------- |
| order              | What the merchant is selling.                                           |
| payment intent     | The goal: collect this amount.                                          |
| payment attempt    | One try on one method. An intent can have many.                         |
| provider operation | One call to a provider. Outcome can be `unknown`, resolved by querying. |
| ledger journal     | Append-only double entry. Balances are derived. Zero sum per currency.  |
| outbox / inbox     | Reliable events out, deduplicated events in.                            |
| audit log          | Append-only, written in the same transaction as the change.             |

## Layout

```
src/pipeline/
  app.py wsgi.py config.py     Flask app factory, entry point, env config
  api/v1/                      HTTP layer only: parse, authorize, call a service, serialize
  core/                        shared plumbing: db session, audit, idempotency, (later) money, logging
  identity/                    merchants, users, API keys, RBAC            (R1, R2)
  payments/                    intents, attempts, state machines, service  (R3)
  ledger/                      double-entry journals and balances          (R3)
  providers/                   adapter interface, fake provider, sandbox   (R4)
  risk/                        rules, decision log, review queue, ML       (R5)
  reconciliation/              statement matching, exceptions, settlement  (R4, R6)
  notifications/               receipts and merchant webhooks              (R4)
  workers/                     outbox, inbox, resolver, schedulers         (R3 to R6)
migrations/                    Alembic revisions
tests/                         unit, integration, contract, concurrency, e2e
web/dashboard/                 merchant and operator UI
infra/                         Docker, Compose
ops/                           runbooks, SLOs, load tests, restore drills
docs/                          architecture, research, reports
```

Dependency direction: `api -> domain packages -> core`. Domain packages talk to each other through
service functions and events, not through each other's tables. Providers are reached only through
the adapter interface.

## Stack and why

| Layer       | Choice                            | Why                                                                                   | Rejected                                          |
| ----------- | --------------------------------- | ------------------------------------------------------------------------------------- | ------------------------------------------------- |
| Language    | Python 3.12                       | Already in repo, strong typing tools, same language for API, workers and ML           | Go or Java: faster, but a rewrite for no gain yet |
| API         | Flask 3                           | Already boots and passes tests. The hard part is the domain, not the framework        | FastAPI: revisit if OpenAPI generation hurts      |
| ORM         | SQLAlchemy 2                      | Explicit transactions and row locks, which the money path needs                       | Raw SQL everywhere: slower to write, no gain      |
| Database    | PostgreSQL 16                     | ACID, CHECK and deferred constraints, row locking, `SKIP LOCKED` for queues, JSONB    | MongoDB: weak multi-row invariants                |
| Migrations  | Alembic                           | Standard with SQLAlchemy, reviewable SQL                                              | `create_all`: no history, unsafe                  |
| Queue       | Postgres outbox, no broker        | Same transaction as the state change. A broker adds a failure mode before we need one | Kafka, RabbitMQ: later, behind the outbox         |
| Cache/limit | Valkey (BSD)                      | Rate limits and short TTLs only. Never a source of truth                              | Redis: licence change                             |
| Passwords   | Argon2id                          | Current OWASP recommendation                                                          | scrypt or bcrypt: acceptable, older               |
| Sessions    | Short JWT + rotating refresh      | Short exposure window, revocable                                                      | Long-lived tokens                                 |
| ML          | scikit-learn, XGBoost             | Free, standard for tabular fraud scoring. Runs in shadow mode first                   | Deep learning: no data to justify it              |
| Tests       | pytest, hypothesis, real Postgres | Property tests for ledger sums, races tested on the real database                     | Mocked DB for money paths                         |
| CI          | GitHub Actions                    | Lint, format, tests on SQLite and Postgres                                            | -                                                 |
| Packaging   | Docker Compose                    | One command brings up api, worker, Postgres, Valkey                                   | Kubernetes: no need at this size                  |
| Frontend    | React dashboard                   | Already present; operator and merchant views                                          | -                                                 |

## Why a modular monolith

One deployable, strict package boundaries. Money correctness needs one database transaction across
payment, ledger, audit and outbox. Splitting into services now would turn that transaction into a
distributed one. Packages are cut along the lines where services would split later.

## Build order

R0 Containment, R1 Foundation, R2 Security, R3 Payment domain and ledger, R4 Providers, R5 Risk and
ML, R6 Operations and evidence, R7 Expansion. Detail and issue numbers: [ROADMAP.md](../../ROADMAP.md).
Design rules and limits: [PLAN.md](../../PLAN.md). Evidence: [docs/research](../research).

## What this is not

A simulator. Not a payment aggregator, PSP, TPAP, bank or NPCI participant. No certification claimed.

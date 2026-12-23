# Decision register

One file per decision, numbered. Status is `Accepted` (settled by the owner), `Proposed` (my
recommendation, waiting for the owner's answer in the discovery console), or `Superseded`.
Accepted decisions are only changed by a new ADR. Tracking issue: #120.

| ADR                                 | Decision                                             | Status   | Console id |
| ----------------------------------- | ---------------------------------------------------- | -------- | ---------- |
| [0001](0001-sandbox-only.md)        | Sandbox only, zero cost, portfolio and learning      | Accepted | -          |
| [0002](0002-one-ledger-kernel.md)   | Merchant checkout and wallet share one ledger kernel | Accepted | -          |
| [0003](0003-money-and-fx.md)        | Integer minor units, per-row currency, fixture FX    | Accepted | -          |
| [0004](0004-plan-design-rules.md)   | Design rules from PLAN.md                            | Accepted | -          |
| [0005](0005-balances-derived.md)    | Derived balances plus snapshot table                 | Proposed | led-01     |
| [0006](0006-concurrency-control.md) | Row lock plus check constraint                       | Proposed | db-01      |
| [0007](0007-idempotency.md)         | Per-merchant key plus request hash, 422 on mismatch  | Proposed | api-01     |
| [0008](0008-provider-strategy.md)   | Fake provider first, then one sandbox adapter        | Proposed | api-06     |
| [0009](0009-outbox-worker.md)       | Postgres outbox with polling worker, no broker       | Proposed | db-02      |
| [0010](0010-auth-model.md)          | Hashed API keys plus JWT with rotating refresh       | Proposed | sec-01     |
| [0011](0011-risk-approach.md)       | Rules first, ML in shadow mode                       | Proposed | risk-01    |
| [0012](0012-deploy-target.md)       | Docker Compose plus free tier                        | Proposed | ops-01     |
| [0013](0013-framework.md)           | Keep Flask                                           | Proposed | api-11     |

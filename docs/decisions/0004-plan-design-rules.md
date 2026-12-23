# ADR 0004: Design rules from PLAN.md

Status: Accepted

## Context

PLAN.md and ROADMAP.md merged in PR #117 and #119.

## Decision

Adopt the design rules in PLAN.md as binding: ledger is source of truth, separate order, intent, attempt and provider operation, unknown as a first-class state, one DB transaction per state change, gateway behind an interface with no DB transaction across a network call, no card data, merchant_id on every tenant row, text plus CHECK instead of Postgres enums.

## Consequences

Changes to these rules need a new ADR.

# ADR 0007: Idempotency per merchant with request hash

Status: Proposed

## Context

Console question api-01 is unanswered. Current helper leaks responses across users (design review 2026-12-17).

## Decision

Every mutating endpoint takes an idempotency key scoped by merchant. A request hash is stored. Same key with a different body returns 422. Expired keys are not served.

## Consequences

Replaces the current helper in src/pipeline/core/idempotency.py (#62).

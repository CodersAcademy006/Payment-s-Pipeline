# ADR 0009: Postgres outbox with polling worker

Status: Proposed

## Context

Console question db-02 is unanswered.

## Decision

Events are rows written in the same transaction as the state change. A polling worker delivers them at least once. No message broker.

## Consequences

Consumers must be idempotent. A broker can replace the poller later.

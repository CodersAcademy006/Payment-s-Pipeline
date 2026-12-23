# ADR 0006: Row lock plus check constraint

Status: Proposed

## Context

Console question db-01 is unanswered.

## Decision

Post a journal inside one transaction that locks the affected account rows in a fixed order, with a check constraint on non-negative balance where required.

## Consequences

Deadlocks are avoided by lock order. Throughput on hot accounts is limited.

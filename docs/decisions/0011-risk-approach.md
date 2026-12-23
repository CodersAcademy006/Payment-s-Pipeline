# ADR 0011: Rules first, ML in shadow mode

Status: Proposed

## Context

Console question risk-01 is unanswered.

## Decision

Deterministic rules decide. An ML scorer runs in shadow mode with a latency budget and rule fallback.

## Consequences

No ML result affects money until the shadow report is reviewed.

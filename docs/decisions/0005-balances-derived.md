# ADR 0005: Derived balances plus snapshot table

Status: Proposed

## Context

Console question led-01 is unanswered.

## Decision

Balances are derived from append-only entries. A snapshot table caches balances per account and currency for speed and is rebuildable.

## Consequences

Snapshot drift is detectable by recomputation. Hot accounts need batching later (#113).

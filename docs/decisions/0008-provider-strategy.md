# ADR 0008: Fake provider first, then one sandbox adapter

Status: Proposed

## Context

Console question api-06 is unanswered. Razorpay UPI Intent and QR are Live-mode only.

## Decision

Build a deterministic fake provider with fault injection, then one vendor sandbox adapter behind the same interface. Add no further provider until the boundary holds.

## Consequences

Sandbox choice (Razorpay or Cashfree) is decided at #76.

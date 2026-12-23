# ADR 0010: Hashed API keys plus JWT with rotating refresh

Status: Proposed

## Context

Console question sec-01 is unanswered.

## Decision

Merchants use prefixed, hashed, scoped API keys. Dashboard users use short-lived JWT with a rotating refresh token in an httpOnly cookie. merchant_id is on every tenant row. Passwords follow NIST 800-63B-4 final.

## Consequences

Covers #48, #51, #52.

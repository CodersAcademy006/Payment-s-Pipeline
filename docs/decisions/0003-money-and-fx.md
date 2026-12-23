# ADR 0003: Integer minor units, per-row currency, fixture FX

Status: Accepted

## Context

Multi-currency with FX was chosen on 2026-12-20. NUMERIC is exact, so the choice is about a clear contract.

## Decision

Amounts are BIGINT minor units with a currency column per row. Zero sum is enforced per currency. FX uses conversion accounts and a rate snapshot pinned per conversion. Rates are never priced inside a DB transaction. Rates come from a versioned fixture table first, a live feed later behind the same interface. Random walk is a test generator only.

## Consequences

Rounding rules must be written down (#63). Exponent comes from ISO 4217.

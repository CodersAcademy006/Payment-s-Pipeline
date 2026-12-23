# ADR 0001: Sandbox only, zero cost, portfolio and learning

Status: Accepted

## Context

Grilling session 2026-12-20. A real payment aggregator needs RBI authorisation and Rs 15 crore net worth (see docs/discovery/sources.md).

## Decision

The project is a simulator. Test and sandbox modes only, no real money, total cost zero. It must not claim to be a PA, PSP, TPAP or NPCI participant.

## Consequences

Live credentials and non-sandbox hosts are rejected at startup (#38). Every provider is a fake or a vendor sandbox.

# ADR 0002: One ledger kernel for merchant checkout and wallet

Status: Accepted

## Context

Owner wants both merchant checkout and wallet or P2P flows (2026-12-20).

## Decision

Build the ledger kernel first, then merchant checkout, then a wallet slice. Both post to the same double-entry ledger.

## Consequences

The ledger API must not assume a merchant. Wallet accounts are ordinary ledger accounts.

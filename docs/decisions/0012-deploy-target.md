# ADR 0012: Docker Compose plus free tier

Status: Proposed

## Context

Console question ops-01 is unanswered. Oracle free VM is running (130.210.102.58) and shared with ScoreOne.

## Decision

Docker Compose locally and on the free VM. No paid service.

## Consequences

Never overwrite the shared Caddyfile.

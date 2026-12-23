#!/bin/sh
# Dated snapshot of issue counts per release milestone. Run: npm run snapshot (needs gh auth and jq).
# Writes to a temp file first, so a failed refresh never erases the committed snapshot.
set -eu
tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT
gh issue list --state all --limit 500 --json number,state,milestone > "$tmp/issues.json"
# Refuse a silently truncated snapshot: the list is capped at 500.
[ "$(jq length "$tmp/issues.json")" -lt 500 ] || { echo 'hit the 500 issue cap, raise --limit' >&2; exit 1; }
jq '{generatedAt: (now | todate), releases: ([.[] | select(.milestone != null)]
      | group_by(.milestone.title)
      | map({name: .[0].milestone.title,
             open: (map(select(.state == "OPEN")) | length),
             closed: (map(select(.state == "CLOSED")) | length)})
      | sort_by(.name))}' "$tmp/issues.json" > "$tmp/roadmap.json"
[ "$(jq '.releases | length' "$tmp/roadmap.json")" -gt 0 ] || { echo 'no releases found, keeping old snapshot' >&2; exit 1; }
mv "$tmp/roadmap.json" src/data/roadmap.json

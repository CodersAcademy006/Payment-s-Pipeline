#!/bin/sh
# Dated snapshot of issue counts per release milestone. Run: npm run snapshot (needs gh auth).
gh issue list --state all --limit 500 --json number,state,milestone > /tmp/roadmap-issues.json
# Refuse a silently truncated snapshot: the list is capped at 500.
[ "$(jq length /tmp/roadmap-issues.json)" -lt 500 ] || { echo 'hit the 500 issue cap, raise --limit' >&2; exit 1; }
jq '{generatedAt: (now | todate), releases: ([.[] | select(.milestone != null)]
      | group_by(.milestone.title)
      | map({name: .[0].milestone.title,
             open: (map(select(.state == "OPEN")) | length),
             closed: (map(select(.state == "CLOSED")) | length)})
      | sort_by(.name))}' /tmp/roadmap-issues.json > src/data/roadmap.json
rm /tmp/roadmap-issues.json

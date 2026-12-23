#!/bin/sh
# Dated snapshot of issue counts per release milestone. Run: npm run snapshot (needs gh auth).
gh issue list --state all --limit 500 --json number,state,milestone \
  | jq '{generatedAt: (now | todate), releases: ([.[] | select(.milestone != null)]
      | group_by(.milestone.title)
      | map({name: .[0].milestone.title,
             open: (map(select(.state == "OPEN")) | length),
             closed: (map(select(.state == "CLOSED")) | length)})
      | sort_by(.name))}' > src/data/roadmap.json

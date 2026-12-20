# Discovery console

Local Q&A tool for the project discovery (issue #120). Not part of the app; no runtime dependency on `src/pipeline`.

- Start: `python3 tools/discovery/server.py`, open http://127.0.0.1:8771
- Questions: `questions.json`, built by `build_questions.py` (ids are stable, append only).
- Answers: `data/answers.json` (latest) and `data/history.jsonl` (every save). `data/` is gitignored; export to Markdown before committing decisions.
- Export: `/export.md`, `/export.csv`, `/export.json`. Backup: `/backup.json`. Restore: `curl -X POST --data-binary @discovery-backup.json http://127.0.0.1:8771/api/restore`.
- Tests: `pytest -o addopts="" tools/discovery`.
- Binds 127.0.0.1 only, stdlib only, no telemetry, nothing leaves the machine.
  After rebuilding, run `npx prettier --write tools/discovery` (CI checks formatting).

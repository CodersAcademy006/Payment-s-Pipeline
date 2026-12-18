# tests

| Folder         | What it proves                                                            |
| -------------- | ------------------------------------------------------------------------- |
| `unit/`        | Pure logic: money, state machines, rules. No database.                    |
| `integration/` | API plus database, on SQLite and Postgres.                                |
| `contract/`    | Every provider adapter passes the same suite (R4).                        |
| `concurrency/` | Races, retries and crashes on real Postgres (R3, issue #71).              |
| `e2e/`         | The flagship scenario: timeout, duplicate webhook, partial refund, crash. |

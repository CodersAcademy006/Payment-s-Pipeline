# migrations

Alembic revisions. The only way schema changes reach a database (R1, issue #40). Money-path
constraints (zero-sum journal, append-only audit) live in migrations, not in application code.

```
export SECRET_KEY=... DATABASE_URL=postgresql+psycopg://user:pass@host/db
alembic upgrade head
alembic revision --autogenerate -m "describe change"   # then read and edit the file
```

`tests/integration/test_migrations.py` upgrades to head, fails if models and migrations drift
(Postgres only), and downgrades to base. Unit tests still build tables with `create_all` for speed;
the drift test is what keeps that honest.

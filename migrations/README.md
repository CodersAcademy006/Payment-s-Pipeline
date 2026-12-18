# migrations

Alembic revisions. The only way schema changes reach a database (R1, issue #40). Money-path
constraints (zero-sum journal, append-only audit) live in migrations, not in application code.

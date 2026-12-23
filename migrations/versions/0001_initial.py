"""initial

Revision ID: 0001
Revises:
"""

import sqlalchemy as sa
from alembic import op

revision = "0001"
down_revision = None

# ISO 4217 minor-unit exponents (#6). Frozen here: later changes need their own migration.
CURRENCIES = [("INR", 2), ("USD", 2), ("EUR", 2), ("GBP", 2), ("JPY", 0)]


def upgrade():
    op.create_table(
        "currencies",
        sa.Column("code", sa.String(length=3), nullable=False),
        sa.Column("exponent", sa.SmallInteger(), nullable=False),
        sa.CheckConstraint("exponent BETWEEN 0 AND 4", name="ck_currencies_exponent"),
        sa.PrimaryKeyConstraint("code"),
    )
    op.bulk_insert(
        sa.table("currencies", sa.column("code"), sa.column("exponent")),
        [{"code": c, "exponent": e} for c, e in CURRENCIES],
    )
    op.create_table(
        "idempotency_keys",
        sa.Column("key", sa.String(length=64), nullable=False),
        sa.Column("user_id", sa.String(length=36), nullable=False),
        sa.Column("request_hash", sa.String(length=64), nullable=False),
        sa.Column("response", sa.JSON(), nullable=True),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("expires_at", sa.DateTime(timezone=True), nullable=False),
        sa.PrimaryKeyConstraint("key"),
    )
    op.create_table(
        "users",
        sa.Column("id", sa.UUID(), nullable=False),
        sa.Column("username", sa.String(length=50), nullable=False),
        sa.Column("email", sa.String(length=255), nullable=False),
        sa.Column("password_hash", sa.String(length=255), nullable=False),
        sa.Column("role", sa.String(length=32), nullable=False),
        sa.Column("is_kyc_verified", sa.Boolean(), nullable=False),
        sa.Column("kyc_verified_at", sa.DateTime(timezone=True), nullable=True),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("updated_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("two_factor_enabled", sa.Boolean(), nullable=False),
        sa.Column("two_factor_secret", sa.String(length=255), nullable=True),
        sa.Column("account_status", sa.String(length=32), nullable=False),
        sa.Column("metadata", sa.JSON(), nullable=True),
        sa.CheckConstraint(
            "account_status IN ('active', 'suspended', 'deleted')", name="ck_users_account_status"
        ),
        sa.CheckConstraint(
            "role IN ('customer', 'merchant', 'admin', 'support')", name="ck_users_role"
        ),
        sa.PrimaryKeyConstraint("id"),
        sa.UniqueConstraint("email"),
        sa.UniqueConstraint("username"),
    )
    op.create_index("idx_account_status", "users", ["account_status"], unique=False)
    op.create_index("idx_email", "users", ["email"], unique=False)
    op.create_table(
        "audit_logs",
        sa.Column("id", sa.String(length=36), nullable=False, comment="UUID primary key"),
        sa.Column("timestamp", sa.DateTime(timezone=True), nullable=False),
        sa.Column("user_id", sa.UUID(), nullable=False),
        sa.Column("action_type", sa.String(length=32), nullable=False),
        sa.Column(
            "entity_type",
            sa.String(length=50),
            nullable=False,
            comment="Payment, Transaction, etc.",
        ),
        sa.Column("entity_id", sa.String(length=36), nullable=False),
        sa.Column("status", sa.String(length=32), nullable=False),
        sa.Column(
            "ip_address", sa.String(length=45), nullable=True, comment="Supports IPv6 addresses"
        ),
        sa.Column("user_agent", sa.Text(), nullable=True),
        sa.Column(
            "details",
            sa.JSON(),
            nullable=True,
            comment="Structured JSON details of the audit event",
        ),
        sa.Column(
            "error_details", sa.JSON(), nullable=True, comment="Error context if operation failed"
        ),
        sa.CheckConstraint(
            "action_type IN ('create', 'update', 'delete', 'approve', 'reject', 'process', 'complete', 'fail', 'retry', 'escalate')",
            name="ck_audit_logs_action_type",
        ),
        sa.CheckConstraint(
            "status IN ('success', 'failed', 'pending', 'warning')", name="ck_audit_logs_status"
        ),
        sa.ForeignKeyConstraint(
            ["user_id"],
            ["users.id"],
        ),
        sa.PrimaryKeyConstraint("id"),
    )
    op.create_index("ix_audit_action_status", "audit_logs", ["action_type", "status"], unique=False)
    op.create_index(
        "ix_audit_entity_composite", "audit_logs", ["entity_type", "entity_id"], unique=False
    )
    op.create_index(op.f("ix_audit_logs_entity_id"), "audit_logs", ["entity_id"], unique=False)
    op.create_index(op.f("ix_audit_logs_timestamp"), "audit_logs", ["timestamp"], unique=False)
    op.create_index(op.f("ix_audit_logs_user_id"), "audit_logs", ["user_id"], unique=False)
    op.create_index("ix_audit_timestamp_user", "audit_logs", ["timestamp", "user_id"], unique=False)
    op.create_table(
        "transactions",
        sa.Column("id", sa.UUID(), nullable=False),
        sa.Column("user_id", sa.UUID(), nullable=False),
        sa.Column("amount_minor", sa.BigInteger(), nullable=False),
        sa.Column("currency", sa.String(length=3), nullable=False),
        sa.Column("status", sa.String(length=32), nullable=False),
        sa.Column("payment_method_type", sa.String(length=32), nullable=False),
        sa.Column("payment_method_details", sa.JSON(), nullable=False),
        sa.Column("processor_reference", sa.String(length=255), nullable=True),
        sa.Column("idempotency_key", sa.String(length=255), nullable=True),
        sa.Column("transaction_type", sa.String(length=32), nullable=False),
        sa.Column("related_transaction_id", sa.UUID(), nullable=True),
        sa.Column("metadata", sa.JSON(), nullable=True),
        sa.Column("processor_response", sa.JSON(), nullable=True),
        sa.Column("error_details", sa.Text(), nullable=True),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("updated_at", sa.DateTime(timezone=True), nullable=False),
        sa.CheckConstraint(
            "payment_method_type IN ('credit_card', 'bank_transfer', 'digital_wallet', 'crypto')",
            name="ck_transactions_method",
        ),
        sa.CheckConstraint(
            "status IN ('pending', 'completed', 'failed', 'refunded', 'cancelled', 'chargeback', 'requires_action')",
            name="ck_transactions_status",
        ),
        sa.CheckConstraint(
            "transaction_type IN ('authorize', 'capture', 'refund', 'chargeback')",
            name="ck_transactions_type",
        ),
        sa.CheckConstraint("amount_minor >= 0", name="check_amount_positive"),
        sa.ForeignKeyConstraint(
            ["currency"],
            ["currencies.code"],
        ),
        sa.ForeignKeyConstraint(
            ["related_transaction_id"],
            ["transactions.id"],
        ),
        sa.PrimaryKeyConstraint("id"),
        sa.UniqueConstraint("idempotency_key"),
    )
    op.create_index("idx_idempotency_key", "transactions", ["idempotency_key"], unique=True)
    op.create_index("idx_transaction_created", "transactions", ["created_at"], unique=False)
    op.create_index("idx_user_transactions", "transactions", ["user_id", "status"], unique=False)


def downgrade():
    op.drop_index("idx_user_transactions", table_name="transactions")
    op.drop_index("idx_transaction_created", table_name="transactions")
    op.drop_index("idx_idempotency_key", table_name="transactions")
    op.drop_table("transactions")
    op.drop_index("ix_audit_timestamp_user", table_name="audit_logs")
    op.drop_index(op.f("ix_audit_logs_user_id"), table_name="audit_logs")
    op.drop_index(op.f("ix_audit_logs_timestamp"), table_name="audit_logs")
    op.drop_index(op.f("ix_audit_logs_entity_id"), table_name="audit_logs")
    op.drop_index("ix_audit_entity_composite", table_name="audit_logs")
    op.drop_index("ix_audit_action_status", table_name="audit_logs")
    op.drop_table("audit_logs")
    op.drop_index("idx_email", table_name="users")
    op.drop_index("idx_account_status", table_name="users")
    op.drop_table("users")
    op.drop_table("idempotency_keys")
    op.drop_table("currencies")

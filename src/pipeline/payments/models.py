"""
Payment Transaction Model - Core of Payment Processing System
"""

import uuid
from enum import StrEnum
from typing import Any

from sqlalchemy import (
    JSON,
    BigInteger,
    CheckConstraint,
    Column,
    DateTime,
    ForeignKey,
    Index,
    SmallInteger,
    String,
    Text,
)
from sqlalchemy.dialects.postgresql import UUID
from sqlalchemy.orm import validates

from pipeline.core.db import db, enum_check, utcnow


class TransactionStatus(StrEnum):
    """Enum representing all possible transaction states"""

    PENDING = "pending"
    COMPLETED = "completed"
    FAILED = "failed"
    REFUNDED = "refunded"
    CANCELLED = "cancelled"
    CHARGEBACK = "chargeback"
    REQUIRES_ACTION = "requires_action"


class TransactionType(StrEnum):
    """Enum representing transaction types"""

    AUTHORIZE = "authorize"
    CAPTURE = "capture"
    REFUND = "refund"
    CHARGEBACK = "chargeback"


class CurrencyCode(StrEnum):
    """ISO 4217 currency codes"""

    INR = "INR"
    USD = "USD"
    EUR = "EUR"
    GBP = "GBP"
    JPY = "JPY"


class PaymentMethodType(StrEnum):
    """Supported payment methods"""

    CREDIT_CARD = "credit_card"
    BANK_TRANSFER = "bank_transfer"
    DIGITAL_WALLET = "digital_wallet"
    CRYPTO = "crypto"


# ISO 4217 minor-unit exponent per currency; seeded into the currencies table by migration 0001.
CURRENCY_EXPONENTS = {"INR": 2, "USD": 2, "EUR": 2, "GBP": 2, "JPY": 0}


class Currency(db.Model):
    """Reference table: one row per supported currency with its minor-unit exponent (#6, #42)."""

    __tablename__ = "currencies"

    code = Column(String(3), primary_key=True)
    exponent = Column(SmallInteger, nullable=False)
    __table_args__ = (CheckConstraint("exponent BETWEEN 0 AND 4", name="ck_currencies_exponent"),)


class TransactionError(Exception):
    """Base exception for transaction-related errors"""

    pass


class TransactionNotFound(TransactionError):
    """Raised when transaction is not found"""

    pass


class InvalidTransactionState(TransactionError):
    """Raised for invalid state transitions"""

    pass


class Transaction(db.Model):
    """
    Core transaction model representing financial operations in the payment pipeline.

    Features:
    - Idempotency support
    - Multi-currency support
    - Audit logging
    - Status tracking with state machine
    - Error handling with retry capabilities
    """

    __tablename__ = "transactions"
    __table_args__ = (
        Index("idx_user_transactions", "user_id", "status"),
        Index("idx_transaction_created", "created_at"),
        Index("idx_idempotency_key", "idempotency_key", unique=True),
        CheckConstraint("amount_minor >= 0", name="check_amount_positive"),
        enum_check("status", TransactionStatus, "ck_transactions_status"),
        enum_check("payment_method_type", PaymentMethodType, "ck_transactions_method"),
        enum_check("transaction_type", TransactionType, "ck_transactions_type"),
    )

    id = Column(UUID(as_uuid=True), primary_key=True, default=uuid.uuid4)
    user_id = Column(UUID(as_uuid=True), nullable=False)
    amount_minor = Column(BigInteger, nullable=False)  # integer minor units; exponent in currencies
    currency = Column(String(3), ForeignKey("currencies.code"), nullable=False)
    status = Column(String(32), default=TransactionStatus.PENDING.value, nullable=False)
    payment_method_type = Column(String(32), nullable=False)
    payment_method_details = Column(JSON, nullable=False)
    processor_reference = Column(String(255))  # External processor ID
    idempotency_key = Column(String(255), unique=True)
    transaction_type = Column(String(32), nullable=False)
    related_transaction_id = Column(UUID(as_uuid=True), ForeignKey("transactions.id"))
    extra_data = Column("metadata", JSON)  # Additional transaction context
    processor_response = Column(JSON)  # Raw processor response
    error_details = Column(Text)
    created_at = Column(DateTime(timezone=True), default=utcnow, nullable=False)
    updated_at = Column(DateTime(timezone=True), default=utcnow, onupdate=utcnow, nullable=False)

    # Relationships would be defined here if using ORM relationships

    @validates("status")
    def validate_status_transition(self, key, new_status):
        """Validate state transitions using state machine rules"""
        valid_transitions = {
            TransactionStatus.PENDING: [
                TransactionStatus.COMPLETED,
                TransactionStatus.FAILED,
                TransactionStatus.CANCELLED,
                TransactionStatus.REQUIRES_ACTION,
            ],
            TransactionStatus.REQUIRES_ACTION: [
                TransactionStatus.COMPLETED,
                TransactionStatus.FAILED,
                TransactionStatus.CANCELLED,
            ],
            TransactionStatus.COMPLETED: [TransactionStatus.REFUNDED, TransactionStatus.CHARGEBACK],
            TransactionStatus.FAILED: [TransactionStatus.PENDING],
            TransactionStatus.REFUNDED: [],
            TransactionStatus.CHARGEBACK: [],
            TransactionStatus.CANCELLED: [],
        }

        if self.status is None:  # new row: the only legal first state is pending
            if new_status != TransactionStatus.PENDING:
                raise InvalidTransactionState(f"New transaction must be pending, not {new_status}")
            return new_status

        if self.status == new_status:
            return new_status  # No state change

        if new_status not in valid_transitions.get(self.status, []):
            raise InvalidTransactionState(
                f"Invalid status transition from {self.status} to {new_status}"
            )

        return new_status

    @classmethod
    def create_transaction(
        cls,
        *,
        user_id: uuid.UUID,
        amount_minor: int,
        currency: CurrencyCode,
        payment_method_type: PaymentMethodType,
        payment_method_details: dict[str, Any],
        transaction_type: TransactionType,
        idempotency_key: str | None = None,
        extra_data: dict[str, Any] | None = None,
    ) -> "Transaction":
        """Factory method for creating new transactions with validation"""
        if not idempotency_key:
            idempotency_key = str(uuid.uuid4())

        return cls(
            user_id=user_id,
            amount_minor=amount_minor,
            currency=currency.value,
            payment_method_type=payment_method_type.value,
            payment_method_details=payment_method_details,
            transaction_type=transaction_type.value,
            idempotency_key=idempotency_key,
            extra_data=extra_data or {},
            status=TransactionStatus.PENDING.value,
        )

    def update_status(
        self,
        new_status: TransactionStatus,
        *,
        processor_response: dict[str, Any] | None = None,
        error_details: str | None = None,
    ) -> None:
        """Update transaction status with audit trail"""
        self.status = new_status
        self.processor_response = processor_response
        self.error_details = error_details

        if new_status in (TransactionStatus.COMPLETED, TransactionStatus.FAILED):
            self.processing_cleanup()

    def processing_cleanup(self) -> None:
        """Perform cleanup tasks after final processing"""
        # Example: Clear sensitive data from payment method details
        self.payment_method_details = {
            "last4": self.payment_method_details.get("last4"),
            "brand": self.payment_method_details.get("brand"),
        }

    def request_refund(
        self, *, amount_minor: int | None = None, reason: str | None = None
    ) -> "Transaction":
        """Create refund transaction linked to this transaction"""
        if self.status != TransactionStatus.COMPLETED:
            raise InvalidTransactionState("Only completed transactions can be refunded")

        refund_amount = amount_minor if amount_minor is not None else self.amount_minor

        return Transaction(
            user_id=self.user_id,
            amount_minor=refund_amount,
            currency=self.currency,
            payment_method_type=self.payment_method_type,
            payment_method_details=self.payment_method_details,
            transaction_type=TransactionType.REFUND.value,
            related_transaction_id=self.id,
            extra_data={"refund_reason": reason, "original_transaction_id": str(self.id)},
        )

    def add_chargeback(self, reason: str) -> "Transaction":
        """Create chargeback transaction"""
        return Transaction(
            user_id=self.user_id,
            amount_minor=self.amount_minor,
            currency=self.currency,
            payment_method_type=self.payment_method_type,
            payment_method_details=self.payment_method_details,
            transaction_type=TransactionType.CHARGEBACK.value,
            related_transaction_id=self.id,
            extra_data={"chargeback_reason": reason, "original_transaction_id": str(self.id)},
        )

    def __repr__(self) -> str:
        return (
            f"<Transaction(id={self.id}, "
            f"amount={self.amount_minor} {self.currency}, "
            f"status={self.status}, "
            f"type={self.transaction_type})>"
        )

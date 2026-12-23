import uuid

import pytest
from sqlalchemy import select, update
from sqlalchemy.exc import IntegrityError

from pipeline.core.db import db
from pipeline.identity.models import User
from pipeline.payments.models import (
    CURRENCY_EXPONENTS,
    Currency,
    CurrencyCode,
    PaymentMethodType,
    Transaction,
    TransactionType,
)


@pytest.fixture
def currencies(app):
    db.session.add_all(Currency(code=c, exponent=e) for c, e in CURRENCY_EXPONENTS.items())
    db.session.commit()


def make_tx(**kw):
    args = {
        "user_id": uuid.uuid4(),
        "amount_minor": 12345,
        "currency": CurrencyCode.INR,
        "payment_method_type": PaymentMethodType.DIGITAL_WALLET,
        "payment_method_details": {"last4": "1111"},
        "transaction_type": TransactionType.AUTHORIZE,
    }
    return Transaction.create_transaction(**{**args, **kw})


def test_amount_round_trips_as_exact_integer(currencies):
    tx = make_tx(amount_minor=2**53 + 1)  # a float would lose the last unit
    db.session.add(tx)
    db.session.commit()
    assert db.session.scalar(select(Transaction.amount_minor)) == 2**53 + 1


def test_status_stored_as_lowercase_text(currencies):
    db.session.add(make_tx())
    db.session.commit()
    assert db.session.scalar(select(Transaction.status)) == "pending"


def test_unknown_status_rejected_by_check(currencies):
    db.session.add(make_tx())
    db.session.commit()
    with pytest.raises(IntegrityError):
        db.session.execute(update(Transaction).values(status="bogus"))


def test_unknown_role_rejected_by_check(app):
    user = User(username="alice", email="a@example.com", password="correct horse battery")
    user.role = "root"
    db.session.add(user)
    with pytest.raises(IntegrityError):
        db.session.flush()


def test_negative_amount_rejected(currencies):
    db.session.add(make_tx(amount_minor=-1))
    with pytest.raises(IntegrityError):
        db.session.flush()


def test_unknown_currency_rejected_by_fk(currencies):
    tx = make_tx()
    tx.currency = "XXX"
    db.session.add(tx)
    with pytest.raises(IntegrityError):
        db.session.flush()


def test_refund_defaults_to_full_minor_amount(currencies):
    tx = make_tx(amount_minor=500)
    tx.id = uuid.uuid4()
    tx.status = "completed"
    refund = tx.request_refund()
    assert refund.amount_minor == 500
    assert tx.request_refund(amount_minor=0).amount_minor == 0

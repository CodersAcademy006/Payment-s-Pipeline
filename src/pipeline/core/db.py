from datetime import UTC, datetime

from flask_sqlalchemy import SQLAlchemy
from sqlalchemy import CheckConstraint

db = SQLAlchemy()


def enum_check(column: str, enum_cls, name: str) -> CheckConstraint:
    """CHECK that a TEXT column holds one enum value (#42). A new state is one migration."""
    values = ", ".join(f"'{m.value}'" for m in enum_cls)
    return CheckConstraint(f"{column} IN ({values})", name=name)


def utcnow() -> datetime:
    return datetime.now(UTC)

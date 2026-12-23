from flask import Blueprint, jsonify
from sqlalchemy import func, select

from pipeline.api.health import readiness
from pipeline.core.db import db
from pipeline.identity.models import User
from pipeline.payments.models import Currency, Transaction

bp = Blueprint("system", __name__, url_prefix="/api/v1")


@bp.route("/system")
def system():
    """Read-only facts for the console. Aggregates only; no row-level data until auth (R2)."""
    checks, current, head = readiness()
    ready = all(checks.values())
    body = {
        "mode": "test",
        "ready": ready,
        "checks": checks,
        "schema": {"current": current, "head": head},
        "currencies": [],
        "counts": None,
    }
    if ready:
        body["currencies"] = [
            {"code": c.code, "exponent": c.exponent}
            for c in db.session.scalars(select(Currency).order_by(Currency.code))
        ]
        body["counts"] = {
            "users": db.session.scalar(select(func.count()).select_from(User)),
            "transactions": db.session.scalar(select(func.count()).select_from(Transaction)),
        }
    return jsonify(body)

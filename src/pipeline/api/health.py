from alembic.config import Config
from alembic.script import ScriptDirectory
from flask import Blueprint, jsonify
from sqlalchemy import text

from pipeline.core.db import db

bp = Blueprint("health", __name__)


@bp.route("/health")
def health():
    """Liveness: the process answers."""
    return jsonify({"status": "ok"})


def readiness():
    """Return (checks, current_revision, head_revision). Never raises; failures mean not ready."""
    checks = {"database": False, "migrations": False}
    current = None
    head = ScriptDirectory.from_config(Config("alembic.ini")).get_current_head()
    try:
        current = db.session.execute(text("SELECT version_num FROM alembic_version")).scalar()
        checks["database"] = True
        checks["migrations"] = current == head
    except Exception:
        db.session.rollback()
        try:
            db.session.execute(text("SELECT 1"))
            checks["database"] = True
        except Exception:
            db.session.rollback()
    return checks, current, head


@bp.route("/ready")
def ready():
    """Readiness: database reachable and schema at the migration head."""
    checks, _, _ = readiness()
    ok = all(checks.values())
    return jsonify({"status": "ready" if ok else "not_ready", "checks": checks}), 200 if ok else 503

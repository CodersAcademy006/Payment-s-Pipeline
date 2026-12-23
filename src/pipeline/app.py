from flask import Flask

from pipeline.api import health
from pipeline.api.errors import register_error_handlers
from pipeline.api.v1 import auth, payments, system
from pipeline.core import audit, idempotency  # noqa: F401  (registers models with db)
from pipeline.core.db import db
from pipeline.core.guard import check_test_only
from pipeline.core.logs import init_logging
from pipeline.identity import models as identity_models  # noqa: F401
from pipeline.payments import models as payment_models  # noqa: F401


def create_app(overrides=None):
    app = Flask(__name__)
    app.config.from_object("pipeline.config")
    app.config.update(overrides or {})
    if not app.config["SECRET_KEY"]:
        raise RuntimeError("SECRET_KEY environment variable is required")
    check_test_only(app.config)

    url = app.config["SQLALCHEMY_DATABASE_URI"]
    if not url:
        raise RuntimeError("DATABASE_URL environment variable is required")
    # Heroku-style URLs name no driver; we ship psycopg 3 only.
    for old in ("postgres://", "postgresql://"):
        if url.startswith(old):
            app.config["SQLALCHEMY_DATABASE_URI"] = "postgresql+psycopg://" + url[len(old) :]

    init_logging(app)
    db.init_app(app)
    register_error_handlers(app)
    for module in (health, auth, payments, system):
        app.register_blueprint(module.bp)
    return app

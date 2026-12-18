from flask import Flask

from pipeline.api.v1 import auth, notifications, payments
from pipeline.core import audit, idempotency  # noqa: F401  (registers models with db)
from pipeline.core.db import db
from pipeline.identity import models as identity_models  # noqa: F401
from pipeline.payments import models as payment_models  # noqa: F401


def create_app(overrides=None):
    app = Flask(__name__)
    app.config.from_object("pipeline.config")
    app.config.update(overrides or {})
    if not app.config["SECRET_KEY"]:
        raise RuntimeError("SECRET_KEY environment variable is required")

    db.init_app(app)
    for module in (auth, payments, notifications):
        app.register_blueprint(module.bp)
    return app

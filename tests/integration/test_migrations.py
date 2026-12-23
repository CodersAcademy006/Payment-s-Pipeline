import os

from alembic import command
from alembic.autogenerate import compare_metadata
from alembic.config import Config
from alembic.migration import MigrationContext
from sqlalchemy import inspect, text

from pipeline.app import create_app
from pipeline.core.db import db

DATABASE_URL = os.environ.get("TEST_DATABASE_URL", "sqlite://")


def make_app():
    app = create_app({"SECRET_KEY": "test", "SQLALCHEMY_DATABASE_URI": DATABASE_URL})
    with app.app_context():
        db.drop_all()
        db.session.execute(text("DROP TABLE IF EXISTS alembic_version"))
        db.session.commit()
    return app


def alembic_config(app):
    cfg = Config("alembic.ini")
    cfg.attributes["app"] = app
    return cfg


def test_upgrade_matches_models_and_downgrade_is_clean():
    app = make_app()
    cfg = alembic_config(app)
    command.upgrade(cfg, "head")
    with app.app_context(), db.engine.connect() as conn:
        if conn.dialect.name == "postgresql":  # SQLite reflects UUID as NUMERIC: false drift
            diff = compare_metadata(MigrationContext.configure(conn), db.metadata)
            assert diff == []
        codes = dict(conn.execute(text("SELECT code, exponent FROM currencies")).all())
        assert codes == {"INR": 2, "USD": 2, "EUR": 2, "GBP": 2, "JPY": 0}

    command.downgrade(cfg, "base")
    with app.app_context():
        assert inspect(db.engine).get_table_names() == ["alembic_version"]
        db.engine.dispose()


def test_health_and_ready():
    app = make_app()
    client = app.test_client()
    assert client.get("/health").get_json() == {"status": "ok"}

    resp = client.get("/ready")  # no tables yet
    assert resp.status_code == 503
    assert resp.get_json()["checks"]["migrations"] is False

    command.upgrade(alembic_config(app), "head")
    resp = client.get("/ready")
    assert resp.status_code == 200
    assert resp.get_json() == {
        "status": "ready",
        "checks": {"database": True, "migrations": True},
    }
    with app.app_context():
        db.session.remove()
        db.engine.dispose()

import os

import pytest
from sqlalchemy import event
from sqlalchemy.engine import Engine

from pipeline.app import create_app
from pipeline.core.db import db

DATABASE_URL = os.environ.get("TEST_DATABASE_URL", "sqlite://")


@event.listens_for(Engine, "connect")
def _sqlite_foreign_keys(dbapi_conn, _record):
    # SQLite ignores FKs unless asked; Postgres always enforces them.
    if DATABASE_URL.startswith("sqlite"):
        dbapi_conn.execute("PRAGMA foreign_keys=ON")


@pytest.fixture
def app():
    app = create_app(
        {"TESTING": True, "SECRET_KEY": "test", "SQLALCHEMY_DATABASE_URI": DATABASE_URL}
    )
    with app.app_context():
        db.create_all()
        yield app
        db.session.remove()
        db.drop_all()
        db.engine.dispose()


@pytest.fixture
def client(app):
    return app.test_client()

from alembic import context

from pipeline.app import create_app
from pipeline.core.db import db

config = context.config
app = config.attributes.get("app") or create_app()
config.set_main_option("sqlalchemy.url", app.config["SQLALCHEMY_DATABASE_URI"].replace("%", "%%"))


def run_migrations_online():
    with app.app_context(), db.engine.connect() as connection:
        context.configure(connection=connection, target_metadata=db.metadata, compare_type=True)
        with context.begin_transaction():
            context.run_migrations()


run_migrations_online()

#!/usr/bin/env python3
"""Local database maintenance. Read DATABASE_URL from the process or an explicit file."""
import argparse
import os
from pathlib import Path
import secrets
import sys

from dotenv import dotenv_values
from sqlalchemy import func, inspect, select


EXERCISE_COLUMNS = {
    "analysis_status": "VARCHAR(20) DEFAULT 'pending'",
    "ai_analysis_result": "JSON",
}


def initialize(db):
    db.create_all()
    # SQLAlchemy quotes reserved identifiers such as PostgreSQL's "user".
    with db.engine.connect() as conn:
        for name in ("user", "user_profile", "fitness_goal", "exercise_log", "meal_log"):
            count = conn.scalar(select(func.count()).select_from(db.metadata.tables[name]))
            print(f"{name}={count}")


def migrate_exercise(db):
    engine = db.engine
    if engine.dialect.name == "sqlite" and engine.url.database != ":memory:":
        if not Path(engine.url.database).is_file():
            raise SystemExit("Missing SQLite database. Check DATABASE_URL before migration.")
    with engine.begin() as conn:
        if conn.dialect.name == "sqlite" and not conn.connection.driver_connection.in_transaction:
            # The SQLite driver can otherwise auto-commit each ALTER separately.
            conn.exec_driver_sql("BEGIN IMMEDIATE")
        inspector = inspect(conn)
        if not inspector.has_table("exercise_log"):
            raise SystemExit("Missing exercise_log table. Check DATABASE_URL and run init first.")
        existing = {column["name"] for column in inspector.get_columns("exercise_log")}
        added = []
        for name, definition in EXERCISE_COLUMNS.items():
            if name not in existing:
                conn.exec_driver_sql(f"ALTER TABLE exercise_log ADD COLUMN {name} {definition}")
                added.append(name)
        columns = {column["name"] for column in inspect(conn).get_columns("exercise_log")}
        if not columns.issuperset(EXERCISE_COLUMNS):
            raise SystemExit("exercise_log verification failed.")
    print("exercise_log added=" + (",".join(added) or "none"))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("operation", choices=("init", "migrate-exercise"), nargs="?", default="init")
    parser.add_argument("--env-file", type=Path, help="Read DATABASE_URL from this file instead of the process")
    args = parser.parse_args()
    try:
        source = dotenv_values(args.env_file) if args.env_file else os.environ
        url = (source.get("DATABASE_URL") or "").strip()
        if not url:
            parser.error("Set DATABASE_URL or specify --env-file with DATABASE_URL.")
        # Importing the app must neither select an unrelated .env nor run startup seeding.
        os.environ.update(DATABASE_URL=url, PYTHON_DOTENV_DISABLED="1", SECRET_KEY=secrets.token_hex(32))
        os.environ.pop("VERCEL", None)
        from app import app, db

        if app.config["SQLALCHEMY_DATABASE_URI"] != url:
            parser.error("App configuration changed DATABASE_URL. Refusing to continue.")
        with app.app_context():
            if args.operation == "init":
                initialize(db)
            else:
                migrate_exercise(db)
    except Exception as exc:
        # Driver exceptions can include credentials, URLs, SQL and bound values.
        print(f"{args.operation} failed ({type(exc).__name__}). Check DATABASE_URL, schema and permissions.",
              file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

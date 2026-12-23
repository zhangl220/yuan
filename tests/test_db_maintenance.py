"""CLI integration tests use only temporary SQLite files, never the project .env."""

import os
from pathlib import Path
import sqlite3
import subprocess
import sys


ROOT = Path(__file__).resolve().parents[1]


def run_cli(*args, url=None, entry="init_db.py"):
    env = os.environ.copy()
    env.pop("VERCEL", None)
    env.pop("DATABASE_URL", None)
    env.update(PYTHON_DOTENV_DISABLED="1", SECRET_KEY="isolated-cli-test")
    if url:
        env["DATABASE_URL"] = url
    return subprocess.run(
        [sys.executable, "-B", "-X", "utf8", str(ROOT / entry), *args],
        cwd=ROOT, env=env, capture_output=True, encoding="utf-8", timeout=90,
    )


def test_init_and_legacy_entry_use_explicit_database(tmp_path):
    target = tmp_path / "fresh.db"
    settings = tmp_path / "test.env"
    settings.write_text(f"DATABASE_URL=sqlite:///{target.as_posix()}\n", encoding="utf-8")
    other = tmp_path / "unrelated.db"
    run = run_cli("init", "--env-file", str(settings), url=f"sqlite:///{other.as_posix()}")
    assert run.returncode == 0, run.stderr
    assert target.is_file() and not other.exists()
    with sqlite3.connect(target) as conn:
        conn.execute('INSERT INTO "user" (id, username, email, password_hash) VALUES (1, ?, ?, ?)',
                     ("legacy", "example@example.invalid", "hash"))
    repeated = run_cli(url=f"sqlite:///{target.as_posix()}", entry="init_production_db.py")
    assert repeated.returncode == 0, repeated.stderr
    assert "user=1" in repeated.stdout
    for table in ("user_profile", "fitness_goal", "exercise_log", "meal_log"):
        assert f"{table}=0" in repeated.stdout


def test_migrate_exercise_preserves_history_and_is_repeatable(tmp_path):
    target = tmp_path / "legacy.db"
    with sqlite3.connect(target) as conn:
        conn.execute("CREATE TABLE exercise_log (id INTEGER PRIMARY KEY, user_id INTEGER)")
        conn.execute("INSERT INTO exercise_log VALUES (42, 7)")
    url = f"sqlite:///{target.as_posix()}"
    first = run_cli("migrate-exercise", url=url)
    assert first.returncode == 0, first.stderr
    with sqlite3.connect(target) as conn:
        assert conn.execute("SELECT * FROM exercise_log").fetchall() == [(42, 7, "pending", None)]
        conn.execute("""UPDATE exercise_log SET analysis_status='completed', ai_analysis_result='{}'""")
    repeated = run_cli("migrate-exercise", url=url)
    assert repeated.returncode == 0, repeated.stderr
    assert "added=none" in repeated.stdout
    with sqlite3.connect(target) as conn:
        assert conn.execute("SELECT * FROM exercise_log").fetchall() == [(42, 7, "completed", "{}")]
        assert conn.execute("SELECT name FROM sqlite_master WHERE type='table'").fetchall() == [("exercise_log",)]


def test_partial_migration_leaves_existing_status_intact(tmp_path):
    target = tmp_path / "partial.db"
    with sqlite3.connect(target) as conn:
        conn.execute("CREATE TABLE exercise_log (id INTEGER PRIMARY KEY, analysis_status VARCHAR(20))")
        conn.execute("INSERT INTO exercise_log VALUES (42, 'completed')")
    run = run_cli("migrate-exercise", url=f"sqlite:///{target.as_posix()}")
    assert run.returncode == 0, run.stderr
    assert "added=ai_analysis_result" in run.stdout
    with sqlite3.connect(target) as conn:
        assert conn.execute("SELECT * FROM exercise_log").fetchall() == [(42, "completed", None)]


def test_migration_missing_database_does_not_create_file(tmp_path):
    target = tmp_path / "missing.db"
    run = run_cli("migrate-exercise", url=f"sqlite:///{target.as_posix()}")
    assert run.returncode != 0
    assert not target.exists()


def test_migration_missing_table_fails_without_initializing(tmp_path):
    target = tmp_path / "empty.db"
    target.touch()
    run = run_cli("migrate-exercise", url=f"sqlite:///{target.as_posix()}")
    assert run.returncode != 0
    assert "exercise_log" in run.stderr
    assert target.stat().st_size == 0


def test_cli_rejects_missing_or_invalid_target_without_echoing_it():
    missing = run_cli("init")
    assert missing.returncode != 0 and "DATABASE_URL" in missing.stderr
    invalid = run_cli("init", url="invalid://user:credential-sentinel@localhost/name")
    assert invalid.returncode != 0
    assert "credential-sentinel" not in invalid.stderr + invalid.stdout


def test_http_maintenance_endpoints_are_not_registered(monkeypatch):
    monkeypatch.delenv("VERCEL", raising=False)
    monkeypatch.setenv("PYTHON_DOTENV_DISABLED", "1")
    monkeypatch.setenv("DATABASE_URL", "sqlite:///:memory:")
    monkeypatch.setenv("SECRET_KEY", "isolated-route-map")
    from app import app

    paths = {rule.rule for rule in app.url_map.iter_rules()}
    assert "/init-database-secret-endpoint-12345" not in paths
    assert "/migrate-database-schema-secret-99999" not in paths
    assert "/health" in paths

"""The shared Flask extensions stay single instances while app.py is split."""
import os

os.environ.setdefault("PYTHON_DOTENV_DISABLED", "1")
os.environ.setdefault("DATABASE_URL", "sqlite:///:memory:")
os.environ.setdefault("SECRET_KEY", "test-extensions-isolated")

from app import app, db, limiter, login_manager
from backend.extensions import db as shared_db, limiter as shared_limiter, login_manager as shared_login_manager


def test_app_uses_the_shared_extension_instances():
    assert db is shared_db
    assert limiter is shared_limiter
    assert login_manager is shared_login_manager
    assert app.login_manager is login_manager
    assert limiter.enabled is True
    with app.app_context():
        assert db.engine is not None
    rules = [rule for rule in app.url_map.iter_rules() if rule.endpoint != 'static']
    assert len(rules) == 39

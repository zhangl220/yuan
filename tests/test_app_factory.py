"""create_app keeps the default module-level app while enabling isolated instances."""
import os

os.environ.setdefault('PYTHON_DOTENV_DISABLED', '1')
os.environ.setdefault('DATABASE_URL', 'sqlite:///:memory:')
os.environ.setdefault('SECRET_KEY', 'app-factory-isolated')

from app import app as default_app, create_app, db, limiter


def build(secret):
    application = create_app({
        'TESTING': True,
        'SECRET_KEY': secret,
        'SQLALCHEMY_DATABASE_URI': 'sqlite:///:memory:',
    })
    with application.app_context():
        db.create_all()
    return application


def test_factory_creates_isolated_apps_and_keeps_default_app_usable(monkeypatch):
    monkeypatch.setattr(limiter, 'enabled', False)
    first = build('factory-secret-first')
    second = build('factory-secret-second')
    assert first is not second
    assert default_app is not first and default_app is not second

    for application in (first, second, default_app):
        rules = [rule for rule in application.url_map.iter_rules() if rule.endpoint != 'static']
        assert len(rules) == 39
        assert any(rule.rule == '/api/coach/recovery' and 'PUT' in rule.methods for rule in rules)

    a = first.test_client()
    b = second.test_client()
    assert a.post('/api/auth/register', json={
        'username': 'factory_a', 'email': 'factory_a@example.com',
        'password': 'secret123', 'remember': True,
    }).status_code == 201
    assert b.post('/api/auth/register', json={
        'username': 'factory_b', 'email': 'factory_b@example.com',
        'password': 'secret123', 'remember': True,
    }).status_code == 201
    assert a.get('/api/auth/me').get_json()['user']['username'] == 'factory_a'
    assert b.get('/api/auth/me').get_json()['user']['username'] == 'factory_b'
    # A session on one app cannot read or log into the other app's account.
    assert a.post('/api/auth/login', json={
        'account': 'factory_b', 'password': 'secret123',
    }).status_code == 401
    assert a.get('/api/training-plans/current').status_code == 200

    # The module-level default app still serves its own health route.
    health = default_app.test_client().get('/health')
    assert health.status_code == 200
    assert health.get_json()['status'] == 'healthy'

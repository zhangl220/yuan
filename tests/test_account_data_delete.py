"""Password-confirmed deletion of an account's health records."""
import os
import time

import pytest

os.environ.setdefault('PYTHON_DOTENV_DISABLED', '1')
os.environ.setdefault('DATABASE_URL', 'sqlite:///:memory:')
os.environ.setdefault('SECRET_KEY', 'account-data-delete-isolated')

from app import app, db, limiter


def register_client():
    client = app.test_client()
    suffix = str(time.time_ns())[-12:]
    response = client.post('/api/auth/register', json={
        'username': f'deldata_{suffix}',
        'email': f'deldata_{suffix}@example.com',
        'password': 'secret123',
        'remember': True,
    })
    assert response.status_code == 201, response.get_json()
    return client


@pytest.fixture
def client(monkeypatch):
    monkeypatch.setattr(limiter, 'enabled', False)
    with app.app_context():
        db.create_all()
    return register_client()


def seed_records(client):
    profile = client.put('/api/profile', json={
        'height': 175, 'weight': 70, 'age': 28, 'gender': 'male',
        'activity_level': 'moderately_active', 'goal_type': 'build_muscle',
    })
    assert profile.status_code == 200
    preview = client.post('/api/training-plans/generate', json={
        'goal': 'technique', 'experience': 'beginner', 'equipment': 'bodyweight', 'days': 3, 'minutes': 20,
    })
    assert preview.status_code == 200
    plan = preview.get_json()['preview']
    assert client.post('/api/training-plans/generate', json={'plan': plan}).status_code == 201
    assert client.post('/api/training-log', json={
        'date': '2026-12-18', 'exercise_name': '待删除训练', 'duration': 12, 'source': 'manual',
    }).status_code == 201
    assert client.post('/api/meal-log/quick', json={
        'date': '2026-12-18', 'meal_type': 'lunch', 'food_name': '待删除午餐', 'amount': '1份',
    }).status_code == 201
    assert client.post('/api/weight-log', json={'date': '2026-12-18', 'weight': 70.5}).status_code == 200


def test_delete_account_data_requires_login_and_password(client):
    anonymous = app.test_client()
    assert anonymous.delete('/api/account/data', json={'password': 'secret123'}).status_code == 401

    seed_records(client)
    assert client.delete('/api/account/data', json={}).status_code == 400
    wrong = client.delete('/api/account/data', json={'password': 'wrong-password'})
    assert wrong.status_code == 403
    assert wrong.get_json()['success'] is False
    # Nothing was removed after the rejected attempts.
    me = client.get('/api/auth/me').get_json()['user']
    assert me['profile']['height'] == 175
    assert me['stats']['exercise_logs'] == 1
    assert client.get('/api/training-plans/current').get_json()['plan'] is not None


def test_stale_outbox_account_cannot_write_or_delete_under_other_account(client):
    owner_id = client.get('/api/auth/me').get_json()['user']['id']
    other = register_client()
    headers = {'X-FitMind-Account': str(owner_id)}
    assert other.post('/api/weight-log', json={'weight': 62}, headers=headers).status_code == 409
    assert other.delete('/api/account/data', json={'password': 'secret123'}, headers=headers).status_code == 409
    assert app.test_client().post('/api/weight-log', json={'weight': 62}, headers=headers).status_code == 401
    assert client.post('/api/weight-log', json={'weight': 62}, headers=headers).status_code == 200


def test_capture_nonce_survives_guest_registration_but_not_account_switch(client):
    guest = app.test_client()
    with guest.session_transaction() as session:
        session['mixed_food_nonce'] = 'guest-review'
    suffix = str(time.time_ns())[-12:]
    assert guest.post('/api/auth/register', json={
        'username': f'new_{suffix}', 'email': f'{suffix}@example.com', 'password': 'secret123',
    }).status_code == 201
    with guest.session_transaction() as session:
        assert session['mixed_food_nonce'] == 'guest-review'
    other_account = client.get('/api/auth/me').get_json()['user']['username']
    assert guest.post('/api/auth/login', json={'account': other_account, 'password': 'secret123'}).status_code == 200
    with guest.session_transaction() as session:
        assert 'mixed_food_nonce' not in session


def test_delete_account_data_clears_records_profile_and_plan_only_for_owner(client):
    other = register_client()
    assert other.post('/api/training-log', json={
        'date': '2026-12-18', 'exercise_name': '其他用户的训练', 'duration': 9, 'source': 'manual',
    }).status_code == 201
    seed_records(client)

    response = client.delete('/api/account/data', json={'password': 'secret123'})
    assert response.status_code == 200
    payload = response.get_json()
    assert payload['success'] is True
    assert payload['deleted']['training_plan'] == 1
    assert payload['deleted']['exercise_log'] == 1
    assert payload['deleted']['meal_log'] == 1
    assert payload['deleted']['weight_log'] == 1
    assert payload['deleted']['user_profile'] == 1
    assert payload['deleted']['fitness_goal'] >= 1

    me = client.get('/api/auth/me').get_json()
    assert me['authenticated'] is True
    assert me['user']['profile'] is None
    assert me['user']['active_goal'] is None
    assert me['user']['stats'] == {'exercise_logs': 0, 'meal_logs': 0, 'weight_logs': 0, 'goals': 0}
    assert client.get('/api/training-log/history?days=30&end_date=2026-12-18').get_json()['data']['records'] == []
    assert client.get('/api/meal-log/history?days=30&end_date=2026-12-18').get_json()['data']['records'] == []
    assert client.get('/api/weight-log?days=30').get_json()['data'] == []
    assert client.get('/api/training-plans/current').get_json()['plan'] is None
    target = client.get('/api/nutrition/target?date=2026-12-18').get_json()['data']
    assert target['ready'] is False

    # The other account keeps its own training record.
    other_records = other.get('/api/training-log/history?days=30&end_date=2026-12-18').get_json()['data']['records']
    assert [item['exercise_name'] for item in other_records] == ['其他用户的训练']

"""Client ids make retried offline manual logs create only one record per account."""
import os
import time

import pytest

os.environ.setdefault('PYTHON_DOTENV_DISABLED', '1')
os.environ.setdefault('DATABASE_URL', 'sqlite:///:memory:')
os.environ.setdefault('SECRET_KEY', 'log-idempotency-isolated')

from app import app, db, limiter


def register_client():
    client = app.test_client()
    suffix = str(time.time_ns())[-12:]
    response = client.post('/api/auth/register', json={
        'username': f'idem_{suffix}',
        'email': f'idem_{suffix}@example.com',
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


def test_training_log_retry_with_same_client_id_is_idempotent(client):
    payload = {
        'date': '2026-12-18', 'exercise_name': '离线深蹲', 'duration': 15,
        'source': 'manual', 'client_id': 'offline-training-001',
    }
    first = client.post('/api/training-log', json=payload)
    assert first.status_code == 201
    first_id = first.get_json()['data']['id']
    assert first.get_json()['data']['metadata']['client_id'] == 'offline-training-001'

    retry = client.post('/api/training-log', json=payload)
    assert retry.status_code == 200
    retry_json = retry.get_json()
    assert retry_json['duplicate'] is True
    assert retry_json['data']['id'] == first_id

    history = client.get('/api/training-log/history?days=30&end_date=2026-12-18').get_json()['data']
    assert [item['id'] for item in history['records']] == [first_id]

    other = client.post('/api/training-log', json=dict(payload, client_id='offline-training-002'))
    assert other.status_code == 201
    assert other.get_json()['data']['id'] != first_id


def test_quick_meal_retry_with_same_client_id_is_idempotent(client):
    payload = {
        'date': '2026-12-18', 'meal_type': 'lunch', 'food_name': '离线鸡胸肉沙拉',
        'amount': '120g', 'source': 'manual', 'client_id': 'offline-meal-0001',
    }
    first = client.post('/api/meal-log/quick', json=payload)
    assert first.status_code == 201
    first_id = first.get_json()['data']['id']
    assert first.get_json()['data']['analysis_result']['log_meta']['client_id'] == 'offline-meal-0001'

    retry = client.post('/api/meal-log/quick', json=payload)
    assert retry.status_code == 200
    retry_json = retry.get_json()
    assert retry_json['duplicate'] is True
    assert retry_json['data']['id'] == first_id
    assert retry_json['data']['analysis_result'] == first.get_json()['data']['analysis_result']

    history = client.get('/api/meal-log/history?days=30&end_date=2026-12-18').get_json()['data']
    assert [item['id'] for item in history['records']] == [first_id]


def test_client_id_is_scoped_by_account_and_invalid_values_are_rejected(client):
    payload = {
        'date': '2026-12-18', 'exercise_name': '离线训练', 'duration': 10,
        'source': 'manual', 'client_id': 'shared-client-0001',
    }
    mine = client.post('/api/training-log', json=payload)
    assert mine.status_code == 201
    other_user = register_client()
    theirs = other_user.post('/api/training-log', json=payload)
    assert theirs.status_code == 201
    assert theirs.get_json()['data']['id'] != mine.get_json()['data']['id']

    for bad in ('short', 'invalid client id with spaces', 'x' * 81, 123):
        response = client.post('/api/training-log', json=dict(payload, client_id=bad))
        assert response.status_code == 400, bad
        meal = client.post('/api/meal-log/quick', json={
            'date': '2026-12-18', 'meal_type': 'lunch', 'food_name': '测试', 'amount': '1份',
            'client_id': bad,
        })
        assert meal.status_code == 400, bad

"""Contracts for the coach-today and nutrition target/today endpoints."""
import os
import time

import pytest

os.environ.setdefault('PYTHON_DOTENV_DISABLED', '1')
os.environ.setdefault('DATABASE_URL', 'sqlite:///:memory:')
os.environ.setdefault('SECRET_KEY', 'coach-today-isolated')

from app import app, db, limiter

TRAIN_DATE = '2026-12-16'   # Wednesday, plan weekday 3
REST_DATE = '2026-12-17'    # Thursday, plan weekday 4
OPTIONS = {'goal': 'technique', 'experience': 'beginner', 'equipment': 'bodyweight', 'days': 3, 'minutes': 20}


def register_client():
    client = app.test_client()
    suffix = str(time.time_ns())[-12:]
    response = client.post('/api/auth/register', json={
        'username': f'coach_{suffix}',
        'email': f'coach_{suffix}@example.com',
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


def complete_profile(client, **overrides):
    payload = {
        'height': 175, 'weight': 70, 'age': 28, 'gender': 'male',
        'activity_level': 'moderately_active', 'goal_type': 'build_muscle',
        **overrides,
    }
    response = client.put('/api/profile', json=payload)
    assert response.status_code == 200, response.get_json()
    return response


def make_plan(client):
    preview = client.post('/api/training-plans/generate', json=OPTIONS)
    assert preview.status_code == 200
    saved = client.post('/api/training-plans/generate', json={'plan': preview.get_json()['preview']})
    assert saved.status_code == 201
    return saved.get_json()['plan']


def test_contracts_require_login_and_valid_date(client):
    anonymous = app.test_client()
    for path in ('/api/coach/today', '/api/nutrition/target', '/api/nutrition/today'):
        assert anonymous.get(path).status_code == 401
    for path in ('/api/coach/today?date=2026-13-40', '/api/nutrition/target?date=16-12-2026',
                 '/api/nutrition/today?date=2026-02-30'):
        response = client.get(path)
        assert response.status_code == 400
        assert response.get_json()['success'] is False


def test_incomplete_profile_is_explicit_and_not_a_magic_target(client):
    response = client.get(f'/api/nutrition/target?date={TRAIN_DATE}')
    assert response.status_code == 200
    data = response.get_json()['data']
    assert data['ready'] is False
    assert data['target'] is None
    assert set(data['missing']) == {'height', 'weight', 'age', 'gender', 'goal'}
    assert '补全' in data['message']
    assert data['basis'] is None

    today = client.get(f'/api/nutrition/today?date={TRAIN_DATE}').get_json()['data']
    assert today['totals']['meal_count'] == 0
    assert today['progress'] is None
    assert today['target']['ready'] is False

    coach = client.get(f'/api/coach/today?date={TRAIN_DATE}').get_json()['data']
    assert coach['empty'] is True
    assert coach['availability']['nutrition_target'] == 'incomplete'
    assert coach['availability']['plan_today'] == 'empty'
    assert coach['availability']['last_session'] == 'empty'
    assert coach['advice']['text']
    assert 'nutrition.today' in {item['source'] for item in coach['evidence']}


def test_target_is_derived_from_profile_goal_and_training_day(client):
    complete_profile(client)

    rest = client.get(f'/api/nutrition/target?date={REST_DATE}').get_json()['data']
    assert rest['ready'] is True
    assert rest['training_day'] is False
    target = rest['target']
    assert rest['basis']['formula'] == 'mifflin_st_jeor'
    assert rest['basis']['goal_type'] == 'build_muscle'
    assert rest['basis']['goal_adjustment_kcal'] == 200
    assert rest['basis']['protein_per_kg'] == 1.6
    assert target['protein_g'] == 112
    # The supplied energy is derived from protein, fat and carbohydrate targets.
    assert abs(target['protein_g'] * 4 + target['carbs_g'] * 4 + target['fat_g'] * 9 - target['calories']) <= 3
    assert target['calories'] != 2200  # not a fixed template number

    plan = make_plan(client)
    assert plan['days']
    training = client.get(f'/api/nutrition/target?date={TRAIN_DATE}').get_json()['data']
    after = client.get(f'/api/nutrition/target?date={REST_DATE}').get_json()['data']
    assert training['training_day'] is True
    assert training['basis']['training_adjustment_kcal'] == 100
    assert training['target']['calories'] == rest['target']['calories'] + 100
    assert after['training_day'] is False

    # A heavier profile produces a different target rather than a fixed number.
    complete_profile(client, weight=90, height=180, age=30)
    heavier = client.get(f'/api/nutrition/target?date={REST_DATE}').get_json()['data']
    assert heavier['target']['calories'] > rest['target']['calories']
    assert heavier['target']['protein_g'] > rest['target']['protein_g']


def test_nutrition_today_filters_by_local_date_and_matches_history(client):
    complete_profile(client)
    for day, meal_type, name in (
        (TRAIN_DATE, 'lunch', '鸡胸肉沙拉'), (TRAIN_DATE, 'dinner', '白米饭'),
        ('2026-12-15', 'breakfast', '鸡蛋'),
    ):
        response = client.post('/api/meal-log/quick', json={
            'date': day, 'meal_type': meal_type, 'food_name': name, 'amount': '100g',
        })
        assert response.status_code == 201, response.get_json()

    today = client.get(f'/api/nutrition/today?date={TRAIN_DATE}').get_json()['data']
    assert today['totals']['meal_count'] == 2
    assert sum(bucket['count'] for bucket in today['meals'].values()) == 2
    assert today['meals']['lunch']['count'] == 1
    assert today['meals']['dinner']['count'] == 1
    assert today['meals']['breakfast']['count'] == 0
    assert today['target']['ready'] is True
    assert today['progress'] is not None
    assert today['progress']['calories_pct'] is not None

    history = client.get('/api/meal-log/history?days=30&end_date=2026-12-16').get_json()['data']['records']
    same_day = [item for item in history if item['date'] == TRAIN_DATE]
    assert len(same_day) == 2
    assert round(sum(float(item['calories'] or 0) for item in same_day), 1) == today['totals']['calories']


def test_coach_today_composes_plan_session_nutrition_and_evidence(client):
    complete_profile(client)
    plan = make_plan(client)
    saved_log = client.post('/api/training-log', json={
        'date': '2026-12-15', 'exercise_name': '哑铃深蹲', 'duration': 12,
        'source': 'manual', 'metadata': {'sets': 3, 'reps': 10},
    })
    assert saved_log.status_code == 201
    log_id = saved_log.get_json()['data']['id']
    assert client.post('/api/meal-log/quick', json={
        'date': TRAIN_DATE, 'meal_type': 'lunch', 'food_name': '鸡胸肉沙拉', 'amount': '120g',
    }).status_code == 201

    response = client.get(f'/api/coach/today?date={TRAIN_DATE}')
    assert response.status_code == 200
    data = response.get_json()['data']
    assert data['date'] == TRAIN_DATE
    assert data['empty'] is False
    assert data['plan_today']['plan_id'] == plan['id']
    assert data['plan_today']['is_planned'] is True
    assert data['plan_today']['exercises']
    assert data['training']['last_session']['id'] == log_id
    assert data['training']['last_session']['report']['status'] == 'summary_only'
    assert data['training']['last_session']['report']['has_evidence'] is False
    assert data['nutrition']['totals']['meal_count'] == 1
    assert data['nutrition']['target']['ready'] is True
    assert data['advice']['text']
    assert data['availability']['plan_today'] == 'ready'
    assert data['availability']['last_session'] == 'ready'
    assert data['availability']['meals_today'] == 'ready'
    assert data['availability']['nutrition_target'] == 'ready'
    sources = {item['source'] for item in data['evidence']}
    assert {'training.plan_today', 'training.last_session', 'nutrition.today', 'nutrition.target'} <= sources


def test_training_week_self_reports_are_opt_in_and_scoped(monkeypatch):
    monkeypatch.setattr(limiter, 'enabled', False)
    with app.app_context():
        db.create_all()
    client = register_client()
    other = register_client()
    metrics = dict(sleep=7, fatigue=0, soreness=None)
    day = '2026-12-18'
    assert client.put('/api/coach/recovery?date=' + day, json=metrics).status_code == 200
    url = '/api/training-log/history?days=7&end_date=' + day
    assert 'self_reports' not in client.get(url).get_json()['data']
    url += '&self_reports=1'
    assert client.get(url).get_json()['data']['self_reports'] == [dict(date=day, **metrics)]
    assert other.get(url).get_json()['data']['self_reports'] == []

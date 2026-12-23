"""B05: profile completeness, dated weight basis, rest days and recovery state."""
import os
import pytest

os.environ.setdefault('PYTHON_DOTENV_DISABLED', '1')
os.environ.setdefault('DATABASE_URL', 'sqlite:///:memory:')

from app import app, db, limiter
from backend.routes.plans import TrainingPlan
from test_coach_today import (
    REST_DATE,
    TRAIN_DATE,
    complete_profile,
    make_plan,
    register_client,
)


@pytest.fixture
def client(monkeypatch):
    monkeypatch.setattr(limiter, 'enabled', False)
    with app.app_context():
        db.create_all()
    return register_client()


def target(client, day):
    response = client.get(f'/api/nutrition/target?date={day}')
    assert response.status_code == 200
    return response.get_json()['data']


def weight(client, day, kilograms):
    response = client.post('/api/weight-log', json={'date': day, 'weight': kilograms})
    assert response.status_code == 200, response.get_json()
    return response.get_json()['data']


def test_latest_dated_weight_is_the_target_basis_without_future_leakage(client):
    complete_profile(client, weight=80)
    before = target(client, REST_DATE)
    assert before['basis']['weight_kg'] == 80
    assert before['basis']['weight_source'] == 'profile'
    assert before['basis']['weight_date'] is None

    weight(client, '2026-12-18', 68)
    later = target(client, '2026-12-18')
    assert later['basis']['weight_kg'] == 68
    assert later['basis']['weight_source'] == 'weight_log'
    assert later['basis']['weight_date'] == '2026-12-18'
    assert later['basis']['weight_record_id'] is not None
    assert later['target']['protein_g'] == round(68 * 1.6)
    assert later['target']['calories'] < before['target']['calories']

    old_day = target(client, REST_DATE)
    assert old_day['basis']['weight_kg'] == 80
    assert old_day['basis']['weight_source'] == 'profile'

    weight(client, '2026-12-16', 75)
    assert target(client, '2026-12-16')['basis']['weight_kg'] == 75
    assert target(client, '2026-12-17')['basis']['weight_kg'] == 75
    assert target(client, '2026-12-17')['basis']['weight_date'] == '2026-12-16'
    assert target(client, '2026-12-18')['basis']['weight_kg'] == 68

    me = client.get('/api/auth/me').get_json()['user']
    assert me['latest_weight']['weight'] == 68
    assert me['latest_weight']['date'] == '2026-12-18'
    # The profile snapshot is not overwritten by a dated measurement.
    assert me['profile']['weight'] == 80


def test_weight_measurement_can_fill_the_missing_weight_requirement(client):
    response = client.put('/api/profile', json={
        'height': 175, 'age': 28, 'gender': 'male',
        'activity_level': 'moderately_active', 'goal_type': 'build_muscle',
    })
    assert response.status_code == 200, response.get_json()
    incomplete = target(client, REST_DATE)
    assert incomplete['ready'] is False
    assert incomplete['missing'] == ['weight']

    weight(client, '2026-12-17', 66)
    complete = target(client, REST_DATE)
    assert complete['ready'] is True
    assert complete['basis']['weight_kg'] == 66
    assert complete['basis']['weight_source'] == 'weight_log'
    assert complete['basis']['weight_date'] == '2026-12-17'
    assert complete['target']['protein_g'] == round(66 * 1.6)


def test_rest_day_is_not_mistaken_for_a_training_day_or_empty_plan(client):
    complete_profile(client)
    make_plan(client)
    coach = client.get(f'/api/coach/today?date={REST_DATE}').get_json()['data']
    assert coach['availability']['plan_today'] == 'rest'
    assert coach['plan_today']['is_planned'] is False
    assert '休息日' in coach['advice']['text']
    assert '今天还没有训练记录' not in coach['advice']['text']
    assert coach['training']['today']['count'] == 0

    assert coach['availability']['recovery'] == 'not_assessed'
    assert coach['recovery']['status'] == 'not_assessed'
    assert coach['recovery']['label'] == '暂未评估'
    assert set(coach['recovery']['missing_inputs']) == {'sleep', 'fatigue', 'soreness', 'recent_load'}

    other = register_client()
    complete_profile(other)
    no_plan = other.get(f'/api/coach/today?date={REST_DATE}').get_json()['data']
    assert no_plan['availability']['plan_today'] == 'empty'
    assert no_plan['plan_today'] is None
    assert '休息日' not in no_plan['advice']['text']


def test_a_plan_without_days_is_treated_as_missing_schedule(client):
    complete_profile(client)
    make_plan(client)
    user_id = client.get('/api/auth/me').get_json()['user']['id']
    with app.app_context():
        row = TrainingPlan.query.filter_by(user_id=user_id).first()
        row.content = {'name': '空计划', 'days': []}
        db.session.commit()
    data = client.get(f'/api/coach/today?date={TRAIN_DATE}').get_json()['data']
    assert data['plan_today'] is None
    assert data['availability']['plan_today'] == 'empty'


def test_todays_training_log_is_acknowledged_without_a_plan(client):
    complete_profile(client)
    saved = client.post('/api/training-log', json={
        'date': REST_DATE, 'exercise_name': '今天的手记训练', 'duration': 10, 'source': 'manual',
    })
    assert saved.status_code == 201, saved.get_json()
    coach = client.get(f'/api/coach/today?date={REST_DATE}').get_json()['data']
    assert '今天已记录 1 次训练' in coach['advice']['text']
    assert '今天还没有训练记录' not in coach['advice']['text']


def test_recovery_date_account_and_deletion(client):
    path = f'/api/coach/recovery?date={REST_DATE}'
    today = f'/api/coach/today?date={REST_DATE}'
    values = {'sleep': 7.5, 'fatigue': 0, 'soreness': None}
    assert app.test_client().put(path, json=values).status_code == 401
    assert client.put(path, json=values, headers={'X-FitMind-Account': 'wrong'}).status_code == 409
    assert client.put(path, json=values).status_code == 200
    recovery = client.get(today).get_json()['data']['recovery']
    assert recovery['inputs'] == values
    assert recovery['missing_inputs'] == ['soreness', 'recent_load']
    other = register_client()
    assert not other.get(today).get_json()['data']['recovery']['recorded']
    assert not client.get(f'/api/coach/today?date={TRAIN_DATE}').get_json()['data']['recovery']['recorded']
    assert other.put(path, json=values).status_code == 200
    values['soreness'] = 3
    for _ in range(2):
        assert client.put(path, json=values).status_code == 200
    assert client.get(today).get_json()['data']['recovery']['inputs'] == values
    deletion = client.delete('/api/account/data', json={'password': 'secret123'})
    assert deletion.get_json()['deleted']['recovery_log'] == 1
    assert not client.get(today).get_json()['data']['recovery']['recorded']
    assert other.get(today).get_json()['data']['recovery']['inputs']['soreness'] is None
    assert other.get(today).get_json()['data']['recovery']['recorded']


def test_recovery_uses_only_seven_previous_days_and_stays_unassessed(client):
    for day, minutes in [('2026-12-09', 80), ('2026-12-10', 10), (TRAIN_DATE, 20),
                         (REST_DATE, 40), ('2026-12-18', 60)]:
        assert client.post('/api/training-log', json={
            'date': day, 'exercise_name': '测试训练', 'duration': minutes,
        }).status_code == 201
    values = {'sleep': 0, 'fatigue': 10, 'soreness': 0}
    assert client.put(f'/api/coach/recovery?date={REST_DATE}', json=values).status_code == 200
    coach = client.get(f'/api/coach/today?date={REST_DATE}').get_json()['data']
    recovery = coach['recovery']
    assert recovery['recent_training_minutes'] == 30
    assert recovery['status'] == 'not_assessed'
    assert recovery['missing_inputs'] == []
    assert coach['training']['last_session']['date'] == REST_DATE
    assert {'source': 'recovery.self_report', 'date': REST_DATE} in coach['evidence']


def test_invalid_recovery_cannot_replace_saved_values(client):
    path = f'/api/coach/recovery?date={REST_DATE}'
    values = {'sleep': 8, 'fatigue': 1, 'soreness': 2}
    assert client.put(path, json=values).status_code == 200
    for invalid in ([], {}, dict.fromkeys(values), {**values, 'sleep': 25},
                    {**values, 'soreness': -1}, {**values, 'fatigue': True},
                    {**values, 'fatigue': 1.5}, {**values, 'user_id': 2}):
        assert client.put(path, json=invalid).status_code == 400
    for day in ('', '2026-02-30', '9999-12-31'):
        assert client.put(f'/api/coach/recovery?date={day}', json=values).status_code == 400
    assert client.get(f'/api/coach/today?date={REST_DATE}').get_json()['data']['recovery']['inputs'] == values


def test_personal_recovery_compares_only_eligible_days_and_own_data(client):
    def self_report(who, day, sleep, fatigue, soreness):
        res = who.put(f'/api/coach/recovery?date={day}',
                      json=dict(sleep=sleep, fatigue=fatigue, soreness=soreness))
        assert res.status_code == 200

    compare = f'/api/coach/today?date={REST_DATE}'
    other = register_client()
    self_report(other, '2026-12-12', 23, 10, 10)
    self_report(client, '2026-11-18', 24, 10, 10)
    self_report(client, '2026-11-19', 4, 0, None)
    for i in range(6):
        self_report(client, f'2026-12-{10+i}', 5+i, i+1, 0)
    self_report(client, '2026-12-18', 22, 10, 10)
    self_report(client, REST_DATE, 6, 3, 0)

    for day, duration in [('2026-12-10', 10), ('2026-12-10', 15), ('2026-12-14', 20),
                          ('2026-12-09', 80), (REST_DATE, 90)]:
        assert client.post('/api/training-log', json={
            'date': day, 'exercise_name': '测试训练', 'duration': duration,
        }).status_code == 201
    coach = client.get(compare).get_json()['data']
    assert coach['recovery']['status'] == 'not_assessed'
    context = coach['recovery']['personal_context']
    history = context['self_report']
    assert (history['from'], history['before']) == ('2026-11-19', REST_DATE)
    assert history['metrics'] == {
        'sleep': {'observations': 7, 'median': 7, 'difference': -1},
        'fatigue': {'observations': 7, 'median': 3, 'difference': 0},
        'soreness': {'observations': 6, 'median': None, 'difference': None},
    }
    assert context['training'] == {
        'from': '2026-12-10', 'before': REST_DATE, 'sessions': 3, 'active_days': 2, 'minutes': 45,
    }
    assert {'source': 'recovery.personal_history', 'from': '2026-11-19', 'before': REST_DATE} in coach['evidence']
    assert other.get(compare).get_json()['data']['recovery']['personal_context']['training']['minutes'] is None

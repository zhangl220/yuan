"""Manual meal write, history, totals and coach share the same nutrition basis."""
import pytest

from datetime import date

from app import User, app, db, limiter
from backend.models.food import FoodDB
from backend.models.records import MealLog
from test_coach_today import complete_profile, register_client

DAY = '2026-12-16'
FIELDS = ('calories', 'protein', 'carbs', 'fat')


@pytest.fixture
def client(monkeypatch):
    monkeypatch.setattr(limiter, 'enabled', False)
    with app.app_context():
        db.create_all()
        db.session.add(FoodDB(
            dish_name='回归测试熟食', nutrition_data={
                'source': 'test_fixture', 'version': '1', 'preparation': 'cooked',
                'per_100g': dict(zip(FIELDS, (123, 8, 20, 0))),
            },
        ))
        db.session.commit()
        yield register_client()
        FoodDB.query.filter_by(dish_name='回归测试熟食').delete()
        db.session.commit()


def record(client, amount, token, name='回归测试熟食'):
    result = client.post('/api/meal-log/quick', json={
        'date': DAY, 'meal_type': 'lunch', 'food_name': name,
        'amount': amount, 'client_id': token, 'source': 'manual',
    })
    assert result.status_code in (200, 201), result.get_json()
    return result.get_json()


def test_weight_scaling_history_and_coach(client):
    complete_profile(client)
    small = record(client, '10g', 'meal-test-01')['data']
    large = record(client, '0.5千克', 'meal-test-02')['data']
    for field in FIELDS:
        assert large[field] == pytest.approx(small[field] * 50)
    assert small['calories'] == 12.3
    assert small['fat'] == 0
    assert large['nutrition_reference']['preparation'] == 'cooked'
    assert large['nutrition_reference']['edible_grams'] == 500
    retry = record(client, '100g', 'meal-test-02')
    assert retry['duplicate'] and retry['data']['id'] == large['id']

    daily = client.get(f'/api/nutrition/today?date={DAY}').get_json()['data']
    history = client.get(f'/api/meal-log/history?end_date={DAY}').get_json()['data']
    assert daily['totals']['meal_count'] == 2
    assert daily['totals']['calories'] == 627.3
    assert history['summary']['total_calories'] == 627.3
    coach = client.get(f'/api/coach/today?date={DAY}').get_json()['data']
    assert '627 千卡' in coach['advice']['text']


def test_unknown_food_and_units_remain_unquantified(client):
    complete_profile(client)
    unknown = record(client, '50g', 'meal-test-03', '未收录的混合餐')['data']
    portion = record(client, '1碗', 'meal-test-04')['data']
    invalid = record(client, '-10g', 'meal-test-05')['data']
    for item in (unknown, portion, invalid):
        assert all(item[field] is None for field in FIELDS)
        assert item['nutrition_reference']['status'] != 'matched'
    daily = client.get(f'/api/nutrition/today?date={DAY}').get_json()['data']
    assert daily['totals']['nutrition_pending_count'] == 3
    assert daily['progress'] is None
    coach = client.get(f'/api/coach/today?date={DAY}').get_json()['data']
    assert '待核对' in coach['advice']['text']
    assert '千卡' not in coach['advice']['text']


def test_existing_food_catalog_distinguishes_rice_and_cucumber(client):
    rice = record(client, '10g', 'meal-test-06', '米饭')['data']
    cucumber = record(client, '50g', 'meal-test-07', '黄瓜')['data']
    assert rice['calories'] == 11.6
    assert rice['nutrition_reference']['preparation'] == 'cooked'
    assert cucumber['calories'] == 8
    assert cucumber['nutrition_reference']['preparation'] == 'raw'


def test_historical_values_remain_stored_but_are_not_used_as_intake(client):
    with client.session_transaction() as session:
        user_id = int(session['_user_id'].split(':')[1])
    old_rows = [
        MealLog(user_id=user_id, date=date.fromisoformat(DAY), meal_type='lunch', calories=200,
                analysis_result={'confidence': 'local_estimate'}),
        MealLog(user_id=user_id, date=date.fromisoformat(DAY), meal_type='lunch', calories=200),
    ]
    db.session.add_all(old_rows)
    db.session.commit()
    history = client.get(f'/api/meal-log/history?end_date={DAY}').get_json()['data']
    assert {row['nutrition_reference']['status'] for row in history['records']} == {'legacy_fallback', 'legacy_unknown'}
    assert all(row['calories'] is None and row['legacy_nutrition']['calories'] == 200 for row in history['records'])
    assert history['summary']['total_calories'] == 0
    assert history['summary']['nutrition_pending_count'] == 2
    assert all(row.calories == 200 for row in old_rows)

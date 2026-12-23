from datetime import date, timedelta
import pytest
from app import app, db, limiter
from test_coach_today import register_client

URL = '/api/nutrition/cycle'
PLAN = dict(action='apply', start=date.today().isoformat(), pattern=['low', 'mid', 'high'],
            protein_g=100, fat_g=60, carbs_g=dict(low=160, mid=200, high=240))


@pytest.fixture
def client(monkeypatch):
    monkeypatch.setattr(limiter, 'enabled', False)
    with app.app_context():
        db.create_all()
    return register_client()


def day(offset):
    return (date.today() + timedelta(days=offset)).isoformat()


def target(client, offset=0):
    return client.get('/api/nutrition/target?date=' + day(offset)).get_json()['data']


def test_cycle_target_precedence_and_account_boundary(client):
    assert client.post(URL, json=PLAN).status_code == 200
    assert target(client)['target']['calories'] == 1580
    assert target(client, 1)['target']['carbs_g'] == 200
    assert target(client, 3)['target']['carbs_g'] == 160
    assert not target(client, -1)['ready']
    assert not target(register_client())['ready']
    override = dict(action='day', protein_g=90, fat_g=50, carbs_g=190)
    assert client.post(URL, json=override).status_code == 200
    doc = client.get('/api/nutrition/today?date=' + day(0)).get_json()['data']
    assert doc['target']['target']['calories'] == 1570
    assert doc['target']['basis']['source'] == 'day'
    assert target(client, 1)['basis']['source'] == 'cycle'
    assert client.post(URL, json={'action':'clear_day'}).status_code == 200
    assert target(client)['target']['carbs_g'] == 160
    assert client.post(URL, json={'action':'pause'}).status_code == 200
    assert not target(client)['ready']
    assert client.post(URL, json={'action':'undo'}).status_code == 200
    assert target(client)['ready']


def test_invalid_cycle_never_overwrites(client):
    for bad in [dict(start=day(-1)), dict(pattern=[]), dict(pattern=['bad']), dict(fat_g=True),
                dict(carbs_g=dict(low=200,mid=100,high=300)), dict(protein_g=-1),dict(protein_g=20000)]:
        assert client.post(URL, json={**PLAN, **bad}).status_code == 400
    assert not target(client)['ready']
    assert client.post(URL, json={**PLAN,'start':day(2)}).status_code == 200
    assert not target(client)['ready']
    assert target(client,2)['target']['carbs_g']==160


def test_real_meal_and_cycle_share_macro_units_and_delete(client):
    assert client.post(URL, json=PLAN).status_code == 200
    from backend.services.meal_catalog import catalog
    token = catalog()['version']
    result = client.post('/api/meal-log/quick', json=dict(
        catalog_id='fw-878ca842dc77fffe', catalog_version=token, date=day(0),
        meal_type='dinner', amount='100g'))
    assert result.status_code == 201
    doc = client.get('/api/nutrition/today?date=' + day(0)).get_json()['data']
    assert doc['progress']['protein_pct'] == 2.6
    assert doc['progress']['carbs_pct'] == 16.2
    assert doc['progress']['fat_pct'] == 0.5
    assert client.delete('/api/account/data', json={'password':'secret123'}).get_json()['deleted']['diet_revisions'] == 1
    assert not target(client)['ready']


def test_later_plan_does_not_rewrite_historical_target(client):
    from backend.services import diet_cycle
    from flask_login import current_user
    with client:
        client.get(URL)
        uid = current_user.id
        yesterday = date.today() - timedelta(days=1)
        diet_cycle.revise(uid, yesterday, {**PLAN, 'start': yesterday.isoformat()})
    assert client.post(URL, json={**PLAN, 'protein_g':120}).status_code == 200
    assert target(client)['target']['protein_g'] == 120
    assert target(client,-1)['target']['protein_g'] == 100

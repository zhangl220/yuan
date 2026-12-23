import pytest
from app import app, db, limiter
from test_coach_today import register_client

DAY = '2026-12-16'


@pytest.fixture
def client(monkeypatch):
    monkeypatch.setattr(limiter, 'enabled', False)
    with app.app_context():
        db.create_all()
    return register_client()


def test_recipe_portions_and_retries(client):
    info = client.get('/api/recipes/breakfast').get_json()
    payload = dict(catalog_id='breakfast', catalog_version=info['version'], amount='0.5份',
                   meal_type='snack', date=DAY, client_id='catalog-recipe-01', calories=999)
    url = '/api/meal-log/quick'
    result = client.post(url, json=payload).get_json()['data']
    assert result['food_name'] == '鸡蛋蔬菜沙拉'
    assert result['calories'] == 52.25
    assert result['nutrition_reference']['components'][0]['grams'] == 25
    assert client.post(url, json=payload).get_json()['duplicate']
    history = client.get('/api/meal-log/history?end_date=' + DAY).get_json()['data']
    assert history['summary']['total_calories'] == 52.25
    del payload['client_id']
    for change in [dict(amount='100g'), dict(amount='0份'), dict(catalog_id='bad'),
                   dict(catalog_version='expired'), dict(amount='NaN份')]:
        assert client.post(url, json={**payload, **change}).status_code == 400


def test_food_version_and_search(client):
    info = client.get('/api/foods?q=mifan&group=谷物&limit=1').get_json()
    food = info['data'][0]
    result = client.post('/api/meal-log/quick', json=dict(
        catalog_id=food['id'], catalog_version=info['version'], amount='150g',
        date=DAY, meal_type='dinner', food_name='不能覆盖食物名称')).get_json()['data']
    assert result['food_name'] == food['name']
    assert result['calories'] == 174
    assert result['nutrition_reference']['components'][0]['group'] == '谷物'
    assert client.get('/api/foods/nothing').status_code == 404


def test_source_coverage(client):
    from backend.services.meal_catalog import catalog
    data = catalog()
    assert set(data['groups']) <= {f['group'] for f in data['foods'].values()}
    row = client.post('/api/meal-log/quick', json=dict(
        catalog_id='usda-171413', catalog_version=data['version'], amount='5g',
        date=DAY, meal_type='dinner')).get_json()['data']
    assert row['calories'] == 44.2
    assert row['nutrition_reference']['source'] == 'usda_sr_legacy'


def test_snapshot_edit_delete_and_ownership(client):
    info = client.get('/api/recipes/breakfast').get_json()
    payload = dict(catalog_id='breakfast', catalog_version=info['version'], amount='0.5份',
                   meal_type='snack', date=DAY, client_id='catalog-edit-01')
    row = client.post('/api/meal-log/quick', json=payload).get_json()['data']
    url = '/api/meal-log/' + str(row['id'])
    other = register_client()
    assert other.patch(url, json={'amount': '2份'}).status_code == 404
    assert other.delete(url).status_code == 404
    assert client.patch(url, json={'amount': '20g'}).status_code == 400
    updated = client.patch(url, json={'amount': '2份', 'meal_type': 'breakfast'}).get_json()['data']
    assert updated['meal_type'] == 'breakfast'
    assert updated['calories'] == 209
    assert updated['nutrition_reference']['components'][0]['grams'] == 100
    assert client.post('/api/meal-log/quick', json=payload).get_json()['duplicate']
    assert client.delete(url).status_code == 200
    assert client.get('/api/meal-log/history?end_date=' + DAY).get_json()['data']['records'] == []


def test_signed_photo_catalog_correction_and_addition(client):
    from itsdangerous import URLSafeTimedSerializer
    from backend.services.meal_catalog import catalog

    with client.session_transaction() as session:
        session['mixed_food_nonce'] = 'fixture-nonce'
    analysis = dict(analysis_id='photo-fixture', meal_name='测试餐', provider='fixture', components=[
        dict(id='c1', name='米', grams=150, grams_min=135, grams_max=165, inferred=False)])
    token = URLSafeTimedSerializer(app.config['SECRET_KEY'], salt='mixed-food-v1').dumps(
        dict(analysis=analysis, nonce='fixture-nonce'))
    url = '/api/food/mixed-rematch'
    payload = dict(analysis_token=token, component_id='c1', catalog_id='fw-878ca842dc77fffe',
                   catalog_version=catalog()['version'], name='米饭', per100g={'calories': 999})
    assert client.post(url, json={**payload, 'catalog_version': 'stale'}).status_code == 400
    assert client.post(url, json={**payload, 'catalog_version': 'dae6582b0ad93c07'}).status_code == 200
    fixed = client.post(url, json=payload).get_json()['data']
    assert fixed['component']['per100g']['calories'] == 116
    payload.update(analysis_token=fixed['analysis_token'], catalog_id='usda-171413', add=True, grams=5)
    del payload['component_id']
    added = client.post(url, json=payload).get_json()['data']
    assert not added['component'].get('visual')
    save = dict(analysis_token=added['analysis_token'], consumed_percent=50, meal_type='lunch', date=DAY)
    response = client.post('/api/food/mixed-save', json=save)
    assert response.status_code in (200, 201), response.get_json()
    client.post('/api/food/mixed-save', json=save)
    rows = client.get('/api/meal-log/history?end_date=' + DAY).get_json()['data']['records']
    assert len(rows) == 1
    assert rows[0]['calories'] == 109
    parts = rows[0]['mixed_food']['components']
    assert parts[1]['consumed_grams'] == 2.5
    assert parts[1]['nutrition_provenance']['food_id'] == 'usda-171413'


def test_catalog_upgrade(client):
    url = '/api/meal-log/quick'
    old = dict(catalog_id='breakfast', catalog_version='dae6582b0ad93c07',
               amount='1份', meal_type='breakfast', date=DAY, client_id='before-upgrade-001')
    assert client.post(url, json=old).get_json()['data']['calories'] == 104.5
    new = dict(old, catalog_id='oats', client_id='after-upgrade-002')
    assert client.post(url, json=new).status_code == 400
    new['catalog_version'] = client.get('/api/recipes/oats').get_json()['version']
    result = client.post(url, json=new).get_json()['data']
    assert len(result['nutrition_reference']['components']) == 3
    assert result['food_name'] == '香蕉牛奶燕麦'
    assert result['nutrition_reference']['source'] == 'mixed-catalog'


def test_private_food_versions_and_snapshot(client):
    other = register_client()
    url = '/api/my-foods'
    draft = dict(name='无糖酸奶', group='奶', prep='包装标示',
                 per100=dict(calories=80, protein=5, carbs=6, fat=4))
    assert app.test_client().get(url).status_code == 401
    for bad in [-1, 101, True, None, '7', float('nan')]:
        assert client.post(url, json={**draft, 'per100': {**draft['per100'], 'protein': bad}}).status_code == 400
    food = client.post(url, json=draft).get_json()['data']
    path = url + '/' + food['id']
    assert other.get(url).get_json()['data'] == []
    assert client.get('/api/foods/' + food['id']).status_code == 404
    edit = {**draft, 'version': food['version'], 'per100': {**draft['per100'], 'calories': 90}}
    assert other.put(path, json=edit).status_code == 404
    assert other.delete(path, json=edit).status_code == 404
    log = dict(catalog_id=food['id'], catalog_version=food['version'], amount='150g',
               date=DAY, meal_type='snack', calories=999, food_name='不可替换')
    quick = '/api/meal-log/quick'
    assert other.post(quick, json=log).status_code == 400
    old = client.post(quick, json=log).get_json()['data']
    assert old['calories'] == 120 and old['food_name'] == draft['name']
    new = client.put(path, json=edit).get_json()['data']
    assert client.put(path, json=edit).status_code == 409
    assert client.post(quick, json=log).status_code == 400
    log['catalog_version'] = new['version']
    assert client.post(quick, json=log).get_json()['data']['calories'] == 135
    assert client.delete(path, json=edit).status_code == 409
    assert client.delete(path, json={'version': new['version']}).status_code == 200
    assert client.post(quick, json=log).status_code == 400
    response = client.patch('/api/meal-log/' + str(old['id']), json={'amount':'200g'})
    assert response.status_code == 200
    records = client.get('/api/meal-log/history?end_date='+DAY).get_json()['data']['records']
    assert sorted(row['calories'] for row in records) == [135,160]
    client.post(url, json=draft)
    other.post(url, json=draft)
    assert client.delete('/api/account/data', json={'password':'secret123'}).status_code == 200
    assert client.get(url).get_json()['data'] == []
    assert len(other.get(url).get_json()['data']) == 1

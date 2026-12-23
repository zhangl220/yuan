"""B03 food candidates: aliases, raw/cooked separation and source provenance."""
import os

import pytest
from itsdangerous import URLSafeTimedSerializer

os.environ.setdefault('PYTHON_DOTENV_DISABLED', '1')
os.environ.setdefault('DATABASE_URL', 'sqlite:///:memory:')

from app import app, db, limiter
from backend.services.food_catalog import (
    _build_match_entries_for_food_recognition,
    dedupe_food_candidates,
    ensure_exercise_food_seed_data,
)
from backend.services.nutrition import calculate_manual_meal
from backend.services.usda_food_catalog import load_usda_food_entries
from mixed_food_analysis import (
    apply_local_nutrition,
    match_food_reference,
    match_food_reference_details,
)
from test_coach_today import register_client


@pytest.fixture
def client(monkeypatch):
    monkeypatch.setattr(limiter, 'enabled', False)
    with app.app_context():
        db.create_all()
        ensure_exercise_food_seed_data()
    return register_client()


def test_usda_index_keeps_fdc_ids_units_and_does_not_add_kj():
    entries = load_usda_food_entries()
    assert len(entries) == 5
    assert {entry['source_record_id'] if 'source_record_id' in entry else entry['food_id'] for entry in entries} == {
        'usda:168930', 'usda:168931', 'usda:168932', 'usda:168409', 'usda:169225',
    }
    by_id = {entry['food_id']: entry for entry in entries}
    assert by_id['usda:168930']['nutrition_data']['per_100g'] == {
        'calories': 130.0, 'protein': 2.38, 'fat': 0.21, 'carbs': 28.59,
    }
    assert by_id['usda:168931']['nutrition_data']['per_100g'] == {
        'calories': 358.0, 'protein': 6.5, 'fat': 0.52, 'carbs': 79.15,
    }
    assert by_id['usda:168409']['nutrition_data']['per_100g']['calories'] == 15.0
    assert by_id['usda:169225']['nutrition_data']['per_100g']['calories'] == 10.0
    for entry in entries:
        data = entry['nutrition_data']
        assert entry['source'] == 'usda_sr_legacy'
        assert entry['source_version'] == 'FoodData_Central_csv_2026-10-29'
        assert data['nutrient_ids'] == {'calories': '1008', 'protein': '1003', 'fat': '1004', 'carbs': '1005'}
        assert data['ignored_energy_id'] == '1062'
        assert entry['preparation'] in ('raw', 'cooked')
        assert entry['aliases']


def test_candidate_dedupe_keeps_different_preparations_and_drops_duplicates():
    def row(name, preparation=None, calories=100):
        item = {'dish_name': name, 'name': name, 'calories_per_100g': calories,
                'protein': 1, 'fat': 1, 'carbs': 1}
        if preparation:
            item['preparation'] = preparation
        return item

    rows = [
        row('测试米饭', 'raw', 358), row('测试米饭', 'cooked', 130),
        row('测试米饭', 'raw', 999), row('测试米饭', None, 500),
        row('测试馒头', None, 223), row('测试馒头', 'cooked', 230), row('', None, 1),
    ]
    merged = dedupe_food_candidates(rows)
    assert [(item['dish_name'], item.get('preparation'), item['calories_per_100g']) for item in merged] == [
        ('测试米饭', 'raw', 358), ('测试米饭', 'cooked', 130), ('测试馒头', None, 223),
    ]


def test_candidate_builder_reaches_foodwake_and_usda_and_resolves_nested_fooddb():
    with app.app_context():
        db.create_all()
        ensure_exercise_food_seed_data()
        entries = _build_match_entries_for_food_recognition()
    assert len(entries) >= 1265
    assert any(item.get('source') == 'foodwake-local' and item.get('dish_name') == '香雪酒' for item in entries)
    usda = [item for item in entries if item.get('source') == 'usda_sr_legacy']
    assert len(usda) == 5
    # The same name is unique after merge; raw and cooked USDA rows have distinct labels/preparations.
    names = [item['dish_name'] for item in entries]
    assert len(names) == len(set(names))
    # A FoodDB-shaped nested per_100g row used to make every FoodDB rematch fail.
    nested = {
        'dish_name': '回归测试熟食', 'aliases': [],
        'nutrition_data': {'per_100g': {'calories': 123, 'protein': 8, 'fat': 0, 'carbs': 20}, 'source': 'curated'},
    }
    details = match_food_reference_details('回归测试熟食', [nested])
    assert details['per100g'] == {'calories': 123.0, 'protein': 8.0, 'carbs': 20.0, 'fat': 0.0}


def test_curated_chinese_aliases_resolve_raw_and_cooked_entries_with_their_sources():
    entries = load_usda_food_entries()
    cases = {
        'USDA白米（短粒生）': ('usda:168931', 358.0, 'raw'),
        '白米饭（USDA短粒熟）': ('usda:168932', 130.0, 'cooked'),
        '带皮黄瓜': ('usda:168409', 15.0, 'raw'),
        '去皮黄瓜': ('usda:169225', 10.0, 'raw'),
    }
    for query, (food_id, calories, preparation) in cases.items():
        result = match_food_reference_details(query, entries)
        assert result['food_id'] == food_id
        assert result['per100g']['calories'] == calories
        assert result['preparation'] == preparation
        assert result['source_version'] == 'FoodData_Central_csv_2026-10-29'
    label, nutrients = match_food_reference('USDA白米饭（中粒熟）', entries)
    assert label == 'USDA白米饭（中粒熟）'
    assert nutrients['calories'] == 130.0


def test_exact_alias_in_raw_state_can_use_local_database_but_unknown_does_not():
    analysis = {'components': [
        {'name': '去皮黄瓜', 'cooking_method': '生', 'per100g': {'calories': 1, 'protein': 1, 'carbs': 1, 'fat': 1}},
        {'name': '带皮黄瓜', 'cooking_method': '煎', 'per100g': {'calories': 1, 'protein': 1, 'carbs': 1, 'fat': 1}},
    ]}
    apply_local_nutrition(analysis, load_usda_food_entries())
    assert analysis['components'][0]['per100g']['calories'] == 10.0
    assert analysis['components'][0]['nutrition_reference'] == 'USDA黄瓜（去皮生）'
    assert analysis['components'][0]['nutrition_provenance']['food_id'] == 'usda:169225'
    assert analysis['components'][1]['per100g']['calories'] == 1


def test_manual_quick_meal_uses_traceable_usda_aliases_and_keeps_existing_rice_cucumber(client):
    def record(amount, token, name):
        response = client.post('/api/meal-log/quick', json={
            'date': '2026-12-16', 'meal_type': 'lunch', 'food_name': name,
            'amount': amount, 'client_id': token, 'source': 'manual',
        })
        assert response.status_code in (200, 201), response.get_json()
        return response.get_json()['data']

    peeled = record('50g', 'b03-meal-01', '去皮黄瓜')
    assert peeled['calories'] == 5.0
    assert peeled['nutrition_reference']['status'] == 'matched'
    assert peeled['nutrition_reference']['food_id'] == 'usda:169225'
    assert peeled['nutrition_reference']['source'] == 'usda_sr_legacy'
    assert peeled['nutrition_reference']['source_version'] == 'FoodData_Central_csv_2026-10-29'
    assert peeled['nutrition_reference']['preparation'] == 'raw'

    raw = record('10g', 'b03-meal-02', '短粒生白米')
    assert raw['calories'] == 35.8
    assert raw['nutrition_reference']['food_id'] == 'usda:168931'
    cooked = record('10g', 'b03-meal-03', 'USDA白米饭（短粒熟）')
    assert cooked['calories'] == 13.0
    assert cooked['nutrition_reference']['food_id'] == 'usda:168932'

    # A01's accepted generic rice/cucumber values are not hijacked by USDA aliases.
    rice = record('10g', 'b03-meal-04', '米饭')
    assert rice['calories'] == 11.6
    cucumber = record('50g', 'b03-meal-05', '黄瓜')
    assert cucumber['calories'] == 8.0


def test_rematch_response_carries_preparation_and_provenance(client):
    nonce = 'b03-nonce'
    analysis = {
        'analysis_id': 'b03-analysis', 'meal_name': '测试餐',
        'components': [{'id': 'c1', 'name': '去皮黄瓜', 'cooking_method': '生',
                        'per100g': {'calories': 1, 'protein': 1, 'carbs': 1, 'fat': 1}}],
    }
    token = URLSafeTimedSerializer(app.config['SECRET_KEY'], salt='mixed-food-v1').dumps(
        {'analysis': analysis, 'nonce': nonce})
    with client.session_transaction() as session:
        session['mixed_food_nonce'] = nonce
    response = client.post('/api/food/mixed-rematch', json={
        'analysis_token': token, 'component_id': 'c1', 'name': 'USDA黄瓜（去皮生）',
    })
    assert response.status_code == 200, response.get_json()
    component = response.get_json()['data']['component']
    assert component['name'] == 'USDA黄瓜（去皮生）'
    assert component['nutrition_source'] == 'local_database'
    assert component['nutrition_reference'] == 'USDA黄瓜（去皮生）'
    assert component['per100g']['calories'] == 10.0
    assert component['nutrition_provenance']['source'] == 'USDA FoodData Central · SR Legacy'
    assert component['nutrition_provenance']['source_record_id'] == '169225'
    assert component['nutrition_provenance']['preparation'] == 'raw'

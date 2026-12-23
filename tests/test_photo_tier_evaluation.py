"""B04 layered photo evaluation: paired conditions, strata and failure list."""
import csv
import json
import subprocess
import sys
from pathlib import Path

import pytest

from scripts.evaluate_photo_tiers import evaluate_tiers


def write_fixture(tmp_path):
    columns = [
        'dish_id', 'split', 'stratum', 'recipe_group_id', 'total_mass_g', 'total_calories',
        'components_json', 'major_ids_json',
    ]
    rows = [
        {'dish_id': 'h1', 'split': 'held_out', 'stratum': '主食', 'recipe_group_id': 'g1',
         'total_mass_g': 100, 'total_calories': 200, 'components_json': '{"a":70,"b":30}',
         'major_ids_json': '["a","b"]'},
        {'dish_id': 'h2', 'split': 'held_out', 'stratum': '蔬菜', 'recipe_group_id': 'g2',
         'total_mass_g': 100, 'total_calories': 100, 'components_json': '{"c":100}',
         'major_ids_json': '["c"]'},
        {'dish_id': 'h3', 'split': 'held_out', 'stratum': '其他', 'recipe_group_id': 'g3',
         'total_mass_g': 100, 'total_calories': 100, 'components_json': '{"e":100}',
         'major_ids_json': '["e"]'},
        {'dish_id': 'dev1', 'split': 'development', 'stratum': '主食', 'recipe_group_id': 'g4',
         'total_mass_g': 100, 'total_calories': 100, 'components_json': '{"z":100}',
         'major_ids_json': '["z"]'},
    ]
    manifest = tmp_path / 'manifest.csv'
    with manifest.open('w', encoding='utf-8', newline='') as target:
        writer = csv.DictWriter(target, fieldnames=columns, lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)
    predictions = tmp_path / 'predictions.jsonl'
    rows = [
        {'dish_id': 'h1', 'conditions': {
            'photo': {'status': 'completed', 'total_g': 110, 'components_g': {'a': 80, 'b': 30}, 'seconds': 8, 'kcal': 230},
            'quick': {'status': 'completed', 'total_g': 98, 'components_g': {'a': 70, 'b': 28}, 'seconds': 20, 'kcal': 190},
            '3d': {'status': 'completed', 'total_g': 100, 'components_g': {'a': 70, 'b': 30}, 'seconds': 30, 'kcal': 200},
        }},
        {'dish_id': 'h2', 'conditions': {
            'photo': {'status': 'completed', 'total_g': 120, 'components_g': {'c': 110, 'd': 20}, 'seconds': 9, 'kcal': 90},
            'quick': {'status': 'failed', 'reason': '服务超时'},
            '3d': {'status': 'not_attempted', 'reason': '未进行'},
        }},
    ]
    predictions.write_text('\n'.join(json.dumps(row, ensure_ascii=False) for row in rows) + '\n', encoding='utf-8')
    return manifest, predictions


def test_layered_errors_are_computed_from_only_the_frozen_holdout(tmp_path):
    manifest, predictions = write_fixture(tmp_path)
    report = evaluate_tiers(manifest, predictions, 'held_out')
    assert report['manifest']['meals'] == 3
    assert report['predictions']['present'] == 2
    assert report['predictions']['missing'] == 1
    assert report['coverage'] == {'meals': 3, 'present': 2, 'not_provided': 1}
    assert report['paired_meals'] == 1
    photo = report['conditions']['photo']
    assert photo['outcomes'] == {'abandoned': 0, 'completed': 2, 'failed': 0, 'not_attempted': 1}
    assert photo['total_weight_abs_error_median_g'] == 15
    assert photo['total_weight_wmape'] == 0.15
    assert photo['ingredient_abs_error_median_g'] == 10
    assert photo['ingredient_wmape'] == 0.2
    assert photo['major_recall'] == 1.0
    assert photo['ingredient_precision'] == 0.75
    assert photo['ingredient_recall'] == 1.0
    assert photo['ingredient_f1'] == 0.857143
    assert photo['nutrition_reference_signed_error_median_kcal'] == 10
    assert photo['nutrition_reference_abs_error_median_kcal'] == 20
    assert photo['nutrition_reference_mae_kcal'] == 20
    assert photo['nutrition_reference_wmape'] == 0.133333
    assert report['conditions']['quick']['outcomes'] == {
        'abandoned': 0, 'completed': 1, 'failed': 1, 'not_attempted': 1,
    }
    assert report['conditions']['3d']['attempted'] == 1
    assert set(report['by_stratum']) == {'主食', '蔬菜', '其他'}
    assert report['by_stratum']['主食']['conditions']['photo']['total_weight_wmape'] == 0.1
    assert report['by_stratum']['蔬菜']['paired_meals'] == 0
    assert len(report['failure_list']) == 5
    assert {row['condition'] for row in report['failure_list']} == {'photo', 'quick', '3d'}
    assert any(row['reason'] == '未提供评测预测' for row in report['failure_list'])


def test_predictions_must_belong_to_the_requested_manifest_and_be_unique(tmp_path):
    manifest, predictions = write_fixture(tmp_path)
    bad = tmp_path / 'bad.jsonl'
    bad.write_text(json.dumps({'dish_id': 'dev1', 'conditions': {
        'photo': {'status': 'not_attempted', 'reason': 'x'},
    }}), encoding='utf-8')
    with pytest.raises(ValueError, match='不在所请求的冻结划分'):
        evaluate_tiers(manifest, bad, 'held_out')
    duplicate = tmp_path / 'duplicate.jsonl'
    line = json.dumps({'dish_id': 'h1', 'conditions': {
        'photo': {'status': 'not_attempted', 'reason': 'x'},
    }})
    duplicate.write_text(line + '\n' + line, encoding='utf-8')
    with pytest.raises(ValueError, match='预测重复'):
        evaluate_tiers(manifest, duplicate, 'held_out')
    unknown = tmp_path / 'unknown.jsonl'
    unknown.write_text(json.dumps({'dish_id': 'h1', 'conditions': {'guess': {'status': 'failed'}}}),
                       encoding='utf-8')
    with pytest.raises(ValueError, match='未知评测条件'):
        evaluate_tiers(manifest, unknown, 'held_out')


def test_cli_writes_machine_readable_layered_failure_report(tmp_path):
    manifest, predictions = write_fixture(tmp_path)
    output = tmp_path / 'report.json'
    repo = Path(__file__).resolve().parents[1]
    proc = subprocess.run([
        sys.executable, '-X', 'utf8', 'scripts/evaluate_photo_tiers.py',
        '--manifest', str(manifest), '--predictions', str(predictions), '--output', str(output),
    ], cwd=repo, text=True, capture_output=True, check=True)
    result = json.loads(proc.stdout)
    assert result['manifest']['meals'] == 3
    assert result['by_stratum']['主食']['conditions']['photo']['nutrition_reference_wmape'] == 0.15
    assert json.loads(output.read_text(encoding='utf-8')) == result

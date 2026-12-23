"""Evaluate photo estimates against a frozen Nutrition5k manifest.

Predictions are JSON objects per dish, using the same three conditions as the
canteen trial: photo (raw estimate), quick (user correction) and 3d (geometry
assisted correction). Missing conditions become not_attempted with a reason, so
they can never look like completed successful measurements.
"""
import argparse
import csv
import hashlib
import json
from collections import defaultdict
from pathlib import Path
import sys

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.evaluate_meal_calibration import CONDITIONS, evaluate, scalar  # noqa: E402


def sha256_file(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def load_manifest(path, split):
    with Path(path).open(encoding='utf-8-sig', newline='') as source:
        all_rows = list(csv.DictReader(source))
    required = {'dish_id', 'split', 'stratum', 'recipe_group_id', 'total_mass_g', 'total_calories',
                'components_json', 'major_ids_json'}
    if not all_rows or not required <= set(all_rows[0]):
        raise ValueError('冻结清单缺少必要列')
    rows, seen = [], set()
    for row in all_rows:
        if row.get('split') != split:
            continue
        dish_id = (row.get('dish_id') or '').strip()
        if not dish_id or not row.get('recipe_group_id', '').strip():
            raise ValueError('冻结清单缺少 dish_id 或 recipe_group_id')
        if dish_id in seen:
            raise ValueError(f'{dish_id}: 冻结清单出现重复 dish_id')
        seen.add(dish_id)
        if not scalar(float(row['total_mass_g'])) or float(row['total_mass_g']) <= 0:
            raise ValueError(f'{dish_id}: 参考总重无效')
        if not scalar(float(row['total_calories'])) or float(row['total_calories']) <= 0:
            raise ValueError(f'{dish_id}: 参考热量无效')
        try:
            components = json.loads(row['components_json'])
            major = json.loads(row['major_ids_json'])
        except (TypeError, ValueError) as error:
            raise ValueError(f'{dish_id}: 参考成分不是有效 JSON') from error
        if not isinstance(components, dict) or not components or any(
                not isinstance(key, str) or not scalar(float(grams)) or float(grams) <= 0
                for key, grams in components.items()):
            raise ValueError(f'{dish_id}: 参考成分重量无效')
        if not isinstance(major, list) or not set(major) <= set(components):
            raise ValueError(f'{dish_id}: 主要食材不是参考成分的子集')
        rows.append(row)
    if not rows:
        raise ValueError(f'冻结清单没有 {split} 数据')
    return rows


def load_predictions(path, allowed_ids):
    predictions = {}
    with Path(path).open(encoding='utf-8-sig') as source:
        for line_no, line in enumerate(source, 1):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError as error:
                raise ValueError(f'预测第 {line_no} 行不是有效 JSON') from error
            if not isinstance(row, dict):
                raise ValueError(f'预测第 {line_no} 行不是对象')
            dish_id = row.get('dish_id')
            if dish_id not in allowed_ids:
                raise ValueError(f'预测第 {line_no} 行的 dish_id 不在所请求的冻结划分中: {dish_id}')
            if dish_id in predictions:
                raise ValueError(f'{dish_id}: 预测重复')
            conditions = row.get('conditions')
            if not isinstance(conditions, dict):
                raise ValueError(f'{dish_id}: 缺少 conditions 对象')
            unknown = set(conditions) - set(CONDITIONS)
            if unknown:
                raise ValueError(f'{dish_id}: 未知评测条件 {sorted(unknown)}')
            predictions[dish_id] = conditions
    return predictions


def _prediction_result(result):
    if result is None:
        return {'status': 'not_attempted', 'reason': '未提供评测预测'}
    if not isinstance(result, dict):
        raise ValueError('每个评测条件必须是对象')
    allowed = {'status', 'total_g', 'components_g', 'seconds', 'kcal', 'reason'}
    return {key: result[key] for key in allowed if key in result}


def _to_meals(rows, predictions):
    meals, missing = [], []
    for row in rows:
        dish_id = row['dish_id']
        supplied = predictions.get(dish_id)
        if supplied is None:
            missing.append(dish_id)
            supplied = {}
        conditions = {mode: _prediction_result(supplied.get(mode)) for mode in CONDITIONS}
        meals.append({
            'meal_id': dish_id,
            'group_id': row['recipe_group_id'],
            'split': row['split'],
            'stratum': row['stratum'],
            'reference': {
                'total_g': float(row['total_mass_g']),
                'components_g': {key: float(value) for key, value in json.loads(row['components_json']).items()},
                'major_ids': json.loads(row['major_ids_json']),
                'nutrition_reference_kcal': float(row['total_calories']),
            },
            'conditions': conditions,
        })
    return meals, missing


def _failures(rows, meals, report):
    result = []
    by_id = {row['meal_id']: row for row in meals}
    for mode in CONDITIONS:
        for item in report['conditions'][mode]['incomplete']:
            row = by_id[item['meal_id']]
            result.append({
                'dish_id': item['meal_id'], 'condition': mode, 'status': item['status'],
                'reason': item['reason'], 'stratum': row['stratum'],
            })
    return result


def evaluate_tiers(manifest_path, predictions_path, split='held_out'):
    rows = load_manifest(manifest_path, split)
    allowed = {row['dish_id'] for row in rows}
    predictions = load_predictions(predictions_path, allowed)
    meals, missing = _to_meals(rows, predictions)
    report = evaluate(meals, split)
    by_stratum = {}
    for stratum in sorted({meal['stratum'] for meal in meals}):
        group = [meal for meal in meals if meal['stratum'] == stratum]
        if not group:
            continue
        summary = evaluate(group, split)
        by_stratum[stratum] = {
            'meals': summary['meals'], 'groups': summary['groups'],
            'conditions': summary['conditions'],
            'paired_meals': summary['paired_meals'],
            'paired_conditions': summary['paired_conditions'],
        }
    present = sorted(set(predictions))
    complete = sum(all(meal['conditions'][mode]['status'] == 'completed' for mode in CONDITIONS)
                   for meal in meals)
    return {
        'schema_version': 'photo-tier-evaluation-v1',
        'split': split,
        'manifest': {
            'file': str(Path(manifest_path).name), 'sha256': sha256_file(manifest_path),
            'meals': len(rows), 'recipe_groups': len({row['recipe_group_id'] for row in rows}),
        },
        'predictions': {
            'file': str(Path(predictions_path).name), 'sha256': sha256_file(predictions_path),
            'present': len(present), 'missing': len(missing),
            'missing_dish_ids_sample': missing[:20],
            'complete_all_three_conditions': complete,
        },
        'coverage': {'meals': len(rows), 'present': len(present), 'not_provided': len(missing)},
        'conditions': report['conditions'],
        'paired_meals': report['paired_meals'],
        'paired_conditions': report['paired_conditions'],
        'by_stratum': by_stratum,
        'failure_list': _failures(rows, meals, report),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--manifest', type=Path, required=True)
    parser.add_argument('--predictions', type=Path, required=True)
    parser.add_argument('--split', choices=('development', 'held_out'), default='held_out')
    parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    try:
        result = evaluate_tiers(args.manifest, args.predictions, args.split)
    except (ValueError, OSError) as error:
        parser.error(str(error))
    text = json.dumps(result, ensure_ascii=False, indent=2)
    if args.output:
        args.output.write_text(text + '\n', encoding='utf-8')
    print(text)


if __name__ == '__main__':
    main()

"""B04 frozen-split construction is deterministic and cannot leak recipe groups."""
import csv
import hashlib
import json
from pathlib import Path

from scripts.freeze_nutrition5k_split import build_frozen_manifests


def write_csv(path, columns, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('w', encoding='utf-8', newline='') as target:
        writer = csv.DictWriter(target, fieldnames=columns, lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)


def synthetic_nutrition5k(root):
    (root / 'dish_ids/splits').mkdir(parents=True)
    (root / 'dish_ids/splits/rgb_train_ids.txt').write_text('d1\nd2\nd3\nd4\nctrain\n', encoding='utf-8')
    (root / 'dish_ids/splits/rgb_test_ids.txt').write_text('h1\nh2\nctest\nh3\nh4\n', encoding='utf-8')
    images = root / 'imagery/overhead'
    images.mkdir(parents=True)
    for name in ('d1', 'd2', 'h1', 'h2'):
        (images / f'{name}.png').write_bytes(name.encode('utf-8'))

    def dish(dish_id, quality='', has_photo='True', path=None, category='测试类'):
        return {
            'dish_id': dish_id, 'quality_flag': quality, 'has_overhead_photo': has_photo,
            'photo_path': path if path is not None else f'imagery/overhead/{dish_id}.png',
            'auto_category': category, 'cafe': 'cafe1', 'total_mass_g': '100',
            'total_calories': '200', 'total_fat_g': '5', 'total_carb_g': '20', 'total_protein_g': '10',
            'num_ingredients': '2',
        }

    dishes = [
        dish('d1'), dish('d2'), dish('d3', quality='含未分类食材'),
        dish('d4', path='imagery/overhead/missing.png'), dish('ctrain', category='主食'),
        dish('h1', category='主食'), dish('h2', category='蔬菜'),
        dish('ctest', category='主食'), dish('h3', quality='总重与食材合计不符'),
        dish('h4', has_photo='False'),
    ]
    write_csv(root / 'derived/dishes_tagged.csv', list(dishes[0]), dishes)
    ingredients = []
    for dish_id, group in [('d1', [('x', 'potato', 60, 'veg'), ('y', 'beef', 40, 'meat')]),
                           ('d2', [('a', 'rice', 70, 'grain'), ('b', 'chicken', 30, 'meat')]),
                           ('h1', [('a', 'rice', 70, 'grain'), ('b', 'chicken', 30, 'meat')]),
                           ('h2', [('c', 'carrot', 80, 'veg'), ('d', 'oil', 20, 'oil')])]:
        for order, (key, name, grams, food_group) in enumerate(group, 1):
            ingredients.append({
                'dish_id': dish_id, 'ingr_id': key, 'name': name, 'grams': str(grams),
                'food_group': food_group, 'order': str(order),
            })
    write_csv(root / 'derived/ingredients_tagged.csv', list(ingredients[0]), ingredients)
    candidates = root / 'candidate50.csv'
    write_csv(candidates, ['dish_id'], [{'dish_id': 'ctrain'}, {'dish_id': 'ctest'}])
    return candidates


def test_freeze_keeps_official_holdout_and_removes_recipe_group_leakage(tmp_path):
    root = tmp_path / 'n5k'
    candidates = synthetic_nutrition5k(root)
    output = tmp_path / 'out'
    result = build_frozen_manifests(root, candidates, output, version='test-v1')
    assert result['version'] == 'test-v1'
    assert result['counts']['development'] == 1
    assert result['counts']['held_out'] == 2
    assert result['counts']['development_rows_removed_for_held_out_recipe_group'] == 1
    assert result['cross_group_removed_development_ids'] == ['d2']
    assert result['strata']['held_out'] == {'主食': 1, '蔬菜': 1}

    with (output / 'nutrition5k_frozen_held_out.csv').open(encoding='utf-8', newline='') as source:
        held = list(csv.DictReader(source))
    assert [row['dish_id'] for row in held] == ['h1', 'h2']
    assert all(row['recipe_group_id'] for row in held)
    assert len({row['recipe_group_id'] for row in held}) == 2
    assert json.loads(held[0]['components_json']) == {'a': 70.0, 'b': 30.0}
    assert json.loads(held[0]['major_ids_json']) == ['a', 'b']
    assert held[0]['image_sha256'] == hashlib.sha256(b'h1').hexdigest()
    with (output / 'nutrition5k_frozen_development.csv').open(encoding='utf-8', newline='') as source:
        development = list(csv.DictReader(source))
    assert [row['dish_id'] for row in development] == ['d1']
    assert not ({row['recipe_group_id'] for row in held} & {row['recipe_group_id'] for row in development})

    held_bytes = (output / 'nutrition5k_frozen_held_out.csv').read_bytes()
    again = build_frozen_manifests(root, candidates, output, version='test-v1')
    assert again['manifests']['held_out']['sha256'] == result['manifests']['held_out']['sha256']
    assert (output / 'nutrition5k_frozen_held_out.csv').read_bytes() == held_bytes
    assert again['ids_sha256'] == result['ids_sha256']
    assert (output / 'nutrition5k_frozen_manifest.json').exists()


def test_checked_in_frozen_manifest_hashes_and_recipe_groups_are_consistent():
    repo = Path(__file__).resolve().parents[1]
    directory = repo / 'data/evaluation'
    metadata = json.loads((directory / 'nutrition5k_frozen_manifest.json').read_text(encoding='utf-8'))
    assert metadata['version'] == 'nutrition5k-rgb-frozen-20261219-v1'
    assert metadata['counts']['held_out'] == 477
    assert metadata['counts']['development'] == 2494
    assert metadata['ids_sha256']['held_out'] == '7f542f70706234e9c6010c293f9525d639e887e2f2eca72a73e4e0c8542f35f9'
    rows = {}
    for split in ('development', 'held_out'):
        path = directory / metadata['manifests'][split]['file']
        assert hashlib.sha256(path.read_bytes()).hexdigest() == metadata['manifests'][split]['sha256']
        with path.open(encoding='utf-8', newline='') as source:
            records = list(csv.DictReader(source))
        assert len(records) == metadata['counts'][split]
        assert all(record['split'] == split for record in records)
        assert all(len(record['image_sha256']) == 64 for record in records)
        assert all(json.loads(record['components_json']) for record in records)
        assert all(set(json.loads(record['major_ids_json'])) <= set(json.loads(record['components_json']))
                   for record in records)
        rows[split] = records
    assert not ({row['dish_id'] for row in rows['development']} & {row['dish_id'] for row in rows['held_out']})
    assert not ({row['recipe_group_id'] for row in rows['development']} & {row['recipe_group_id'] for row in rows['held_out']})

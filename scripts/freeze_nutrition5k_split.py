"""Freeze leak-free Nutrition5k RGB evaluation manifests from the local snapshot.

Usage:
  python scripts/freeze_nutrition5k_split.py D:\\数据集\\元身智界的数据集\\02_真实食物称重\\Nutrition5k

The official RGB train/test lists are preserved. Rows without a local image,
with a quality flag or in the first-round 50-meal flow candidate set are
excluded. A recipe signature groups near-identical ingredient lists; groups
seen in held-out are removed from development, never the other way around.
"""
import argparse
import csv
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CANDIDATE_CSV = REPO_ROOT / 'docs/development/yuanshen-v2/nutrition5k-candidate-split.csv'
DEFAULT_OUTPUT_DIR = REPO_ROOT / 'data/evaluation'
DEFAULT_VERSION = 'nutrition5k-rgb-frozen-20261219-v1'

MANIFEST_COLUMNS = [
    'dish_id', 'split', 'stratum', 'cafe', 'recipe_group_id', 'image_path', 'image_sha256',
    'total_mass_g', 'total_calories', 'total_fat_g', 'total_carb_g', 'total_protein_g',
    'num_ingredients', 'major_ids_json', 'components_json',
]


def sha256_file(path):
    digest = hashlib.sha256()
    with path.open('rb') as source:
        for block in iter(lambda: source.read(1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def _sha256_text(text):
    return hashlib.sha256(text.encode('utf-8')).hexdigest()


def read_ids(path):
    with path.open(encoding='utf-8-sig') as source:
        return [line.strip() for line in source if line.strip()]


def recipe_group(ingredients):
    """Group exact ingredient list + grams, not merely a dish name or photo."""
    if not ingredients:
        return None
    signature = sorted((
        str(item['name']).strip().casefold(),
        round(float(item['grams']), 3),
        str(item.get('food_group') or '').strip().casefold(),
    ) for item in ingredients)
    return 'rg_' + _sha256_text('\n'.join('\t'.join(map(str, row)) for row in signature))[:20]


def _major_ids(components):
    ordered = sorted(components.items(), key=lambda item: (-item[1], item[0]))
    total = sum(components.values())
    if not ordered:
        return []
    if total <= 0:
        return [key for key, _ in ordered]
    seen, major = 0.0, []
    for key, grams in ordered:
        major.append(key)
        seen += grams
        if seen >= 0.8 * total:
            break
    return major


def _manifest_row(row, split, ingredients, group, image_hash):
    components = defaultdict(float)
    for item in ingredients:
        components[str(item['ingr_id'])] += float(item['grams'])
    components = {key: round(value, 6) for key, value in sorted(components.items())}
    return {
        'dish_id': row['dish_id'],
        'split': split,
        'stratum': (row.get('auto_category') or '未分类').strip(),
        'cafe': row.get('cafe') or '',
        'recipe_group_id': group,
        'image_path': str(row.get('photo_path') or '').replace('\\', '/'),
        'image_sha256': image_hash,
        'total_mass_g': row.get('total_mass_g', ''),
        'total_calories': row.get('total_calories', ''),
        'total_fat_g': row.get('total_fat_g', ''),
        'total_carb_g': row.get('total_carb_g', ''),
        'total_protein_g': row.get('total_protein_g', ''),
        'num_ingredients': row.get('num_ingredients', ''),
        'major_ids_json': json.dumps(_major_ids(components), ensure_ascii=False, separators=(',', ':')),
        'components_json': json.dumps(components, ensure_ascii=False, separators=(',', ':')),
    }


def _write_rows(path, rows):
    with path.open('w', encoding='utf-8', newline='') as target:
        writer = csv.DictWriter(target, fieldnames=MANIFEST_COLUMNS, lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)


def build_frozen_manifests(nutrition_root, candidate_csv=DEFAULT_CANDIDATE_CSV,
                           output_dir=DEFAULT_OUTPUT_DIR, version=DEFAULT_VERSION, hash_images=True):
    root = Path(nutrition_root)
    output_dir = Path(output_dir)
    derived = root / 'derived'
    with (derived / 'dishes_tagged.csv').open(encoding='utf-8-sig', newline='') as source:
        dishes = {row['dish_id']: row for row in csv.DictReader(source)}
    ingredients = defaultdict(list)
    with (derived / 'ingredients_tagged.csv').open(encoding='utf-8-sig', newline='') as source:
        for row in csv.DictReader(source):
            ingredients[row['dish_id']].append(row)
    candidates = set()
    with Path(candidate_csv).open(encoding='utf-8-sig', newline='') as source:
        for row in csv.DictReader(source):
            if row.get('dish_id'):
                candidates.add(row['dish_id'].strip())

    train_ids = read_ids(root / 'dish_ids/splits/rgb_train_ids.txt')
    test_ids = read_ids(root / 'dish_ids/splits/rgb_test_ids.txt')
    train_set, test_set = set(train_ids), set(test_ids)
    if len(train_ids) != len(train_set) or len(test_ids) != len(test_set) or train_set & test_set:
        raise ValueError('官方 RGB train/test 列表有重复或交叉')

    def clean_rows(official):
        result = []
        for dish_id in official:
            row = dishes.get(dish_id)
            if not row or (row.get('quality_flag') or '').strip():
                continue
            if (row.get('has_overhead_photo') or '').strip().lower() != 'true':
                continue
            if not (root / (row.get('photo_path') or '')).is_file():
                continue
            if dish_id in candidates:
                continue
            result.append(dish_id)
        return sorted(result)

    dev_pool = clean_rows(train_ids)
    held_out = clean_rows(test_ids)
    if not dev_pool or not held_out:
        raise ValueError('冻结划分不能为空')

    groups = {dish_id: (recipe_group(ingredients[dish_id]) or 'rg_empty_' + _sha256_text(dish_id)[:20])
              for dish_id in set(dev_pool) | set(held_out)}
    held_groups = {groups[dish_id] for dish_id in held_out}
    removed = [dish_id for dish_id in dev_pool if groups[dish_id] in held_groups]
    development = [dish_id for dish_id in dev_pool if groups[dish_id] not in held_groups]
    if not development:
        raise ValueError('清除了交叉配方组后开发集为空')

    output_dir.mkdir(parents=True, exist_ok=True)
    rows_by_split = {}
    for split, ids in [('development', development), ('held_out', held_out)]:
        rows = []
        for dish_id in ids:
            row = dishes[dish_id]
            image_hash = sha256_file(root / row['photo_path']) if hash_images else ''
            rows.append(_manifest_row(row, split, ingredients[dish_id], groups[dish_id], image_hash))
        rows_by_split[split] = rows
        _write_rows(output_dir / f'nutrition5k_frozen_{split}.csv', rows)

    source_files = {
        'dishes_tagged.csv': sha256_file(derived / 'dishes_tagged.csv'),
        'ingredients_tagged.csv': sha256_file(derived / 'ingredients_tagged.csv'),
        'rgb_train_ids.txt': sha256_file(root / 'dish_ids/splits/rgb_train_ids.txt'),
        'rgb_test_ids.txt': sha256_file(root / 'dish_ids/splits/rgb_test_ids.txt'),
        'candidate_split.csv': sha256_file(Path(candidate_csv)),
    }
    counts = {
        'official_rgb_train': len(train_ids), 'official_rgb_test': len(test_ids),
        'clean_local_train_before_candidate_exclusion': len(dev_pool) + sum(1 for i in train_set if i in candidates),
        'clean_local_test_before_candidate_exclusion': len(held_out) + sum(1 for i in test_set if i in candidates),
        'development': len(development), 'held_out': len(held_out),
        'development_recipe_groups': len({groups[i] for i in development}),
        'held_out_recipe_groups': len(held_groups),
        'development_rows_removed_for_held_out_recipe_group': len(removed),
        'cross_recipe_groups_removed_from_development': len({groups[i] for i in removed}),
    }
    metadata = {
        'schema_version': 'nutrition5k-frozen-split-v1',
        'version': version,
        'selection': {
            'source': 'Nutrition5k official RGB train/test; local RGB images only',
            'kept': 'has local photo, quality_flag empty, outside the 50-meal flow candidate set',
            'leakage_guard': 'ingredient-name+grams signature groups seen in held_out are removed from development',
            'major_ids': 'ingredients contributing the first cumulative 80% of weighed grams (automatic, not dietitian reviewed)',
        },
        'counts': counts,
        'cross_group_removed_development_ids': removed,
        'strata': {
            split: dict(Counter(row['stratum'] for row in rows_by_split[split]))
            for split in ('development', 'held_out')
        },
        'source_hashes': source_files,
        'ids_sha256': {
            split: _sha256_text('\n'.join(row['dish_id'] for row in rows_by_split[split]) + '\n')
            for split in ('development', 'held_out')
        },
        'manifests': {
            split: {
                'file': f'nutrition5k_frozen_{split}.csv',
                'rows': len(rows_by_split[split]),
                'sha256': sha256_file(output_dir / f'nutrition5k_frozen_{split}.csv'),
            }
            for split in ('development', 'held_out')
        },
    }
    with (output_dir / 'nutrition5k_frozen_manifest.json').open('w', encoding='utf-8', newline='\n') as target:
        json.dump(metadata, target, ensure_ascii=False, indent=2)
        target.write('\n')
    return metadata


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('nutrition5k_root', type=Path)
    parser.add_argument('--candidate-csv', type=Path, default=DEFAULT_CANDIDATE_CSV)
    parser.add_argument('--output-dir', type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument('--version', default=DEFAULT_VERSION)
    parser.add_argument('--no-image-hashes', action='store_true')
    args = parser.parse_args()
    try:
        result = build_frozen_manifests(
            args.nutrition5k_root, args.candidate_csv, args.output_dir, args.version,
            hash_images=not args.no_image_hashes,
        )
    except (OSError, ValueError) as error:
        parser.error(str(error))
    print(json.dumps({'version': result['version'], 'counts': result['counts'],
                      'held_out_sha256': result['manifests']['held_out']['sha256'],
                      'ids_sha256': result['ids_sha256']}, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()

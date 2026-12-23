"""Extract single-unit references for exact FDC IDs. No name-based joins."""
import csv
import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
LABELS = {
    'oz': '1 盎司', 'oz (14 halves)': '约 14 半片', 'oz (23 whole kernels)': '约 23 粒',
    'cup, chopped': '1 杯碎仁', 'cup, ground': '1 杯磨粉', 'cup, whole': '1 杯整粒',
    'cup, sliced': '1 杯切片', 'cup, slivered': '1 杯细条', 'almond': '1 粒',
    'cup': '1 美制杯', 'cup (8 fl oz)': '1 美制杯', 'fl oz': '1 液体盎司',
    'container (6 oz)': '6 盎司装', 'container (8 oz)': '8 盎司装',
    'tbsp': '1 汤匙', 'tablespoon': '1 汤匙', 'tsp': '1 茶匙',
}


def build(source):
    catalog = json.loads((ROOT / 'data/usda/catalog-sr-legacy-2026-10-29.json').read_text('utf8'))
    items = {row['id']: [] for row in catalog}
    with source.open(encoding='utf-8-sig', newline='') as handle:
        for row in csv.DictReader(handle):
            key = 'usda-' + row['fdc_id']
            label = LABELS.get(row['modifier'])
            if key in items and label and float(row['amount']) == 1:
                items[key].append(dict(label=label, grams=float(row['gram_weight']),
                                       modifier=row['modifier'], portionId=row['id']))
    for group in items.values():
        if not group:
            raise ValueError('No reference for catalog entry')
        group.sort(key=lambda row: row['grams'])
    data = dict(source='USDA FoodData Central / food_portion.csv',
                sha256=hashlib.sha256(source.read_bytes()).hexdigest(), items=items)
    (ROOT / 'frontend/src/mobile/food-portions.json').write_text(
        json.dumps(data, ensure_ascii=False, indent=2)+'\n', encoding='utf8')
    print(len(items), sum(map(len, items.values())))


if __name__ == '__main__':
    build(Path(sys.argv[1]))

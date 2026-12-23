"""Extract selected SR Legacy rows from the local 2026-10-29 FDC CSV snapshot."""
import csv
import json
import sys
from pathlib import Path

LABELS = {
    170162: ('生腰果', '坚果'), 170187: ('核桃仁', '坚果'), 170567: ('巴旦木（扁桃仁）', '坚果'),
    172430: ('生花生仁', '坚果'), 171265: ('全脂牛奶（添加维生素D）', '奶'),
    172217: ('全脂牛奶（未添加维生素A和D）', '奶'), 171284: ('原味全脂酸奶', '奶'),
    171410: ('花生油', '油脂'), 171411: ('大豆油', '油脂'), 171413: ('橄榄油', '油脂'),
    172336: ('低芥酸菜籽油', '油脂'), 171025: ('葵花籽油（亚油酸约65%）', '油脂'),
}
FIELDS = {'1008': 'calories', '1003': 'protein', '1004': 'fat', '1005': 'carbs'}


def extract(folder):
    ids = {str(i) for i in LABELS}
    rows = {}
    with (folder / 'food.csv').open(encoding='utf8', newline='') as f:
        for item in csv.DictReader(f):
            key = item['fdc_id']
            if key in ids and item['data_type'] == 'sr_legacy_food':
                name, group = LABELS[int(key)]
                rows[key] = dict(id='usda-' + key, name=name, group=group, prep='可食部',
                                 description=item['description'], per100={})
    assert set(rows) == ids
    with (folder / 'food_nutrient.csv').open('rb') as f:
        keys = {b'"' + key.encode() + b'"' for key in ids}
        for line in f:
            if line.partition(b',')[2].partition(b',')[0] in keys:
                _, key, field, value, *_ = next(csv.reader([line.decode()]))
                if field in FIELDS:
                    assert FIELDS[field] not in rows[key]['per100']
                    rows[key]['per100'][FIELDS[field]] = float(value)
    assert all(len(row['per100']) == 4 for row in rows.values())
    out = Path(__file__).resolve().parents[1] / 'data/usda/catalog-sr-legacy-2026-10-29.json'
    out.write_text(json.dumps(list(rows.values()), ensure_ascii=False, indent=2), encoding='utf8')


if __name__ == '__main__':
    extract(Path(sys.argv[1]))

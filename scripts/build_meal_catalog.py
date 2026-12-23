"""Build the shared offline index with pypinyin==0.56.0. No runtime dependency."""
import hashlib
import json
import re
from pathlib import Path

from pypinyin import lazy_pinyin

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / 'data/foodwake-main/food_db.json'
OUT = ROOT / 'frontend/src/mobile/meal-catalog.json'
GROUPS = {
    '谷物': '米饭|白饭|小米|大米|玉米|燕麦|面条|馒头|面包|糙米|小麦|荞麦',
    '蔬菜': '黄瓜|番茄|西红柿|西兰花|胡萝卜|菠菜|白菜|生菜|芹菜|茄子|南瓜|菜花|甘蓝|青椒|冬瓜|油菜|萝卜|韭菜|洋葱|芦笋',
    '水果': '苹果|香蕉|牛油果|鳄梨|草莓|橙子|橘子|梨|葡萄|西瓜|蓝莓|芒果|桃|菠萝|荔枝|樱桃|柚子|猕猴桃',
    '肉禽': '鸡胸肉|鸡腿|鸡肉|猪肉|牛肉|羊肉|鸭肉|猪肝|鸡翅|猪排|牛排',
    '蛋': '鸡蛋|鸭蛋|鹌鹑蛋|鹅蛋',
    '豆': '豆腐|黄豆|黑豆|豆浆|毛豆|青豆|豆干|绿豆|红豆|腐竹',
    '奶': '牛奶|酸奶|奶酪|全脂牛奶|脱脂牛奶|羊奶|鲜牛奶',
    '坚果': '核桃|腰果|杏仁|榛子|花生|开心果|松子',
    '水产': '三文鱼|鲑鱼|鲤鱼|鲫鱼|虾|带鱼|鳕鱼|金枪鱼|草鱼|鲈鱼|牡蛎|鱿鱼',
    '油脂': '橄榄油|花生油|大豆油|菜籽油|猪油|芝麻油|玉米油|香油|黄油|葵花籽油',
    '菌菇': '香菇|蘑菇|金针菇|木耳|黑木耳|平菇|杏鲍菇|银耳',
    '薯类': '土豆|马铃薯|红薯|甘薯|紫薯|山药|芋头',
}
RECIPES = [
    ('breakfast', '鸡蛋蔬菜沙拉', 12, '清爽', [('鸡蛋', 50), ('黄瓜', 100), ('番茄', 100)],
     ['鸡蛋煮至全熟，放凉剥壳。', '黄瓜和番茄洗净切块，加入切好的鸡蛋拌匀。']),
    ('lunch', '牛油果能量碗', 15, '谷物搭配', [('米饭（均值）', 150), ('牛油果', 60), ('玉米（甜）', 50), ('黄瓜', 60)],
     ['甜玉米粒蒸熟，黄瓜洗净切片。', '取牛油果果肉切片，和玉米、黄瓜一起铺在熟饭上。']),
    ('dinner', '三文鱼配时蔬', 20, '蒸制', [('三文鱼（大西洋）', 120), ('西兰花（熟）', 100), ('胡萝卜（熟）', 80)],
     ['鱼肉去刺，隔水蒸至中心熟透。', '蔬菜洗净切小块，蒸熟后按熟重分装，搭配鱼肉。']),
    ('oats', '香蕉牛奶燕麦', 10, '早餐', [('燕麦', 50), ('全脂牛奶（未添加维生素A和D）', 200), ('香蕉', 100)],
     ['燕麦按包装说明加水煮熟，倒入牛奶稍微加热。', '香蕉剥皮切片，铺在燕麦上。']),
    ('bread', '番茄鸡蛋三明治', 12, '快手', [('全麦面包', 80), ('番茄', 80), ('鸡蛋', 100), ('黄瓜', 40)],
     ['鸡蛋煮熟，剥壳后切片。', '番茄和黄瓜洗净切片，与鸡蛋一起夹进面包。']),
    ('tofu', '番茄豆腐盖饭', 18, '家常', [('米饭（均值）', 180), ('豆腐（北方）', 150), ('番茄', 150), ('橄榄油', 5)],
     ['番茄洗净切丁，用油炒软。', '放入豆腐块，加少量水炖透后浇在热饭上。']),
    ('sweet', '红薯西兰花拼盘', 20, '蒸制', [('红薯（熟）', 200), ('西兰花（熟）', 120), ('豆腐（硬）', 120)],
     ['红薯和西兰花分别洗净蒸熟，按熟重取量。', '豆腐切块蒸透，和红薯、蔬菜一起装盘。']),
    ('eggRice', '西兰花鸡蛋炒饭', 15, '家常', [('米饭（均值）', 180), ('鸡蛋', 100), ('西兰花（熟）', 100), ('橄榄油', 5)],
     ['鸡蛋打散，热锅加油，倒入蛋液炒至凝固。', '加入熟米饭和切碎的熟西兰花，翻炒至鸡蛋全熟、米饭热透。']),
]


def build():
    foods = {}
    for item in json.loads(SOURCE.read_text(encoding='utf8')):
        name = item['name']
        aliases = list(dict.fromkeys([name, *item.get('keywords', [])]))
        if name == '米饭（均值）':
            aliases += ['白米饭', '白饭', '熟米饭']
        base = re.split('[（(]', name)[0]
        group = next((g for g, names in GROUPS.items() if base in names.split('|')), '其他')
        values = {key: item.get(key if key != 'calories' else 'calories_per_100g')
                  for key in ('calories', 'protein', 'carbs', 'fat')}
        if not values['calories'] and not any(values.values()):
            values = dict.fromkeys(values)
        key = 'fw-' + hashlib.sha256(json.dumps([name, values], sort_keys=True).encode()).hexdigest()[:16]
        words = lazy_pinyin(name)
        prep = '熟重' if '（熟）' in name or name == '米饭（均值）' else '未标明'
        if name in ('鸡蛋', '黄瓜', '番茄', '牛油果', '玉米（甜）', '三文鱼（大西洋）'):
            prep = '按生重估算'
        if key in foods:
            aliases.append(foods[key]['search'])
        foods[key] = dict(id=key, name=name, group=group, prep=prep, per100=values,
                          search=' '.join([*aliases, ''.join(words), ''.join(w[0] for w in words)]).lower())
    for item in json.loads((ROOT / 'data/usda/catalog-sr-legacy-2026-10-29.json').read_text(encoding='utf8')):
        words = lazy_pinyin(item['name'])
        item['search'] = ' '.join([item['name'], ''.join(words), ''.join(w[0] for w in words)]).lower()
        foods[item['id']] = item
    recipes = []
    for key, name, minutes, tag, ingredients, steps in RECIPES:
        parts = []
        for ingredient, grams in ingredients:
            food = next(row for row in foods.values() if row['name'] == ingredient)
            parts.append(dict(id=food['id'], grams=grams))
        recipes.append(dict(id=key, name=name, minutes=minutes, group=tag, parts=parts, steps=steps))
    popular = ['米饭（均值）', '鸡蛋', '全脂牛奶（未添加维生素A和D）', '番茄', '黄瓜', '香蕉', '燕麦', '豆腐', '西兰花', '橄榄油']
    ordered = sorted(foods.values(), key=lambda f: popular.index(f['name']) if f['name'] in popular else
                     len(popular) + (f['group'] == '其他'))
    result = dict(groups=list(GROUPS), foods=ordered, recipes=recipes)
    result['version'] = hashlib.sha256(json.dumps(result, sort_keys=True).encode()).hexdigest()[:16]
    OUT.write_text(json.dumps(result, ensure_ascii=False, separators=(',', ':')), encoding='utf8')
    print(len(foods), result['version'])


if __name__ == '__main__':
    build()

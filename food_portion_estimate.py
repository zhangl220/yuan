"""Second, independent portion estimate: image area -> cm2 -> cm3 -> grams.

This module deliberately never writes ``grams`` or any nutrient. The vision
model's gram guess and the user's calibration stay the only authors of the
nutrition numbers; this produces a *separate* physics-shaped opinion so the two
can be compared. ``calculate_meal`` and ``apply_local_nutrition`` keep reading
``grams`` exactly as before, which is why adding this module cannot move a
single calorie.

What it needs that the pipeline previously threw away:
  * a scale reference - the plate/bowl diameter in cm (user supplied),
  * a tilt estimate   - a plate seen at an angle projects to an ellipse, so the
                        aspect of the container box is cos(tilt),
  * a real area       - shoelace/box area of the observed fragments instead of
                        the bounding box fill guess,
  * bulk density and a heap-height prior per food class, because a heap of
    leaves and a slab of rice are not the same matter.
"""
import math
import re

DEFAULT_PLATE_CM = 26.0
MIN_PLATE_CM, MAX_PLATE_CM = 10.0, 45.0
DEFAULT_TILT_DEG = 35.0
MIN_TILT_DEG, MAX_TILT_DEG = 0.0, 70.0

# Bulk density of a *piled* portion (g/cm3), not the density of the solid food.
# A heap of raw leaves packs near 0.18; cooked rice near 0.78.
FOOD_CLASSES = {
    'rice':      {'density': .78, 'height': 3.2, 'label': '米饭'},
    'noodle':    {'density': .42, 'height': 3.0, 'label': '面条'},
    'porridge':  {'density': .95, 'height': 1.6, 'label': '粥汤'},
    'meat':      {'density': .72, 'height': 3.0, 'label': '肉类'},
    'poultry':   {'density': .62, 'height': 2.6, 'label': '禽肉'},
    'seafood':   {'density': .70, 'height': 2.2, 'label': '鱼虾'},
    'egg':       {'density': .85, 'height': 2.4, 'label': '蛋类'},
    'leaf_raw':  {'density': .18, 'height': 5.0, 'label': '生叶菜'},
    'leaf_cooked': {'density': .30, 'height': 4.0, 'label': '熟叶菜'},
    'vegetable': {'density': .45, 'height': 2.4, 'label': '瓜果蔬菜'},
    'root':      {'density': .55, 'height': 2.6, 'label': '根茎'},
    'mushroom':  {'density': .25, 'height': 3.5, 'label': '菌菇'},
    'soy':       {'density': .72, 'height': 2.6, 'label': '豆制品'},
    'nut':       {'density': .55, 'height': 2.0, 'label': '坚果'},
    'fruit':     {'density': .55, 'height': 2.6, 'label': '水果'},
    'bread':     {'density': .22, 'height': 2.4, 'label': '面点'},
    'fried':     {'density': .35, 'height': 3.0, 'label': '油炸'},
    'fat':       {'density': .90, 'height': .6, 'label': '油脂'},
    'sauce':     {'density': .95, 'height': .8, 'label': '酱料'},
    'generic':   {'density': .55, 'height': 2.6, 'label': '其他'},
}

# How much of area x height a heap of that shape actually fills. A poured
# liquid fills the prism; a mound is built from two cones, so it is closer to 2/3.
SHAPE_FILL = {'mound': .68, 'chunks': .70, 'slice': .60, 'leaf': .45, 'strands': .50,
              'egg': .70, 'liquid': .95, 'generic': .65}

# Relative error budget, combined in quadrature into one honest range.
AREA_ERROR = .25        # fragment area vs. the real silhouette
HEIGHT_ERROR = .40      # heap height cannot be measured from one photo
DENSITY_ERROR = .35     # one density per food class, not per recipe

CLASS_PATTERNS = [
    ('rice', re.compile(r'米饭|白饭|糙米|米线|饭|谷物|杂粮')),
    ('noodle', re.compile(r'面条|拉面|意面|河粉|粉条|粉丝|乌冬|面$|粉$')),
    ('porridge', re.compile(r'粥|汤|羹|糊|汁$|饮|水$|茶|咖啡|奶$')),
    ('fried', re.compile(r'炸|油条|天妇罗|酥|煎饼|薯条|薯片')),
    # Raw greens first: a heap of uncooked leaves packs at a third of cooked ones.
    ('leaf_raw', re.compile(r'生菜|沙拉|芝麻菜|苦菊|紫甘蓝|芽菜|薄荷')),
    ('leaf_cooked', re.compile(r'(炒|烩|焯|烫).*(菜|苗|心|叶)|青菜|菠菜|油菜|小白菜|西兰花|花菜|卷心菜|白菜')),
    ('leaf_cooked', re.compile(r'菜|苗|叶|葱|韭|芹|香菜')),
    ('mushroom', re.compile(r'蘑|菇|菌|木耳|香菇|金针')),
    ('soy', re.compile(r'豆腐|豆干|豆皮|腐竹|千张|豆泡|素鸡|纳豆')),
    ('nut', re.compile(r'花生|核桃|杏仁|腰果|瓜子|芝麻|坚果')),
    ('egg', re.compile(r'蛋')),
    ('seafood', re.compile(r'鱼|虾|蟹|贝|蛤|鱿|章鱼|海参|扇贝|三文鱼|鳕')),
    ('poultry', re.compile(r'鸡|鸭|鹅|火鸡')),
    ('meat', re.compile(r'肉|牛|猪|羊|排|火腿|培根|腊')),
    ('root', re.compile(r'土豆|红薯|山药|芋|藕|萝卜|胡萝卜|竹笋|玉米')),
    ('fruit', re.compile(r'苹果|香蕉|橙|橘|莓|葡萄|西瓜|哈密瓜|桃|梨|菠萝|芒果|榴莲|枣')),
    ('bread', re.compile(r'面包|吐司|馒头|花卷|饼|包子|饺|馄饨|披萨')),
    ('vegetable', re.compile(r'番茄|柿子椒|青椒|辣椒|黄瓜|茄子|南瓜|冬瓜|丝瓜|苦瓜|豆角|豌豆|西兰花|花椰|芦笋')),
]
RAW_COOKING = ('生', '生食', '鲜食', '鲜榨', '未烹饪')


def number(value, default=None):
    """Finite float or default. Never raises: geometry may not fail a request."""
    try:
        result = float(value)
    except (TypeError, ValueError):
        return default
    return result if math.isfinite(result) else default


def clamp(value, low, high):
    return max(low, min(high, value))


def food_class(name='', shape='', kind='', cooking_method=''):
    """Pick the bulk-density class. Name evidence wins over shape."""
    text_name = str(name or '')
    method = str(cooking_method or '')
    for key, pattern in CLASS_PATTERNS:
        if not pattern.search(text_name):
            continue
        # A raw-greens name that the user cooked still packs like cooked greens.
        if key == 'leaf_raw' and method and method not in RAW_COOKING:
            return 'leaf_cooked'
        return key
    if kind in ('oil',):
        return 'fat'
    if kind in ('sauce',):
        return 'sauce'
    if kind == 'prepared':
        return 'leaf_raw' if method in RAW_COOKING and shape == 'leaf' else 'porridge'
    return {'mound': 'rice', 'leaf': 'leaf_cooked', 'liquid': 'porridge',
            'chunks': 'meat', 'egg': 'egg', 'slice': 'vegetable',
            'strands': 'noodle'}.get(shape, 'generic')


def image_aspect(image_url):
    """Width/height of the prepared photo. Header-only read, no pixel decode."""
    try:
        from PIL import Image
    except ImportError:
        return None
    try:
        head = image_url.split(',', 1)[-1]
        import base64
        import io
        with Image.open(io.BytesIO(base64.b64decode(head))) as photo:
            width, height = photo.size
        return width / height if width > 0 and height > 0 else None
    except (ValueError, OSError, AttributeError, IndexError):
        return None


def tilt_cosine(container_region, aspect, tilt_deg=None):
    """cos(tilt): a circular plate projects to an ellipse with minor/major = cos(tilt).

    The vision box around that ellipse is exactly 2a x 2b, so its aspect is a
    free tilt estimate. A manual angle always wins; an implausible box falls back
    to the default rather than inventing a number.
    """
    if tilt_deg is not None:
        angle = clamp(number(tilt_deg, DEFAULT_TILT_DEG), MIN_TILT_DEG, MAX_TILT_DEG)
        return math.cos(math.radians(angle)), 'manual'
    region = container_region if isinstance(container_region, list) and len(container_region) == 4 else None
    if region and aspect and region[2] > .05:
        width_px = region[2]
        height_px = region[3] / aspect
        ratio = height_px / width_px
        if .15 <= ratio <= 1.02:
            return clamp(ratio, .15, 1.0), 'container_box'
    return math.cos(math.radians(DEFAULT_TILT_DEG)), 'default'


def fragment_area(visual, aspect):
    """Observed area in normalized-width units squared, plus where it came from.

    Pieces are the watershed fragments of the real mask, so summing them beats a
    bounding box; the stored contour is a convex hull of the largest fragment; the
    box is the last resort and carries a documented fill factor.
    """
    pieces = visual.get('pieces') if isinstance(visual, dict) else None
    if isinstance(pieces, list) and pieces:
        total = 0.0
        for piece in pieces:
            if isinstance(piece, list) and len(piece) >= 4:
                width, height = number(piece[2]), number(piece[3])
                if width and height and width > 0 and height > 0:
                    total += width * height / aspect
        if total > 0:
            return total, 'photo_fragments'
    contour = visual.get('contour') if isinstance(visual, dict) else None
    if isinstance(contour, list) and len(contour) >= 3:
        points = [[number(point[0]), number(point[1])] for point in contour
                  if isinstance(point, list) and len(point) == 2 and None not in (number(point[0]), number(point[1]))]
        if len(points) >= 3:
            area = abs(sum(a[0] * b[1] - b[0] * a[1] for a, b in zip(points, points[1:] + points[:1]))) / 2
            if area > 0:
                return area / aspect, 'model_contour'
    region = visual.get('region') if isinstance(visual, dict) else None
    if isinstance(region, list) and len(region) == 4:
        width, height = number(region[2]), number(region[3])
        if width and height and width > 0 and height > 0:
            return width * height * .68 / aspect, 'bbox_fill_estimate'
    return None, 'none'


def estimate_portion(component, scene=None, aspect=None, plate_cm=None, tilt_deg=None):
    """One ingredient's independent portion estimate, or an explicit reason."""
    visual = component.get('visual') if isinstance(component.get('visual'), dict) else None
    if not visual:
        return {'available': False, 'reason': 'no_photo_geometry'}
    if not aspect or aspect <= 0:
        return {'available': False, 'reason': 'no_image_size'}
    scene = scene if isinstance(scene, dict) else {}
    region = scene.get('container_region')
    plate = close_plate = number(plate_cm)
    container = scene.get('container') if scene.get('container') in ('plate', 'bowl', 'box', 'cup', 'none') else 'plate'
    if plate is None:
        plate = {'cup': 8.0, 'bowl': 14.0}.get(container, DEFAULT_PLATE_CM)
    plate = clamp(plate, MIN_PLATE_CM, MAX_PLATE_CM)
    if not (isinstance(region, list) and len(region) == 4 and (number(region[2]) or 0) > .05):
        return {'available': False, 'reason': 'no_container_scale'}
    container_width = clamp(number(region[2]), .05, 1.0)
    cosine, tilt_source = tilt_cosine(region, aspect, tilt_deg)
    area_norm, area_source = fragment_area(visual, aspect)
    if not area_norm:
        return {'available': False, 'reason': 'no_usable_area'}
    # Normalized width -> cm, then projected area -> the plane's true area.
    cm_per_norm = plate / container_width
    area_cm2 = area_norm * cm_per_norm ** 2 / max(cosine, .2)
    shape = visual.get('shape') if visual.get('shape') in SHAPE_FILL else 'generic'
    key = food_class(component.get('name'), shape, component.get('kind'), component.get('cooking_method'))
    food = FOOD_CLASSES[key]
    # The one thickness field the vision model sends is relative; use it as a
    # multiplier on the class prior instead of discarding it (it was dead code).
    ratio = clamp((number(visual.get('height_ratio'), .055) or .055) / .055, .3, 2.2)
    height_cm = clamp(food['height'] * ratio, .4, 12.0)
    fill = SHAPE_FILL[shape]
    volume_cm3 = area_cm2 * height_cm * fill
    grams = volume_cm3 * food['density']
    plate_area = math.pi * (plate / 2) ** 2
    # Two hard sanity gates: a fragment cannot exceed the plate, and no single
    # ingredient in one meal should exceed a kilogram by geometry alone.
    if area_cm2 > plate_area * .75:
        return {'available': False, 'reason': 'area_exceeds_plate'}
    grams = clamp(grams, 1.0, 1200.0)
    relative = math.sqrt(AREA_ERROR ** 2 + HEIGHT_ERROR ** 2 + (DENSITY_ERROR * .5) ** 2)
    return {
        'available': True, 'method': 'area_x_height_x_density',
        'grams': round(grams, 1), 'grams_low': round(grams * (1 - relative), 1),
        'grams_high': round(grams * (1 + relative), 1), 'uncertainty_pct': round(relative * 100),
        'area_cm2': round(area_cm2, 1), 'height_cm': round(height_cm, 2),
        'volume_cm3': round(volume_cm3, 1), 'density': food['density'],
        'density_class': key, 'density_label': food['label'], 'fill_factor': fill,
        'plate_cm': round(plate, 1), 'plate_source': 'manual' if close_plate is not None else 'preset',
        'container': container, 'cos_tilt': round(cosine, 3), 'tilt_source': tilt_source,
        'cm_per_norm': round(cm_per_norm, 2), 'area_source': area_source,
        'height_ratio_used': round(ratio, 2),
    }


def attach_estimates(analysis, aspect=None, plate_cm=None, tilt_deg=None):
    """Attach the second opinion to every component and summarise the split.

    ``grams`` and ``per100g`` are read but never written here, so the nutrition
    path stays bit-identical.
    """
    scene = analysis.get('model_scene') or {}
    compared = 0
    model_total = geometry_total = 0.0
    for component in analysis.get('components', []):
        estimate = estimate_portion(component, scene, aspect, plate_cm, tilt_deg)
        component['portion_estimate'] = estimate
        grams = number(component.get('grams'))
        if not estimate.get('available') or not grams:
            continue
        compared += 1
        model_total += grams
        geometry_total += estimate['grams']
        delta = estimate['grams'] / grams - 1
        estimate['model_grams'] = round(grams, 1)
        estimate['disagreement_pct'] = round(delta * 100)
        # A bounding-box area with an assumed fill factor is the weakest evidence
        # in the chain, so it must not raise an alarm on a modest gap. Measured
        # fragments or a real contour are allowed to disagree sooner.
        weak_area = estimate.get('area_source') == 'bbox_fill_estimate'
        estimate['conflict'] = abs(delta) > (.80 if weak_area else .40)
        if estimate['conflict']:
            # A disagreement is evidence about the model's own confidence, which
            # is exactly what the confidence field is for.
            current = component.get('confidence')
            component['confidence'] = 'low' if current in ('high', 'medium') else 'low'
            component['portion_conflict'] = True
    summary = {
        'method': 'area_x_height_x_density', 'compared': compared,
        'model_grams': round(model_total, 1), 'geometry_grams': round(geometry_total, 1),
        'plate_cm': number(plate_cm), 'tilt_deg': number(tilt_deg),
        'available': compared > 0,
    }
    if compared and model_total > 0:
        summary['disagreement_pct'] = round((geometry_total / model_total - 1) * 100)
        summary['conflict'] = abs(summary['disagreement_pct']) > 40
        summary['note'] = ('几何估算与模型估算相差 %d%%；两者独立，任一方都不足以单独定稿，请对照照片核对。'
                           % summary['disagreement_pct'])
    else:
        summary['note'] = ('缺少可用的照片位置或标尺，暂不给出第二套份量估算；'
                           '可填写盘子直径并重新分析，或直接校准克数。')
    analysis['portion_summary'] = summary
    return analysis

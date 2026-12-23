import os
from functools import lru_cache

try:
    from neo4j import GraphDatabase
except Exception:  # pragma: no cover - optional dependency
    GraphDatabase = None


FOOD_NUTRITION = {
    'chicken_breast': {'label': '鸡胸肉', 'protein': 24.6, 'carbs': 0.0, 'fat': 3.0, 'calories': 133},
    'lean_beef': {'label': '瘦牛肉', 'protein': 20.2, 'carbs': 0.0, 'fat': 8.2, 'calories': 163},
    'rice': {'label': '糙米饭', 'protein': 3.1, 'carbs': 23.5, 'fat': 1.0, 'calories': 111},
    'sweet_potato': {'label': '红薯', 'protein': 1.6, 'carbs': 20.1, 'fat': 0.1, 'calories': 86},
    'banana': {'label': '香蕉', 'protein': 1.4, 'carbs': 22.8, 'fat': 0.2, 'calories': 93},
    'broccoli': {'label': '西兰花', 'protein': 3.5, 'carbs': 5.2, 'fat': 0.6, 'calories': 34},
    'greek_yogurt': {'label': '无糖希腊酸奶', 'protein': 10.0, 'carbs': 3.8, 'fat': 0.4, 'calories': 59},
    'egg': {'label': '水煮蛋', 'protein': 13.0, 'carbs': 1.1, 'fat': 11.0, 'calories': 155},
    'tofu': {'label': '北豆腐', 'protein': 8.1, 'carbs': 3.8, 'fat': 4.2, 'calories': 81},
    'milk': {'label': '纯牛奶', 'protein': 3.2, 'carbs': 4.8, 'fat': 3.4, 'calories': 62},
}


GRAPH_DATA = {
    'general': {
        'label': '综合恢复',
        'target_muscles': ['全身恢复', '糖原回补', '肌肉修复'],
        'recovery_needs': ['优质蛋白', '适量碳水', '水分'],
        'foods': ['chicken_breast', 'rice', 'greek_yogurt', 'banana', 'broccoli', 'egg', 'tofu'],
        'meal_title': '通用恢复餐',
    },
    'squat': {
        'label': '深蹲',
        'target_muscles': ['臀大肌', '股四头肌', '腘绳肌'],
        'recovery_needs': ['亮氨酸', '快速碳水', '水分'],
        'foods': ['chicken_breast', 'lean_beef', 'rice', 'sweet_potato', 'broccoli'],
        'meal_title': '下肢高强度黄金修复餐',
    },
    'push_up': {
        'label': '俯卧撑',
        'target_muscles': ['胸大肌', '三角肌前束', '肱三头肌'],
        'recovery_needs': ['优质蛋白', '适量碳水', '水分'],
        'foods': ['chicken_breast', 'greek_yogurt', 'banana', 'broccoli'],
        'meal_title': '上肢推力修复餐',
    },
    'bench_press': {
        'label': '卧推',
        'target_muscles': ['胸大肌', '三角肌前束', '肱三头肌'],
        'recovery_needs': ['亮氨酸', '快速碳水', '水分'],
        'foods': ['lean_beef', 'rice', 'greek_yogurt', 'broccoli'],
        'meal_title': '卧推力量恢复餐',
    },
    'later_raise': {
        'label': '侧平举',
        'target_muscles': ['三角肌中束', '斜方肌上束'],
        'recovery_needs': ['优质蛋白', '低负担碳水', '水分'],
        'foods': ['chicken_breast', 'banana', 'greek_yogurt', 'broccoli'],
        'meal_title': '肩部轻负担恢复餐',
    },
    'bicep_curl': {
        'label': '弯举',
        'target_muscles': ['肱二头肌', '肱肌'],
        'recovery_needs': ['优质蛋白', '适量碳水', '水分'],
        'foods': ['chicken_breast', 'banana', 'greek_yogurt', 'broccoli'],
        'meal_title': '手臂训练修复餐',
    },
    'seated_row': {
        'label': '划船',
        'target_muscles': ['背阔肌', '菱形肌', '肱二头肌'],
        'recovery_needs': ['优质蛋白', '快速碳水', '水分'],
        'foods': ['lean_beef', 'rice', 'greek_yogurt', 'broccoli'],
        'meal_title': '背部拉力恢复餐',
    },
    'lunge': {
        'label': '弓步蹲',
        'target_muscles': ['臀大肌', '股四头肌', '核心稳定肌群'],
        'recovery_needs': ['亮氨酸', '快速碳水', '电解质'],
        'foods': ['chicken_breast', 'rice', 'banana', 'broccoli'],
        'meal_title': '单腿稳定修复餐',
    },
    'plank': {
        'label': '平板支撑',
        'target_muscles': ['腹横肌', '腹直肌', '肩胛稳定肌'],
        'recovery_needs': ['轻量蛋白', '低负担碳水', '水分'],
        'foods': ['greek_yogurt', 'banana', 'broccoli', 'chicken_breast'],
        'meal_title': '核心稳定轻修复餐',
    },
    'jumping_jack': {
        'label': '开合跳',
        'target_muscles': ['下肢肌群', '肩部肌群', '心肺系统'],
        'recovery_needs': ['糖原回补', '水分', '电解质'],
        'foods': ['banana', 'greek_yogurt', 'sweet_potato', 'broccoli'],
        'meal_title': '心肺燃脂补给餐',
    },
    'high_knees': {
        'label': '高抬腿',
        'target_muscles': ['髂腰肌', '股四头肌', '心肺系统'],
        'recovery_needs': ['糖原回补', '水分', '优质蛋白'],
        'foods': ['banana', 'chicken_breast', 'rice', 'broccoli'],
        'meal_title': '高抬腿燃脂恢复餐',
    },
    'burpee': {
        'label': '波比跳',
        'target_muscles': ['全身复合肌群', '核心肌群', '心肺系统'],
        'recovery_needs': ['快速碳水', '优质蛋白', '水分'],
        'foods': ['lean_beef', 'rice', 'banana', 'broccoli'],
        'meal_title': '全身高强度修复餐',
    },
    'russian_twist': {
        'label': '俄罗斯转体',
        'target_muscles': ['腹外斜肌', '腹直肌', '核心稳定肌群'],
        'recovery_needs': ['轻量蛋白', '水分', '低负担碳水'],
        'foods': ['greek_yogurt', 'banana', 'broccoli', 'chicken_breast'],
        'meal_title': '核心旋转修复餐',
    },
    'leg_raise': {
        'label': '仰卧抬腿',
        'target_muscles': ['下腹部肌群', '髂腰肌', '核心稳定肌群'],
        'recovery_needs': ['轻量蛋白', '水分', '低负担碳水'],
        'foods': ['greek_yogurt', 'banana', 'chicken_breast', 'broccoli'],
        'meal_title': '下腹核心修复餐',
    },
    'cat_cow': {
        'label': '猫牛式',
        'target_muscles': ['脊柱活动链', '骨盆稳定肌群'],
        'recovery_needs': ['水分', '微量营养素', '轻量蛋白'],
        'foods': ['greek_yogurt', 'broccoli', 'banana', 'sweet_potato'],
        'meal_title': '低强度活动恢复餐',
    },
}


class NutritionKnowledgeGraphService:
    def __init__(self):
        self.neo4j_uri = os.getenv('NEO4J_URI', '').strip()
        self.neo4j_user = os.getenv('NEO4J_USER', '').strip()
        self.neo4j_password = os.getenv('NEO4J_PASSWORD', '').strip()
        self.neo4j_database = os.getenv('NEO4J_DATABASE', 'neo4j').strip() or 'neo4j'
        self._seeded = False

    def _driver(self):
        if not self.neo4j_uri or not self.neo4j_user or not self.neo4j_password or GraphDatabase is None:
            return None
        return GraphDatabase.driver(self.neo4j_uri, auth=(self.neo4j_user, self.neo4j_password))

    def _seed_neo4j(self):
        driver = self._driver()
        if not driver or self._seeded:
            return False
        with driver.session(database=self.neo4j_database) as session:
            for exercise_key, config in GRAPH_DATA.items():
                session.run(
                    """
                    MERGE (e:Exercise {key: $exercise_key})
                    SET e.label = $exercise_label
                    """,
                    exercise_key=exercise_key,
                    exercise_label=config['label'],
                )
                for muscle in config['target_muscles']:
                    session.run(
                        """
                        MERGE (e:Exercise {key: $exercise_key})
                        MERGE (m:Muscle {name: $muscle})
                        MERGE (e)-[:TARGETS]->(m)
                        """,
                        exercise_key=exercise_key,
                        muscle=muscle,
                    )
                for need in config['recovery_needs']:
                    session.run(
                        """
                        MERGE (e:Exercise {key: $exercise_key})
                        MERGE (n:NutrientNeed {name: $need})
                        MERGE (e)-[:REQUIRES]->(n)
                        """,
                        exercise_key=exercise_key,
                        need=need,
                    )
                for food_key in config['foods']:
                    food = FOOD_NUTRITION[food_key]
                    session.run(
                        """
                        MERGE (e:Exercise {key: $exercise_key})
                        MERGE (f:Food {key: $food_key})
                        SET f.label = $food_label
                        MERGE (e)-[:SUGGESTS]->(f)
                        """,
                        exercise_key=exercise_key,
                        food_key=food_key,
                        food_label=food['label'],
                    )
        self._seeded = True
        driver.close()
        return True

    def get_graph_snapshot(self, exercise_key):
        exercise_key = str(exercise_key or 'general').lower()
        if exercise_key == 'jumping_jacks':
            exercise_key = 'jumping_jack'
        config = GRAPH_DATA.get(exercise_key, GRAPH_DATA['general'])
        provider = 'memory'

        driver = self._driver()
        if driver:
            try:
                self._seed_neo4j()
                provider = 'neo4j'
            except Exception:
                provider = 'memory'
            finally:
                driver.close()

        return {
            'provider': provider,
            'exercise': {'key': exercise_key, 'label': config['label']},
            'target_muscles': config['target_muscles'],
            'recovery_needs': config['recovery_needs'],
            'foods': [
                {'key': food_key, 'label': FOOD_NUTRITION[food_key]['label']}
                for food_key in config['foods']
            ],
            'path': [
                config['label'],
                '目标肌群',
                ' / '.join(config['target_muscles']),
                '修复需求',
                ' / '.join(config['recovery_needs']),
                '推荐食材',
                ' / '.join(FOOD_NUTRITION[food_key]['label'] for food_key in config['foods']),
            ],
            'meal_title': config['meal_title'],
        }

    def generate_recovery_plan(self, payload):
        exercise_key = str(payload.get('exercise_key') or 'general').lower()
        if exercise_key == 'jumping_jacks':
            exercise_key = 'jumping_jack'
        graph = self.get_graph_snapshot(exercise_key)
        user = payload.get('user_info') or {}
        weight = max(35.0, float(user.get('weight') or 70))
        current_body_fat = max(4.0, float(payload.get('current_body_fat') or 16))
        target_body_fat = max(4.0, float(payload.get('target_body_fat') or 12))
        calories_burned = max(80, int(round(float(payload.get('calories_burned') or 220))))
        quality_score = max(0.0, min(100.0, float(payload.get('quality_score') or 80)))
        session_minutes = max(10, int(round(float(payload.get('session_minutes') or 35))))
        intensity = str(payload.get('intensity') or 'medium').lower()
        goal_type = str(payload.get('goal_type') or user.get('fitness_goal') or 'maintain_weight').lower()

        strict_cut = (current_body_fat - target_body_fat) >= 3 or target_body_fat <= 12 or goal_type == 'lose_weight'
        lower_body_boost = 1.15 if exercise_key in ('squat', 'lunge', 'high_knees') else 1.0
        intensity_factor = {'low': 0.9, 'medium': 1.0, 'high': 1.18}.get(intensity, 1.0)
        quality_factor = 1.06 if quality_score >= 85 else 0.96 if quality_score < 70 else 1.0

        protein_target = weight * (0.38 if strict_cut else 0.34) * intensity_factor
        carb_target = weight * (0.46 if strict_cut else 0.58) * lower_body_boost * intensity_factor
        carb_target += min(18, calories_burned / 18)
        hydration_ml = round(session_minutes * 12 + calories_burned * 1.7)

        protein_target = round(max(24, min(52, protein_target * quality_factor)))
        carb_target = round(max(28, min(88, carb_target)))
        fat_target = round(max(6, min(18, weight * (0.09 if strict_cut else 0.12))))

        use_beef = intensity == 'high' and exercise_key in ('squat', 'bench_press', 'seated_row', 'burpee')
        protein_food_key = 'lean_beef' if use_beef else 'chicken_breast'
        if exercise_key in ('plank', 'russian_twist', 'leg_raise', 'cat_cow'):
            protein_food_key = 'greek_yogurt'

        carb_food_key = 'sweet_potato' if strict_cut else 'rice'
        support_food_key = 'banana' if exercise_key in ('squat', 'jumping_jack', 'high_knees', 'burpee') else 'greek_yogurt'
        veg_food_key = 'broccoli'

        protein_food = FOOD_NUTRITION[protein_food_key]
        carb_food = FOOD_NUTRITION[carb_food_key]
        support_food = FOOD_NUTRITION[support_food_key]
        veg_food = FOOD_NUTRITION[veg_food_key]

        protein_food_grams = round((protein_target * 0.78) / max(protein_food['protein'], 1) * 100 / 5) * 5
        support_food_grams = 180 if support_food_key == 'greek_yogurt' else 120
        support_carbs = support_food['carbs'] * support_food_grams / 100
        remaining_carbs = max(18, carb_target - support_carbs)
        carb_food_grams = round((remaining_carbs / max(carb_food['carbs'], 1)) * 100 / 5) * 5
        veg_food_grams = 120

        total_protein = (
            protein_food['protein'] * protein_food_grams / 100
            + support_food['protein'] * support_food_grams / 100
            + veg_food['protein'] * veg_food_grams / 100
        )
        total_carbs = (
            carb_food['carbs'] * carb_food_grams / 100
            + support_food['carbs'] * support_food_grams / 100
            + veg_food['carbs'] * veg_food_grams / 100
        )
        total_fat = (
            protein_food['fat'] * protein_food_grams / 100
            + support_food['fat'] * support_food_grams / 100
            + veg_food['fat'] * veg_food_grams / 100
        )
        total_calories = (
            protein_food['calories'] * protein_food_grams / 100
            + carb_food['calories'] * carb_food_grams / 100
            + support_food['calories'] * support_food_grams / 100
            + veg_food['calories'] * veg_food_grams / 100
        )

        ingredients = [
            {
                'key': protein_food_key,
                'name': protein_food['label'],
                'grams': int(protein_food_grams),
                'role': '主蛋白',
                'calories_per_100g': protein_food['calories'],
                'protein_per_100g': protein_food['protein'],
                'fat_per_100g': protein_food['fat'],
                'carbs_per_100g': protein_food['carbs'],
            },
            {
                'key': carb_food_key,
                'name': carb_food['label'],
                'grams': int(carb_food_grams),
                'role': '主碳水',
                'calories_per_100g': carb_food['calories'],
                'protein_per_100g': carb_food['protein'],
                'fat_per_100g': carb_food['fat'],
                'carbs_per_100g': carb_food['carbs'],
            },
            {
                'key': support_food_key,
                'name': support_food['label'],
                'grams': int(support_food_grams),
                'role': '恢复补充',
                'calories_per_100g': support_food['calories'],
                'protein_per_100g': support_food['protein'],
                'fat_per_100g': support_food['fat'],
                'carbs_per_100g': support_food['carbs'],
            },
            {
                'key': veg_food_key,
                'name': veg_food['label'],
                'grams': int(veg_food_grams),
                'role': '微量营养素',
                'calories_per_100g': veg_food['calories'],
                'protein_per_100g': veg_food['protein'],
                'fat_per_100g': veg_food['fat'],
                'carbs_per_100g': veg_food['carbs'],
            },
        ]

        reasoning = (
            '当前目标偏向严格控脂，恢复餐优先保证高蛋白与可控碳水。'
            if strict_cut
            else '当前目标以均衡恢复为主，恢复餐兼顾蛋白补充与糖原回补。'
        )

        return {
            'graph': graph,
            'strategy': {
                'strict_cut': strict_cut,
                'goal_text': f'体脂率从 {current_body_fat:.1f}% 调整到 {target_body_fat:.1f}%',
                'reasoning': reasoning,
            },
            'macro_targets': {
                'protein_grams': protein_target,
                'carbs_grams': carb_target,
                'fat_grams': fat_target,
                'hydration_ml': hydration_ml,
                'estimated_calories': round(total_calories),
            },
            'meal_plan': {
                'title': graph['meal_title'],
                'window_minutes': 30,
                'ingredients': ingredients,
                'totals': {
                    'protein': round(total_protein, 1),
                    'carbs': round(total_carbs, 1),
                    'fat': round(total_fat, 1),
                    'calories': round(total_calories),
                },
            },
            'coach_copy': (
                f"系统已识别本次 {graph['exercise']['label']} 为重点恢复训练。"
                f"结合 {intensity} 强度、约 {calories_burned} kcal 消耗与体脂目标，"
                "建议 30 分钟内完成这份精确修复餐。"
            ),
        }


@lru_cache(maxsize=1)
def get_knowledge_graph_service():
    return NutritionKnowledgeGraphService()

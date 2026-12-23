import os
import sys
import time
import unittest
from datetime import datetime, timedelta, timezone

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from app import app


class AppSmokeTest(unittest.TestCase):
    def setUp(self):
        app.config.update(TESTING=True)
        self.client = app.test_client()

    def test_legacy_web_routes_are_removed(self):
        for path in ('/', '/login', '/dashboard', '/ai-training/', '/admin'):
            response = self.client.get(path)
            self.assertEqual(response.status_code, 404, path)

    def test_public_and_legacy_analysis_routes_are_removed(self):
        registered = {rule.rule for rule in app.url_map.iter_rules()}
        for domain in ('exercise', 'meal'):
            with self.subTest(domain=domain):
                public_path = f'/api/public/analyze-{domain}'
                old_path = f'/api/analyze-{domain}'
                for path in (public_path, old_path):
                    self.assertNotIn(path, registered)
                    self.assertEqual(self.client.post(path, json={}).status_code, 404)

    def test_unused_marketplace_and_delivery_routes_are_removed(self):
        routes = {rule.rule for rule in app.url_map.iter_rules()}
        self.assertFalse(any(path.startswith(('/api/fitness/', '/api/meals/')) for path in routes))
        self.assertIn('/api/meal-log/quick', routes)
        self.assertEqual(self.client.get('/api/fitness/marketplace').status_code, 404)
        self.assertEqual(self.client.post('/api/meals/orders', json={}).status_code, 404)

    def test_retired_social_commercial_and_demo_routes(self):
        paths = {rule.rule for rule in app.url_map.iter_rules()}
        self.assertFalse(any(path.startswith(('/api/community/', '/api/merchant/', '/api/commercial/')) for path in paths))
        self.assertNotIn('/api/auth/demo-login', paths)
        self.assertEqual(self.client.get('/api/community/feed').status_code, 404)
        self.assertEqual(self.client.post('/api/auth/demo-login').status_code, 404)
        self.assertFalse(self.client.get('/api/auth/me').get_json()['authenticated'])

    def test_retired_b_routes_and_retained_services(self):
        paths = {rule.rule for rule in app.url_map.iter_rules()}
        self.assertEqual({path for path in paths if path.startswith('/api/health/')},
                         {'/api/health/bind', '/api/health/sync', '/api/health/summary', '/api/health/records'})
        prefixes = ('/api/pose-svm/', '/api/system/', '/api/video-cover/')
        self.assertFalse(any(path.startswith(prefixes) for path in paths))
        self.assertNotIn('/api/ai-status', paths)
        self.assertFalse(any(path.startswith('/api/assistant/') for path in paths))
        self.assertEqual(self.client.get('/health').status_code, 200)
        self.assertEqual(self.client.get('/api/assistant/voices').status_code, 404)
        self.assertIn('/api/fit3d/predict', paths)
        self.assertIn('/api/workout/sessions/complete', paths)

    def test_register_remembers_the_device_session(self):
        suffix = str(int(time.time() * 1000))
        response = self.client.post('/api/auth/register', json={
            'username': f'remember_{suffix}',
            'email': f'remember_{suffix}@example.com',
            'password': 'secret123',
            'remember': True,
        })
        self.assertEqual(response.status_code, 201)
        cookies = response.headers.getlist('Set-Cookie')
        remember = next((cookie for cookie in cookies if cookie.startswith('remember_token=')), None)
        self.assertIsNotNone(remember, cookies)
        token = remember.split(';', 1)[0].split('=', 1)[1]
        # A fresh client has no Flask session cookie, like a killed WebView.
        restarted = app.test_client()
        restarted.set_cookie('remember_token', token)
        identity = restarted.get('/api/auth/me').get_json()
        self.assertTrue(identity['authenticated'])
        self.assertEqual(identity['user']['username'], f'remember_{suffix}')

    def test_goal_only_profile_update_preserves_existing_body_fields(self):
        suffix = str(int(time.time() * 1000))
        register_response = self.client.post('/api/auth/register', json={
            'username': f'profile_{suffix}',
            'email': f'profile_{suffix}@example.com',
            'password': 'secret123',
        })
        self.assertIn(register_response.status_code, (200, 201))
        profile = {'height': 175, 'weight': 72, 'age': 28, 'gender': 'male', 'activity_level': 'moderately_active'}
        self.assertEqual(self.client.put('/api/profile', json=profile).status_code, 200)

        response = self.client.put('/api/profile', json={'goal_type': 'build_muscle'})

        self.assertEqual(response.status_code, 200)
        saved = response.get_json()['user']['profile']
        self.assertEqual({key: saved[key] for key in profile}, profile)

    def test_history_end_date_can_follow_the_device_local_calendar(self):
        suffix = str(int(time.time() * 1000))
        register_response = self.client.post('/api/auth/register', json={
            'username': f'localday_{suffix}',
            'email': f'localday_{suffix}@example.com',
            'password': 'secret123',
        })
        self.assertIn(register_response.status_code, (200, 201))
        local_date = datetime.now(timezone.utc).date() + timedelta(days=1)
        date_value = local_date.isoformat()
        self.assertEqual(self.client.post('/api/training-log', json={
            'date': date_value,
            'exercise_name': '本地日期训练',
            'duration': 10,
        }).status_code, 201)
        self.assertEqual(self.client.post('/api/meal-log/quick', json={
            'date': date_value,
            'meal_type': 'breakfast',
            'food_name': '本地日期早餐',
            'amount': '1份',
        }).status_code, 201)

        training = self.client.get(f'/api/training-log/history?days=30&end_date={date_value}').get_json()['data']['records']
        meals = self.client.get(f'/api/meal-log/history?days=30&end_date={date_value}').get_json()['data']['records']

        self.assertTrue(any(item['exercise_name'] == '本地日期训练' for item in training))
        self.assertTrue(any(item['food_name'] == '本地日期早餐' for item in meals))


    def test_quick_meal_log_persists_for_authenticated_user(self):
        suffix = str(int(time.time() * 1000))
        register_response = self.client.post('/api/auth/register', json={
            'username': f'tester_{suffix}',
            'email': f'tester_{suffix}@example.com',
            'password': 'secret123',
        })
        self.assertIn(register_response.status_code, (200, 201))

        response = self.client.post('/api/meal-log/quick', json={
            'meal_type': '午餐',
            'food_name': '鸡胸肉沙拉',
            'amount': '120g',
            'note': '训练后补给',
        })
        self.assertEqual(response.status_code, 201)
        payload = response.get_json()
        self.assertTrue(payload['success'])
        self.assertGreater(payload['data']['id'], 0)
        self.assertGreater(payload['data']['calories'], 0)
        self.assertEqual(payload['data']['meal_type'], 'lunch')

    def test_training_log_history_contract(self):
        suffix = str(int(time.time() * 1000))
        today = datetime.now(timezone.utc).date()
        register_response = self.client.post('/api/auth/register', json={
            'username': f'workout_{suffix}',
            'email': f'workout_{suffix}@example.com',
            'password': 'secret123',
        })
        self.assertIn(register_response.status_code, (200, 201))

        create_response = self.client.post('/api/training-log', json={
            'date': today.isoformat(),
            'exercise_name': '哑铃深蹲',
            'exercise_type': 'strength',
            'duration': 36,
            'calories_burned': 260,
            'intensity': 'medium',
            'source': 'manual',
            'notes': '下肢训练日补录',
            'metadata': {
                'sets': 4,
                'reps': 12,
                'rpe': 8,
                'body_regions': ['legs', 'glutes'],
                'tag': 'workout',
                'fatigue_score': 62,
                'quality_score': 84,
            },
        })
        self.assertEqual(create_response.status_code, 201)
        create_payload = create_response.get_json()
        self.assertTrue(create_payload['success'])
        self.assertEqual(create_payload['data']['source'], 'manual')
        self.assertEqual(create_payload['data']['metadata']['sets'], 4)
        self.assertEqual(create_payload['data']['metadata']['tag'], 'workout')
        self.assertEqual(create_payload['data']['metadata']['rpe'], 8)

        special_response = self.client.post('/api/training-log', json={
            'date': (today - timedelta(days=1)).isoformat(),
            'exercise_name': '平板支撑',
            'exercise_type': 'strength',
            'duration': 8,
            'calories_burned': 60,
            'intensity': 'medium',
            'source': 'manual',
            'notes': '专项动作记录',
            'metadata': {
                'sets': 3,
                'reps': 1,
                'rpe': 7,
                'body_regions': ['core'],
                'tag': 'technique',
                'fatigue_score': 48,
                'quality_score': 86,
                'exercise_code': 'plank',
                'support_level': 'rule_verified',
                'hold_seconds': 35,
                'hip_line_stability_score': 88,
            },
        })
        self.assertEqual(special_response.status_code, 201)
        special_payload = special_response.get_json()
        self.assertEqual(special_payload['data']['metadata']['exercise_code'], 'plank')
        self.assertEqual(special_payload['data']['metadata']['hold_seconds'], 35)

        history_response = self.client.get('/api/training-log/history?days=30')
        self.assertEqual(history_response.status_code, 200)
        history_payload = history_response.get_json()
        self.assertTrue(history_payload['success'])
        self.assertGreaterEqual(history_payload['data']['summary']['total_sessions'], 1)
        self.assertGreaterEqual(len(history_payload['data']['records']), 1)
        first_record = history_payload['data']['records'][0]
        self.assertIn('source', first_record)
        self.assertIn('metadata', first_record)
        self.assertIn('tag', first_record['metadata'])

        filtered_response = self.client.get('/api/training-log/history?days=30&source=manual&tag=workout&search=哑铃')
        self.assertEqual(filtered_response.status_code, 200)
        filtered_payload = filtered_response.get_json()
        self.assertEqual(len(filtered_payload['data']['records']), 1)


    def test_retired_c_routes_are_gone_and_evidence_routes_remain(self):
        registered = {rule.rule for rule in app.url_map.iter_rules()}
        retired = {
            '/api/exercise-support': 'get',
            '/api/exercise/save': 'post',
            '/api/training-session/summary': 'post',
            '/api/training-stats': 'get',
        }
        for path, method in retired.items():
            with self.subTest(path=path, method=method):
                self.assertNotIn(path, registered)
                self.assertEqual(self.client.open(path, method=method.upper()).status_code, 404)
        self.assertEqual(self.client.post('/api/training-stats', json={}).status_code, 404)
        self.assertNotIn('/api/assistant/voices', registered)
        self.assertIn('/api/workout/sessions/complete', registered)
        self.assertIn('/api/workout/reports/<int:log_id>', registered)
        self.assertIn('/api/training-log/history', registered)
        self.assertIn('/api/profile', registered)
        self.assertIn('/health', registered)

    def test_retired_d_routes_are_gone_and_core_routes_remain(self):
        registered = {rule.rule for rule in app.url_map.iter_rules()}
        retired = [
            ('get', '/api/exercises'), ('get', '/api/exercise-db'),
            ('get', '/api/food-db'), ('post', '/api/food-db/match'),
            ('post', '/api/baidu/food-recognize'), ('post', '/api/food-recognition/feedback'),
            ('get', '/api/training-report'), ('post', '/api/nutrition/recovery-meal'),
            ('post', '/api/video-action-analysis'), ('post', '/api/analyze-exercise'),
            ('post', '/api/analyze-meal'), ('get', '/api/meal-templates'), ('get', '/api/meal-report'),
            ('post', '/api/update-meal-nutrition'), ('get', '/api/meal-analysis/1'),
            ('delete', '/api/meal/1'), ('get', '/api/weight-stats'), ('get', '/api/training-heatmap'),
        ]
        for template in ('/api/meal-analysis/<int:meal_id>', '/api/meal/<int:meal_id>'):
            self.assertNotIn(template, registered)
        for path in {path for _, path in retired if '<' not in path} | {
            '/api/meal-analysis/<int:meal_id>', '/api/meal/<int:meal_id>',
        }:
            self.assertNotIn(path, registered)
        for method, path in retired:
            with self.subTest(method=method, path=path):
                self.assertEqual(self.client.open(path, method=method.upper()).status_code, 404)
        non_static = [rule for rule in app.url_map.iter_rules() if rule.endpoint != 'static']
        self.assertEqual(len(non_static), 39)
        self.assertIn('/api/my-foods', registered)
        self.assertIn('/api/my-foods/<key>', registered)
        self.assertIn('/api/nutrition/cycle', registered)
        # V3 reuses the old food URL for a read-only, versioned catalog.
        for kind in ('foods', 'recipes'):
            response = self.client.get(f'/api/{kind}?limit=1')
            self.assertEqual(response.status_code, 200)
            info = response.get_json()
            self.assertTrue(info['version'])
            self.assertEqual(len(info['data']), 1)
            self.assertEqual(self.client.post(f'/api/{kind}').status_code, 405)
        self.assertIn('/api/meal-log/<int:meal_id>', registered)
        for path in (
            '/api/coach/recovery',
            '/api/auth/login', '/api/auth/me', '/api/profile', '/api/meal-log/quick', '/api/meal-log/history',
            '/api/training-log', '/api/training-log/history', '/api/food/mixed-analyze', '/api/food/mixed-save',
            '/api/food/mixed-rematch', '/api/food/foreground', '/api/weight-log', '/api/training-plans/current',
            '/api/training-plans/generate', '/api/training-plans/<plan_id>', '/api/fit3d/clips', '/api/fit3d/predict',
            '/api/workout/sessions/complete', '/api/workout/reports/<int:log_id>',
            '/api/workout/reports/<int:log_id>/feedback', '/health',
        ):
            self.assertIn(path, registered)

    def test_meal_history_contract(self):
        suffix = str(int(time.time() * 1000))
        today = datetime.now(timezone.utc).date()
        register_response = self.client.post('/api/auth/register', json={
            'username': f'meal_{suffix}',
            'email': f'meal_{suffix}@example.com',
            'password': 'secret123',
        })
        self.assertIn(register_response.status_code, (200, 201))

        create_response = self.client.post('/api/meal-log/quick', json={
            'date': today.isoformat(),
            'meal_type': 'dinner',
            'food_name': '鸡胸肉盖饭',
            'amount': '1份',
            'note': '训练后晚餐',
            'source': 'manual',
            'meal_time': '19:10',
            'is_post_workout_meal': True,
            'template_name': '训练后恢复晚餐',
        })
        self.assertEqual(create_response.status_code, 201)
        create_payload = create_response.get_json()
        self.assertTrue(create_payload['success'])
        self.assertEqual(create_payload['data']['meal_time'], '19:10')

        history_response = self.client.get('/api/meal-log/history?days=30')
        self.assertEqual(history_response.status_code, 200)
        history_payload = history_response.get_json()
        self.assertTrue(history_payload['success'])
        self.assertGreaterEqual(history_payload['data']['summary']['total_meals'], 1)
        self.assertGreaterEqual(len(history_payload['data']['records']), 1)
        first_record = history_payload['data']['records'][0]
        self.assertIn('source', first_record)
        self.assertIn('analysis_flags', first_record)
        self.assertIn('metadata', first_record)

        filtered_response = self.client.get('/api/meal-log/history?days=30&source=manual&meal_type=dinner&search=鸡胸')
        self.assertEqual(filtered_response.status_code, 200)
        filtered_payload = filtered_response.get_json()
        self.assertEqual(len(filtered_payload['data']['records']), 1)










if __name__ == '__main__':
    unittest.main()

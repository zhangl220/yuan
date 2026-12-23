"""Isolated calculation, provider and persistence tests; never touches the user's DB."""
import base64
import copy
import io
import json
import os
import sys
import tempfile
import time
import unittest
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from threading import Barrier
from unittest.mock import patch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from flask import Flask
from flask_login import LoginManager, UserMixin
from flask_limiter import Limiter
from flask_limiter.util import get_remote_address
from flask_sqlalchemy import SQLAlchemy
from itsdangerous import URLSafeTimedSerializer
from PIL import Image
import requests
from sqlalchemy import event
from sqlalchemy.exc import SQLAlchemyError

from mixed_food_analysis import (MealAnalysisError, analyze_image, apply_local_nutrition, calculate_meal,
                                 normalize_analysis, parse_model_content, prepare_image, _configured_providers,
                                 _attach_visual_geometry, _decompose_prepared_components,
                                 _needs_decomposition)
from mixed_food_routes import register_mixed_food_routes
from mixed_food_analysis import COMPACT_PROMPT, _PROVIDER_COOLDOWNS
from food_portion_estimate import attach_estimates


def fixture():
    result = {'food_detected': True, 'meal_name': '鸡肉米饭', 'assumptions': ['熟重估算'],
              'uncertainties': ['用油不确定'], 'suggestions': [], 'components': []}
    for name, grams, low, high, kind, nutrition in [
        ('熟米饭', 150, 120, 180, 'ingredient', (116, 2.6, 25.9, .3)),
        ('熟鸡胸肉', 100, 80, 120, 'ingredient', (165, 31, 0, 3.6)),
        ('额外用油', 10, 5, 15, 'oil', (900, 0, 0, 100)),
    ]:
        result['components'].append({'name': name, 'grams': grams, 'grams_min': low, 'grams_max': high,
                                    'kind': kind, 'confidence': 'medium', 'inferred': kind == 'oil',
                                    'per100g': dict(zip(('calories', 'protein', 'carbs', 'fat'), nutrition))})
    return result


def photo_data():
    buffer = io.BytesIO()
    Image.new('RGB', (128, 128), 'white').save(buffer, 'PNG')
    return 'data:image/png;base64,' + base64.b64encode(buffer.getvalue()).decode()


class CalculationTests(unittest.TestCase):
    def setUp(self):
        _PROVIDER_COOLDOWNS.clear()
        # Provider fallback tests exercise the nutrition request. Geometry is tested separately.
        geometry = patch('mixed_food_analysis._attach_visual_geometry')
        geometry.start()
        self.addCleanup(geometry.stop)
        self.addCleanup(_PROVIDER_COOLDOWNS.clear)

    def test_optional_photo_geometry_never_invalidates_nutrition(self):
        for visual in [None, {}, {'region': [0, 0, 2, 1]}, {'region': [True, 0, .5, .5]},
                       {'region': [.1, .2, .4, .3], 'contour': ['bad'], 'height_ratio': 'bad'}]:
            raw = fixture()
            raw['components'][0]['visual'] = visual
            raw['model_scene'] = {'container': 'bad', 'container_region': 'bad'}
            analysis = normalize_analysis(raw)
            self.assertEqual(calculate_meal(analysis)['totals']['calories'], 429)

    def test_photo_region_and_contour_survive_but_inferred_ingredients_cannot_be_located(self):
        raw = fixture()
        visual = {'region': [.1, .2, .4, .3], 'shape': 'mound', 'color': '#EEe5D3',
                  'contour': [[.1,.2],[.5,.2],[.5,.5],[.1,.5]], 'height_ratio': .06, 'layer': 2}
        raw['components'][0]['visual'] = copy.deepcopy(visual)
        raw['components'][2]['visual'] = copy.deepcopy(visual)
        raw['model_scene'] = {'container': 'bowl', 'container_region': [.02,.03,.9,.9]}
        analysis = normalize_analysis(raw)
        self.assertEqual(analysis['components'][0]['visual']['contour'], visual['contour'])
        self.assertEqual(analysis['components'][0]['visual']['color'], '#eee5d3')
        self.assertIsNone(analysis['components'][2]['visual'])
        self.assertEqual(analysis['model_scene']['container'], 'bowl')
        before = copy.deepcopy(calculate_meal(analysis)['totals'])
        analysis['components'][0]['visual']['height_ratio'] = .2
        analysis['components'][0]['visual']['region'] = [.1,.1,.7,.7]
        self.assertEqual(calculate_meal(analysis)['totals'], before)
        # Contract: the geometry feeds a SECOND, independent estimate that must
        # move with the photo evidence, while the nutrition totals above stay
        # bit-identical. Geometry never becomes the author of a calorie.
        flat = copy.deepcopy(analysis)
        flat['components'][0]['visual']['height_ratio'] = .055
        flat['components'][0]['visual']['region'] = [.1, .2, .4, .3]
        attach_estimates(flat, 1.5, 26, 0)
        tall = copy.deepcopy(flat)
        tall['components'][0]['visual']['height_ratio'] = .2
        tall['components'][0]['visual']['region'] = [.1, .1, .7, .7]
        attach_estimates(tall, 1.5, 26, 0)
        flat_grams = flat['components'][0]['portion_estimate']['grams']
        tall_grams = tall['components'][0]['portion_estimate']['grams']
        self.assertGreater(tall_grams, flat_grams * 2)
        self.assertEqual(calculate_meal(tall)['totals'], before)

    def test_portion_scale_needs_a_container_and_says_so(self):
        raw = fixture()
        raw['components'][0]['visual'] = {'region': [.1, .1, .4, .3], 'shape': 'mound', 'color': '#f2ead8'}
        raw['model_scene'] = {'container': 'plate', 'container_region': None}
        analysis = normalize_analysis(raw)
        attach_estimates(analysis, 1.5, 26, 0)
        self.assertFalse(analysis['portion_summary']['available'])
        self.assertEqual(analysis['components'][0]['portion_estimate']['reason'], 'no_container_scale')
        # The preset plate still yields an estimate when the vision box exists.
        raw = fixture()
        raw['components'][0]['visual'] = {'region': [.1, .1, .4, .3], 'shape': 'mound', 'color': '#f2ead8'}
        raw['model_scene'] = {'container': 'bowl', 'container_region': [.05,.05,.8,.7]}
        analysis = normalize_analysis(raw)
        attach_estimates(analysis, 1.5)
        self.assertTrue(analysis['portion_summary']['available'])
        self.assertEqual(analysis['components'][0]['portion_estimate']['plate_cm'], 14.0)

    def test_leaf_components_added_once(self):
        analysis = normalize_analysis(fixture())
        result = calculate_meal(analysis)
        self.assertEqual(result['totals'], {'calories': 429, 'protein': 34.9, 'carbs': 38.8, 'fat': 14.1})
        self.assertLess(result['calories_range']['min'], 429)
        self.assertGreater(result['calories_range']['max'], 429)

    def test_corrections_exclusions_and_consumed_fraction(self):
        analysis = normalize_analysis(fixture())
        edits = [{'id': 'c1', 'grams': 200}, {'id': 'c2', 'grams': 100}, {'id': 'c3', 'included': False}]
        result = calculate_meal(analysis, edits, 50)
        self.assertEqual(result['totals']['calories'], 199)
        self.assertEqual(result['total_grams'], 150)
        self.assertEqual(len(result['components']), 2)
        self.assertEqual(result['components'][0]['consumed_grams'], 100)

    def test_known_weight_scales_all_components(self):
        analysis = normalize_analysis(fixture(), 520)
        self.assertEqual(sum(c['grams'] for c in analysis['components']), 520)
        self.assertEqual(calculate_meal(analysis)['totals']['calories'], 858)

    def test_local_nutrition_uses_exact_name_and_cooking_state(self):
        raw = fixture()
        raw['components'][0]['cooking_method'] = '蒸熟'
        raw['components'][1]['cooking_method'] = '煎'
        analysis = normalize_analysis(raw)
        apply_local_nutrition(analysis, [
            {'name': '熟米饭', 'calories_per_100g': 130, 'protein': 2.7, 'carbs': 28, 'fat': .3},
            {'name': '鸡胸肉', 'calories_per_100g': 999, 'protein': 1, 'carbs': 1, 'fat': 1},
        ])
        self.assertEqual(analysis['components'][0]['per100g']['calories'], 130)
        self.assertEqual(analysis['components'][0]['nutrition_source'], 'local_database')
        self.assertEqual(analysis['components'][1]['per100g']['calories'], 165)

    def test_reject_invalid_or_missing_nutrition(self):
        for value in [-1, float('nan'), float('inf'), '100kcal', 'NaN', True]:
            raw = fixture()
            raw['components'][0]['per100g']['calories'] = value
            with self.subTest(value=value), self.assertRaises(MealAnalysisError):
                normalize_analysis(raw)
        raw = fixture()
        del raw['components'][0]['per100g']['protein']
        with self.assertRaises(MealAnalysisError):
            normalize_analysis(raw)

    def test_model_numeric_strings_normalized_but_user_edits_remain_strict(self):
        raw = fixture()
        raw['components'][0]['grams'] = '150'
        raw['components'][0]['per100g']['calories'] = '116'
        analysis = normalize_analysis(raw)
        self.assertEqual(calculate_meal(analysis)['totals']['calories'], 429)
        with self.assertRaises(MealAnalysisError):
            calculate_meal(analysis, [{'id': 'c1', 'grams': '150'}])

    def test_reject_duplicate_components_invalid_ranges_and_no_food(self):
        raw = fixture()
        raw['components'].append(copy.deepcopy(raw['components'][0]))
        with self.assertRaises(MealAnalysisError):
            normalize_analysis(raw)
        raw = fixture()
        raw['components'][0]['grams_min'] = 999
        with self.assertRaises(MealAnalysisError):
            normalize_analysis(raw)
        with self.assertRaises(MealAnalysisError) as error:
            normalize_analysis({'food_detected': False, 'components': []})
        self.assertEqual(error.exception.status, 422)

    def test_reject_empty_duplicate_and_unknown_edits(self):
        analysis = normalize_analysis(fixture())
        for edits in [[], [{'id': 'unknown', 'grams': 10}], [{'id': 'c1', 'grams': 10}] * 2,
                      [{'id': 'c1', 'included': False}], [{'id': 'c1', 'grams': -2}]]:
            with self.subTest(edits=edits), self.assertRaises(MealAnalysisError):
                calculate_meal(analysis, edits)

    def test_decode_real_image_and_reject_forged_image(self):
        prepared = prepare_image(photo_data())
        self.assertTrue(prepared.startswith('data:image/jpeg;base64,'))
        decoded = Image.open(io.BytesIO(base64.b64decode(prepared.split(',')[1])))
        self.assertEqual(decoded.size, (128, 128))
        for invalid in ['badbase64', 'data:image/jpeg;base64,' + base64.b64encode(b'<svg/>').decode(), None]:
            with self.assertRaises(MealAnalysisError):
                prepare_image(invalid)

    def test_model_json_and_truncation(self):
        payload = {'choices': [{'message': {'content': '```json\n' + json.dumps(fixture()) + '\n```'}}]}
        self.assertTrue(parse_model_content(payload)['food_detected'])
        payload['choices'][0]['finish_reason'] = 'length'
        with self.assertRaises(MealAnalysisError):
            parse_model_content(payload)

    @patch('mixed_food_analysis._configured_providers', return_value=[])
    def test_unconfigured_has_no_demo_result(self, _providers):
        with self.assertRaises(MealAnalysisError) as error:
            analyze_image('image')
        self.assertEqual(error.exception.code, 'not_configured')

    def test_free_visual_fallback_config_and_deduplication(self):
        with patch.dict(os.environ, {'GLM_API_KEY': 'test-only'}, clear=True):
            providers = _configured_providers()
            self.assertEqual([p[2] for p in providers], ['glm-4.6v-flash', 'glm-4.1v-thinking-flash'])
            self.assertTrue(all(p[3].endswith('/chat/completions') for p in providers))
            with patch.dict(os.environ, {'MIXED_FOOD_GLM_MODEL': 'glm-4.1v-thinking-flash'}):
                self.assertEqual(len(_configured_providers()), 1)
            with patch.dict(os.environ, {'MIXED_FOOD_GLM_FALLBACK_MODEL': ''}):
                self.assertEqual(len(_configured_providers()), 1)

    @patch('mixed_food_analysis.time.sleep')
    @patch('mixed_food_analysis.requests.post')
    @patch('mixed_food_analysis._configured_providers')
    def test_rate_limit_switches_to_other_free_model_before_retry(self, providers, post, sleep):
        providers.return_value = [('glm', 'test', model, 'https://example.invalid')
                                  for model in ('glm-4.6v-flash', 'glm-4.1v-thinking-flash')]
        busy = unittest.mock.Mock(status_code=429)
        busy.raise_for_status.side_effect = requests.HTTPError(response=busy)
        success = unittest.mock.Mock(status_code=200)
        success.json.return_value = {'choices': [{'message': {'content': json.dumps(fixture())}}]}
        post.side_effect = [busy, success]
        result = analyze_image('actual-photo', 'notes', 520)
        self.assertEqual(result['model'], 'glm-4.1v-thinking-flash')
        self.assertEqual(sum(c['grams'] for c in result['components']), 520)
        self.assertEqual([c.kwargs['json']['model'] for c in post.call_args_list],
                         ['glm-4.6v-flash', 'glm-4.1v-thinking-flash'])
        self.assertEqual(post.call_args.kwargs['json']['messages'][1]['content'][1]['image_url']['url'], 'actual-photo')
        sleep.assert_not_called()

    @patch('mixed_food_analysis.requests.post')
    @patch('mixed_food_analysis._configured_providers')
    def test_incomplete_primary_output_uses_valid_fallback(self, providers, post):
        providers.return_value = [('glm', 'test', model, 'https://example.invalid')
                                  for model in ('glm-4.6v-flash', 'glm-4.1v-thinking-flash')]
        incomplete = unittest.mock.Mock(status_code=200)
        incomplete.json.return_value = {'choices': [{'message': {'content': '{}'}}]}
        success = unittest.mock.Mock(status_code=200)
        success.json.return_value = {'choices': [{'message': {'content': json.dumps(fixture())}}]}
        post.side_effect = [incomplete, success]
        self.assertEqual(analyze_image('photo')['model'], 'glm-4.1v-thinking-flash')
        self.assertEqual(post.call_count, 2)

    @patch('mixed_food_analysis.time.sleep')
    @patch('mixed_food_analysis.requests.post')
    @patch('mixed_food_analysis._configured_providers')
    def test_invalid_endpoint_not_retried(self, providers, post, sleep):
        providers.return_value = [('doubao', 'test', 'missing', 'https://example.invalid')]
        missing = unittest.mock.Mock(status_code=404)
        missing.raise_for_status.side_effect = requests.HTTPError(response=missing)
        post.return_value = missing
        with self.assertRaises(MealAnalysisError) as error:
            analyze_image('photo')
        self.assertEqual(error.exception.code, 'provider_unavailable')
        self.assertEqual(post.call_count, 1)
        sleep.assert_not_called()

    @patch('mixed_food_analysis.requests.post')
    @patch('mixed_food_analysis._configured_providers')
    def test_provider_fallback_uses_real_second_response(self, providers, post):
        providers.return_value = [('doubao', 'test', 'missing', 'https://example.invalid'),
                                  ('glm', 'test', 'glm-4.6v-flash', 'https://example.invalid')]
        response = unittest.mock.Mock()
        response.json.return_value = {'choices': [{'message': {'content': json.dumps(fixture())}}]}
        post.side_effect = [requests.ConnectionError(), response]
        result = analyze_image('image')
        self.assertEqual(result['provider'], 'glm')
        self.assertEqual(post.call_count, 2)
        self.assertEqual(post.call_args.kwargs['json']['thinking'], {'type': 'disabled'})

    @patch('mixed_food_analysis.requests.post')
    @patch('mixed_food_analysis._configured_providers')
    def test_socket_permission_error_has_specific_actionable_message(self, providers, post):
        providers.return_value = [('glm', 'test', 'glm-4.6v-flash', 'https://example.invalid')]
        post.side_effect = requests.ConnectionError(
            'HTTPSConnectionPool: Failed to establish a new connection: [WinError 10013] access denied')
        with self.assertRaises(MealAnalysisError) as error:
            analyze_image('actual-photo')
        self.assertEqual(error.exception.code, 'network_restricted')
        self.assertEqual(error.exception.status, 503)
        self.assertIn('联网权限', str(error.exception))
        self.assertEqual(post.call_count, 1)

    @patch('mixed_food_analysis.requests.post')
    @patch('mixed_food_analysis._configured_providers')
    def test_connection_failure_is_distinct_from_model_analysis_failure(self, providers, post):
        providers.return_value = [('glm', 'test', 'glm-4.6v-flash', 'https://example.invalid')]
        post.side_effect = requests.ConnectionError('DNS resolution failed')
        with self.assertRaises(MealAnalysisError) as error:
            analyze_image('actual-photo')
        self.assertEqual(error.exception.code, 'provider_network_error')
        self.assertIn('服务端网络', str(error.exception))

    @patch('mixed_food_analysis.time.sleep')
    @patch('mixed_food_analysis.requests.post')
    @patch('mixed_food_analysis._configured_providers')
    def test_busy_provider_returns_real_analysis_after_cooldown(self, providers, post, sleep):
        providers.return_value = [('glm', 'test', 'glm-4.6v-flash', 'https://example.invalid')]
        busy = unittest.mock.Mock(status_code=429, headers={'Retry-After': '40'})
        busy.raise_for_status.side_effect = requests.HTTPError(response=busy)
        success = unittest.mock.Mock(status_code=200)
        success.json.return_value = {'choices': [{'message': {'content': json.dumps(fixture())}}]}
        post.side_effect = [busy, success]
        with patch('mixed_food_analysis.time.monotonic', return_value=100) as clock:
            with self.assertRaises(MealAnalysisError) as error:
                analyze_image('image')
            self.assertEqual(error.exception.code, 'provider_busy')
            self.assertEqual(error.exception.retry_after, 40)
            post.assert_called_once()

            clock.return_value = 140
            result = analyze_image('image')
        self.assertEqual(result['provider'], 'glm')
        self.assertEqual(calculate_meal(result)['totals']['calories'], 429)
        self.assertEqual(post.call_count, 2)
        sleep.assert_not_called()

    @patch('mixed_food_analysis.time.sleep')
    @patch('mixed_food_analysis.requests.post')
    @patch('mixed_food_analysis._configured_providers')
    def test_persistent_busy_has_actionable_error_and_no_fabricated_result(self, providers, post, sleep):
        providers.return_value = [('glm', 'test', 'glm-4.6v-flash', 'https://example.invalid')]
        busy = unittest.mock.Mock(status_code=429)
        busy.raise_for_status.side_effect = requests.HTTPError(response=busy)
        post.return_value = busy
        with self.assertRaises(MealAnalysisError) as error:
            analyze_image('image')
        self.assertEqual(error.exception.code, 'provider_busy')
        self.assertGreater(error.exception.retry_after, 0)
        post.assert_called_once()
        sleep.assert_not_called()


class GeometryTests(unittest.TestCase):
    @patch('mixed_food_analysis.requests.post')
    def test_geometry_is_bound_to_food_ids_and_xyxy_becomes_xywh(self, post):
        analysis = normalize_analysis(fixture())
        totals = copy.deepcopy(calculate_meal(analysis)['totals'])
        response = unittest.mock.Mock()
        response.json.return_value = {'choices': [{'message': {'content': json.dumps({
            'parts': [
                {'id': 'c1', 'bbox': [.2,.3,.6,.7], 'shape': 'mound', 'color': '#e0c080'},
                {'id': 'c3', 'bbox': [0,0,1,1]},  # Inferred oil must never acquire a photo position.
                {'id': 'unknown', 'bbox': [0,0,1,1]},
            ], 'container': 'bowl', 'container_bbox': [.1,.1,.9,.9],
        })}}]}
        post.return_value = response
        _attach_visual_geometry(analysis, 'actual-photo', ('glm', 'test', 'glm-4.6v-flash', 'https://example.invalid'), time.monotonic()+80)
        region = analysis['components'][0]['visual']['region']
        for actual, expected in zip(region, [.2,.3,.4,.4]):
            self.assertAlmostEqual(actual, expected)
        self.assertIsNone(analysis['components'][2]['visual'])
        self.assertEqual(analysis['model_scene']['container'], 'bowl')
        self.assertEqual(calculate_meal(analysis)['totals'], totals)
        payload = post.call_args.kwargs['json']
        self.assertEqual(payload['messages'][1]['content'][1]['image_url']['url'], 'actual-photo')
        self.assertNotIn('c3', payload['messages'][1]['content'][0]['text'])

    @patch('mixed_food_analysis.requests.post')
    def test_geometry_failure_and_time_budget_keep_valid_nutrition(self, post):
        analysis = normalize_analysis(fixture())
        original = copy.deepcopy(analysis)
        post.side_effect = requests.Timeout()
        _attach_visual_geometry(analysis, 'photo', ('glm', 'test', 'model', 'https://example.invalid'), time.monotonic()+30)
        self.assertEqual(analysis, original)
        post.reset_mock()
        _attach_visual_geometry(analysis, 'photo', ('glm', 'test', 'model', 'https://example.invalid'), time.monotonic()+5)
        post.assert_not_called()


class DecompositionTests(unittest.TestCase):
    def test_mixed_name_is_decomposed_even_when_provider_calls_it_an_ingredient(self):
        self.assertTrue(_needs_decomposition({
            'name': '炒鸡丁配蔬菜', 'kind': 'ingredient', 'inferred': False,
        }))
        self.assertFalse(_needs_decomposition({
            'name': '鸡胸肉', 'kind': 'ingredient', 'inferred': False,
        }))

    def prepared_analysis(self):
        raw = {
            'food_detected': True, 'meal_name': '炒鸡丁配蔬菜', 'assumptions': [],
            'uncertainties': [], 'suggestions': [],
            'components': [{
                'name': '炒鸡丁配蔬菜', 'kind': 'prepared', 'cooking_method': '炒',
                'grams': 240, 'grams_min': 180, 'grams_max': 320,
                'confidence': 'medium', 'inferred': False,
                'per100g': {'calories': 160, 'protein': 14, 'carbs': 8, 'fat': 7},
            }],
        }
        return normalize_analysis(raw)

    @patch('mixed_food_analysis.requests.post')
    def test_empty_decomposition_uses_explicit_name_fallback(self, post):
        analysis = self.prepared_analysis()
        parent = analysis['components'][0]
        parent['name'] = '\u7092\u9e21\u4e01\u914d\u852c\u83dc'
        parent['evidence'] = '\u7167\u7247\u4e2d\u53ef\u89c1\u9e21\u4e01\u3001\u82a5\u83dc\u3001\u8fa3\u6912'
        response = unittest.mock.Mock(status_code=200)
        response.json.return_value = {'choices': [{'message': {'content': json.dumps({'groups': []})}}]}
        post.return_value = response
        before = calculate_meal(analysis)['totals']
        _decompose_prepared_components(analysis, 'photo', ('glm', 'test', 'glm-4.1v-thinking-flash', 'https://example.invalid'),
                                       time.monotonic() + 60)
        self.assertGreaterEqual(len(analysis['components']), 2)
        self.assertTrue(all(item['decomposed'] and item['confidence'] == 'low' for item in analysis['components']))
        self.assertEqual(calculate_meal(analysis)['totals'], before)

    @patch('mixed_food_analysis.requests.post')
    def test_prepared_dish_is_replaced_by_leaf_components_and_nutrition_is_conserved(self, post):
        analysis = self.prepared_analysis()
        response = unittest.mock.Mock(status_code=200)
        response.json.return_value = {'choices': [{'message': {'content': json.dumps({
            'groups': [{
                'parent_id': 'c1',
                'parts': [
                    {'name': '熟鸡肉块', 'kind': 'ingredient', 'grams': 120, 'grams_min': 90,
                     'grams_max': 160, 'confidence': 'medium', 'inferred': False,
                     'evidence': '可见浅色鸡肉块',
                     'per100g': {'calories': 180, 'protein': 25, 'carbs': 0, 'fat': 7}},
                    {'name': '青椒', 'kind': 'ingredient', 'grams': 80, 'grams_min': 50,
                     'grams_max': 120, 'confidence': 'medium', 'inferred': False,
                     'evidence': '可见绿色椒块',
                     'per100g': {'calories': 25, 'protein': 1, 'carbs': 5, 'fat': .2}},
                ],
            }],
        })}}]}
        post.return_value = response
        before = calculate_meal(analysis)['totals']
        _decompose_prepared_components(analysis, 'photo', ('glm', 'test', 'glm-4.1v-thinking-flash', 'https://example.invalid'),
                                       time.monotonic() + 60)
        self.assertEqual([item['id'] for item in analysis['components']], ['c1-1', 'c1-2'])
        self.assertEqual([item['parent_name'] for item in analysis['components']], ['炒鸡丁配蔬菜', '炒鸡丁配蔬菜'])
        self.assertAlmostEqual(sum(item['grams'] for item in analysis['components']), 240, places=5)
        self.assertEqual(calculate_meal(analysis)['totals'], before)
        self.assertIn('复合菜按照片中可见的主料拆解', analysis['assumptions'][-1])

    @patch('mixed_food_analysis.requests.post')
    def test_invalid_or_timed_out_decomposition_keeps_parent(self, post):
        analysis = self.prepared_analysis()
        post.side_effect = requests.Timeout()
        _decompose_prepared_components(analysis, 'photo', ('glm', 'test', 'glm-4.1v-thinking-flash', 'https://example.invalid'),
                                       time.monotonic() + 60)
        self.assertEqual([item['id'] for item in analysis['components']], ['c1'])
        post.reset_mock()
        _decompose_prepared_components(analysis, 'photo', ('glm', 'test', 'glm-4.1v-thinking-flash', 'https://example.invalid'),
                                       time.monotonic() + 5)
        post.assert_not_called()


class RouteTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        app = Flask('mixed-food-tests')
        directory = tempfile.TemporaryDirectory()
        cls.addClassCleanup(directory.cleanup)
        path = Path(directory.name, 'mixed-food.db').as_posix()
        app.config.update(TESTING=True, SECRET_KEY='only-for-tests', SQLALCHEMY_DATABASE_URI=f'sqlite:///{path}',
                          SQLALCHEMY_TRACK_MODIFICATIONS=False, RATELIMIT_ENABLED=False)
        db = SQLAlchemy(app)
        def dispose():
            with app.app_context():
                db.engine.dispose()
        cls.addClassCleanup(dispose)
        login = LoginManager(app)
        class User(UserMixin, db.Model):
            id = db.Column(db.Integer, primary_key=True)
        class Meal(db.Model):
            id = db.Column(db.Integer, primary_key=True)
            user_id = db.Column(db.Integer, nullable=False)
            date = db.Column(db.Date)
            meal_type = db.Column(db.String(20))
            food_name = db.Column(db.String(100))
            quantity = db.Column(db.Float)
            amount = db.Column(db.Float)
            unit = db.Column(db.String(10))
            calories = db.Column(db.Integer)
            protein = db.Column(db.Float)
            carbs = db.Column(db.Float)
            fat = db.Column(db.Float)
            food_description = db.Column(db.Text)
            analysis_result = db.Column(db.JSON)
        @login.user_loader
        def load_user(user_id):
            return db.session.get(User, int(user_id))
        serialize = lambda meal: {'id': meal.id, 'calories': meal.calories, 'protein': meal.protein,
                                  'quantity': meal.quantity, 'mixed_food': meal.analysis_result['mixed_food']}
        cls.limiter = Limiter(get_remote_address, app=app, enabled=False)
        cls.MixedMealSave = register_mixed_food_routes(app, db, User, Meal, serialize, cls.limiter)
        cls.app, cls.db, cls.User, cls.Meal = app, db, User, Meal
        with app.app_context():
            db.create_all()
            db.session.add_all([User(id=1), User(id=2)])
            db.session.commit()

    def setUp(self):
        self.client = self.app.test_client()
        with self.app.app_context():
            self.MixedMealSave.query.delete()
            self.Meal.query.delete()
            self.db.session.commit()

    def login(self, user_id=1):
        with self.client.session_transaction() as session:
            session['_user_id'] = str(user_id)
            session['_fresh'] = True

    def analyze(self):
        raw = fixture()
        raw['components'][0]['visual'] = {'region': [.1,.2,.4,.3], 'shape': 'mound', 'color': '#eee5d3'}
        raw['model_scene'] = {'container': 'bowl', 'container_region': [.05,.1,.8,.8]}
        analysis = normalize_analysis(raw)
        analysis.update(provider='test-provider', model='test', elapsed_ms=1)
        with patch('mixed_food_routes.analyze_image', return_value=analysis):
            response = self.client.post('/api/food/mixed-analyze', json={'image_data': photo_data()})
        self.assertEqual(response.status_code, 200)
        return response.get_json()['data']

    def test_photo_geometry_survives_signed_save_without_changing_totals(self):
        analysis = self.analyze()
        self.assertIsNotNone(analysis['components'][0]['visual'])
        self.login()
        response = self.client.post('/api/food/mixed-save', json={
            'analysis_token': analysis['analysis_token'], 'meal_type': 'lunch',
            'components': [{'id': 'c1', 'grams': 150}, {'id': 'c2', 'grams': 100}, {'id': 'c3', 'grams': 10}],
            'model_scene': {'container': 'forged'}, 'visual': {'height_ratio': 999},
        })
        self.assertEqual(response.status_code, 201)
        saved = response.get_json()['data']
        self.assertEqual(saved['calories'], 429)
        self.assertEqual(saved['mixed_food']['model_scene'], analysis['model_scene'])
        self.assertEqual(saved['mixed_food']['components'][0]['visual'], analysis['components'][0]['visual'])

    def test_plate_calibration_adds_a_second_opinion_without_touching_nutrition(self):
        raw = fixture()
        raw['components'][0]['visual'] = {'region': [.1,.2,.4,.3], 'shape': 'mound', 'color': '#eee5d3'}
        raw['model_scene'] = {'container': 'bowl', 'container_region': [.05,.1,.8,.8]}
        built = normalize_analysis(raw)
        built.update(provider='test-provider', model='test', elapsed_ms=1)
        def post(**extra):
            with patch('mixed_food_routes.analyze_image', return_value=built):
                response = self.client.post('/api/food/mixed-analyze',
                                            json={'image_data': photo_data(), **extra})
            self.assertEqual(response.status_code, 200)
            return response.get_json()['data']
        preset = post()
        calibrated = post(plate_diameter_cm=30, plate_tilt_deg=0)
        # Both runs agree on the model's portion and on every calorie; only the
        # independent geometry estimate is allowed to move with the calibration.
        self.assertTrue(preset['portion_summary']['available'])
        self.assertEqual(preset['portion_summary']['model_grams'], calibrated['portion_summary']['model_grams'])
        self.assertEqual(preset['totals'], calibrated['totals'])
        self.assertGreater(calibrated['portion_summary']['geometry_grams'],
                           preset['portion_summary']['geometry_grams'] * 2)
        self.assertEqual(calibrated['portion_summary']['plate_cm'], 30)
        # Calibration is not part of the cache key: it re-uses the vision result.
        self.assertTrue(calibrated['cache_hit'])

    def test_anonymous_analyze_then_login_and_save_corrected_nutrients(self):
        analysis = self.analyze()
        response = self.client.post('/api/food/mixed-save', json={})
        self.assertEqual(response.status_code, 401)
        self.login()
        data = {'analysis_token': analysis['analysis_token'], 'meal_type': 'lunch', 'date': '2026-10-25',
                'consumed_percent': 50, 'components': [{'id': 'c1', 'grams': 200},
                  {'id': 'c2', 'grams': 100}, {'id': 'c3', 'included': False}],
                'totals': {'calories': 99999}}
        response = self.client.post('/api/food/mixed-save', json=data)
        self.assertEqual(response.status_code, 201)
        saved = response.get_json()['data']
        self.assertEqual(saved['calories'], 199)
        self.assertEqual(saved['quantity'], 150)
        repeated = self.client.post('/api/food/mixed-save', json=data)
        self.assertEqual(repeated.status_code, 200)
        self.assertEqual(repeated.get_json()['data']['id'], saved['id'])
        revised_retry = self.client.post('/api/food/mixed-save', json={**data, 'consumed_percent': 75})
        self.assertEqual(revised_retry.status_code, 200)
        self.assertEqual(revised_retry.get_json()['data'], saved)
        with self.app.app_context():
            self.assertEqual(self.Meal.query.count(), 1)
            record = self.Meal.query.one()
            self.assertEqual(record.analysis_result['mixed_food']['totals']['calories'], record.calories)
            self.assertEqual(len(record.analysis_result['mixed_food']['components']), 2)
            self.assertEqual(record.analysis_result['log_meta']['source'], 'scan')

    def test_concurrent_requests_commit_only_one_record(self):
        analysis = self.analyze()
        self.login()
        with self.client.session_transaction() as session:
            browser_session = dict(session)
        data = {'analysis_token': analysis['analysis_token'], 'meal_type': 'lunch'}

        before_flush = Barrier(2)
        def synchronize_new_save(session, _context, _instances):
            if any(isinstance(obj, self.MixedMealSave) for obj in session.new):
                before_flush.wait(timeout=10)

        def submit():
            client = self.app.test_client()
            with client.session_transaction() as session:
                session.update(browser_session)
            result = client.post('/api/food/mixed-save', json=data)
            return result.status_code, result.get_json()

        # Pause both requests after their lookups, so neither can pass via the
        # sequential retry shortcut and the database must resolve the race.
        session_class = self.db.session.session_factory.class_
        event.listen(session_class, 'before_flush', synchronize_new_save)
        try:
            with ThreadPoolExecutor(max_workers=2) as workers:
                results = list(workers.map(lambda _: submit(), range(2)))
        finally:
            event.remove(session_class, 'before_flush', synchronize_new_save)

        self.assertEqual(sorted(status for status, _ in results), [200, 201], results)
        first, second = [payload['data'] for _, payload in results]
        self.assertEqual(first, second)
        with self.app.app_context():
            self.assertEqual(self.Meal.query.one().id, first['id'])
            key = self.MixedMealSave.query.one()
            self.assertEqual((key.user_id, key.analysis_id, key.meal_id), (1, analysis['analysis_id'], first['id']))

    def test_legacy_record_is_reused_only_for_its_owner(self):
        analysis = self.analyze()
        with self.app.app_context():
            self.db.session.add(self.Meal(id=42, user_id=1, calories=15, quantity=10,
                                          analysis_result={'mixed_food': {}, 'log_meta': {'analysis_id': analysis['analysis_id']}}))
            self.db.session.commit()
        data = {'analysis_token': analysis['analysis_token'], 'meal_type': 'lunch'}
        self.login(1)
        legacy = self.client.post('/api/food/mixed-save', json=data)
        self.assertEqual(legacy.status_code, 200)
        self.assertEqual(legacy.get_json()['data']['id'], 42)
        self.assertEqual(legacy.get_json()['data']['calories'], 15)
        self.login(2)
        fresh = self.client.post('/api/food/mixed-save', json=data)
        self.assertEqual(fresh.status_code, 201)
        retry = self.client.post('/api/food/mixed-save', json=data)
        self.assertEqual(retry.status_code, 200)
        self.assertEqual(retry.get_json()['data'], fresh.get_json()['data'])
        with self.app.app_context():
            self.assertEqual(self.Meal.query.count(), 2)
            self.assertEqual(self.MixedMealSave.query.one().user_id, 2)

    def test_same_analysis_can_be_saved_once_per_account(self):
        analysis = self.analyze()
        data = {'analysis_token': analysis['analysis_token'], 'meal_type': 'lunch'}
        self.login(1)
        first = self.client.post('/api/food/mixed-save', json=data)
        self.login(2)
        second = self.client.post('/api/food/mixed-save', json=data)
        self.assertEqual([first.status_code, second.status_code], [201, 201])
        self.assertNotEqual(first.get_json()['data']['id'], second.get_json()['data']['id'])
        with self.app.app_context():
            self.assertEqual(self.MixedMealSave.query.filter_by(analysis_id=analysis['analysis_id']).count(), 2)

    def test_failure_rolls_back_both_rows_and_allows_retry(self):
        analysis = self.analyze()
        self.login()
        data = {'analysis_token': analysis['analysis_token'], 'meal_type': 'lunch'}
        session_class = self.db.session.session_factory.class_
        def fail_commit_after_flush(session):
            session.flush()
            raise SQLAlchemyError('commit failure')

        with patch.object(session_class, 'commit', autospec=True, side_effect=fail_commit_after_flush):
            failed = self.client.post('/api/food/mixed-save', json=data)
        self.assertEqual(failed.status_code, 500)
        self.assertEqual(failed.get_json()['code'], 'save_failed')
        with self.app.app_context():
            self.assertEqual(self.Meal.query.count(), 0)
            self.assertEqual(self.MixedMealSave.query.count(), 0)
        self.assertEqual(self.client.post('/api/food/mixed-save', json=data).status_code, 201)

    def test_deleting_meal_allows_a_new_save(self):
        analysis = self.analyze()
        self.login()
        data = {'analysis_token': analysis['analysis_token'], 'meal_type': 'lunch'}
        self.assertEqual(self.client.post('/api/food/mixed-save', json=data).status_code, 201)
        with self.app.app_context():
            self.db.session.delete(self.Meal.query.one())
            self.db.session.commit()
            self.assertEqual(self.MixedMealSave.query.count(), 0)
        self.assertEqual(self.client.post('/api/food/mixed-save', json=data).status_code, 201)

    def test_token_tampering_expiry_and_browser_binding(self):
        analysis = self.analyze()
        self.login()
        data = {'analysis_token': analysis['analysis_token'] + 'tampered', 'meal_type': 'dinner'}
        self.assertEqual(self.client.post('/api/food/mixed-save', json=data).status_code, 400)
        signed = URLSafeTimedSerializer(self.app.config['SECRET_KEY'], salt='mixed-food-v1')
        decoded = signed.loads(analysis['analysis_token'])
        with patch('itsdangerous.timed.time.time', return_value=1):
            data['analysis_token'] = signed.dumps(decoded)
        self.assertEqual(self.client.post('/api/food/mixed-save', json=data).status_code, 410)
        data['analysis_token'] = analysis['analysis_token']
        with self.client.session_transaction() as session:
            session['mixed_food_nonce'] = 'different-browser'
        self.assertEqual(self.client.post('/api/food/mixed-save', json=data).status_code, 403)

    def test_reject_bad_request_before_calling_provider(self):
        with patch('mixed_food_routes.analyze_image') as provider:
            for data in [[], {}, {'image_data': photo_data(), 'total_weight_g': -1},
                         {'image_data': 'not-image'}]:
                self.assertEqual(self.client.post('/api/food/mixed-analyze', json=data).status_code, 400)
            provider.assert_not_called()

    def test_success_cache_is_session_bound_and_notes_and_weight_sensitive(self):
        analysis = normalize_analysis(fixture())
        analysis.update(provider='test', model='test', elapsed_ms=1)
        payload = {'image_data': photo_data()}
        with patch('mixed_food_routes.analyze_image', return_value=analysis) as provider:
            first = self.client.post('/api/food/mixed-analyze', json=payload).get_json()['data']
            second = self.client.post('/api/food/mixed-analyze', json=payload).get_json()['data']
            self.assertFalse(first['cache_hit'])
            self.assertTrue(second['cache_hit'])
            self.assertEqual(provider.call_count, 1)
            self.client.post('/api/food/mixed-analyze', json={**payload, 'notes':'少油'})
            self.client.post('/api/food/mixed-analyze', json={**payload, 'total_weight_g':400})
            self.app.test_client().post('/api/food/mixed-analyze', json=payload)
            self.assertEqual(provider.call_count, 4)

    def test_food_outline_is_separate_cached_and_does_not_change_saved_nutrition(self):
        food=[[[.1,.2],[.8,.2],[.9,.9],[.1,.9]]]
        with patch('mixed_food_routes.locate_food_foreground',return_value={'food_regions':food,'non_food_regions':[]}) as locate:
            first=self.client.post('/api/food/foreground',json={'image_data':photo_data()})
            second=self.client.post('/api/food/foreground',json={'image_data':photo_data()})
            self.assertEqual(first.status_code,200)
            self.assertEqual(second.get_json()['data']['food_regions'],food)
            self.assertTrue(second.get_json()['data']['cache_hit'])
            self.assertEqual(locate.call_count,1)

    def test_failed_analysis_is_not_cached_and_retry_header_is_returned(self):
        analysis = normalize_analysis(fixture())
        analysis.update(provider='test', model='test', elapsed_ms=1)
        failure = MealAnalysisError('限流', 'provider_busy', 503, retry_after=7)
        with patch('mixed_food_routes.analyze_image', side_effect=[failure, analysis]) as provider:
            first = self.client.post('/api/food/mixed-analyze', json={'image_data':photo_data()})
            self.assertEqual(first.status_code, 503)
            self.assertEqual(first.headers['Retry-After'], '7')
            self.assertEqual(first.get_json()['retry_after'], 7)
            second = self.client.post('/api/food/mixed-analyze', json={'image_data':photo_data()})
            self.assertEqual(second.status_code, 200)
            self.assertEqual(provider.call_count, 2)


if __name__ == '__main__':
    unittest.main()

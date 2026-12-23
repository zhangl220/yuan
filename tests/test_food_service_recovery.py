"""Recovery tests use mocked providers, isolated cache and no user database."""
import copy
import json
import sys
import threading
import unittest
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from unittest.mock import Mock, patch

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from food_analysis_cache import AnalysisResultCache
from mixed_food_analysis import (COMPACT_PROMPT, MealAnalysisError, _PROVIDER_COOLDOWNS,
    _PROVIDER_FAILURES, _PROVIDER_IN_FLIGHT, _cool_provider, _provider_cooldown,
    _retry_after, _vision_post, analyze_image, calculate_meal, normalize_analysis)
from test_mixed_food import fixture


def answer(raw):
    result=Mock(status_code=200)
    result.json.return_value={'choices':[{'message':{'content':json.dumps(raw)}}]}
    return result


def unavailable(status, retry_after=None):
    import requests
    result=Mock(status_code=status,headers={'Retry-After':str(retry_after)} if retry_after else {})
    result.raise_for_status.side_effect=requests.HTTPError(response=result)
    return result


def compact_fixture():
    source=fixture()
    source['items']=[[
        row['name'],row['kind'],'熟制',row['grams'],row['grams_min'],row['grams_max'],
        *[row['per100g'][key] for key in ('calories','protein','carbs','fat')],
        row['confidence'],row['inferred'],'照片可见','#d6c5a0','chunks','chunk',
    ] for row in source.pop('components')]
    return source


class RecoveryTests(unittest.TestCase):
    def setUp(self):
        _PROVIDER_COOLDOWNS.clear()
        self.addCleanup(_PROVIDER_COOLDOWNS.clear)
        _PROVIDER_FAILURES.clear()
        _PROVIDER_IN_FLIGHT.clear()
        self.addCleanup(_PROVIDER_FAILURES.clear)
        self.addCleanup(_PROVIDER_IN_FLIGHT.clear)
        for name in ('_refine_visual_inventory','_decompose_prepared_components','refine_photo_fragments','_attach_visual_geometry'):
            mocked=patch('mixed_food_analysis.'+name)
            mocked.start(); self.addCleanup(mocked.stop)

    def test_compact_schema_requires_all_nutrition_and_keeps_totals(self):
        compact=compact_fixture()
        self.assertEqual(calculate_meal(normalize_analysis(compact))['totals']['calories'],429)
        for value in (None,'120kcal',True):
            invalid=copy.deepcopy(compact)
            invalid['items'][0][6]=value
            with self.assertRaises(MealAnalysisError): normalize_analysis(invalid)
        compact['items'][0].pop()
        with self.assertRaises(MealAnalysisError): normalize_analysis(compact)

    @patch('mixed_food_analysis.time.sleep')
    @patch('mixed_food_analysis._configured_providers',return_value=[('glm','test','model','https://example.invalid')])
    @patch('mixed_food_analysis.requests.post')
    def test_malformed_response_gets_one_compact_retry_using_the_same_photo(self, post, providers, sleep):
        broken=answer({})
        broken.json.return_value['choices'][0]['message']['content']='{"food_detected":true, invalid'
        post.side_effect=[broken,answer(compact_fixture())]
        result=analyze_image('actual-photo','少油')
        self.assertEqual(calculate_meal(result)['totals']['calories'],429)
        self.assertEqual(post.call_count,2)
        payload=post.call_args.kwargs['json']
        self.assertEqual(payload['messages'][0]['content'],COMPACT_PROMPT)
        self.assertEqual(payload['messages'][1]['content'][1]['image_url']['url'],'actual-photo')

    @patch('mixed_food_analysis.time.sleep')
    @patch('mixed_food_analysis._configured_providers',return_value=[('glm','test','model','https://example.invalid')])
    @patch('mixed_food_analysis.requests.post')
    def test_persistent_invalid_output_stops_without_filling_in_nutrition(self, post, providers, sleep):
        post.return_value=answer({'food_detected':True,'items':[['missing nutrition']]})
        with self.assertRaises(MealAnalysisError) as error: analyze_image('photo')
        self.assertEqual(error.exception.code,'invalid_model_output')
        self.assertEqual(post.call_count,2)

    @patch('mixed_food_analysis._configured_providers',return_value=[('glm','test','busy','https://example.invalid'),('glm','test','healthy','https://example.invalid')])
    @patch('mixed_food_analysis.requests.post')
    def test_recently_busy_provider_is_skipped_on_the_next_photo(self, post, providers):
        post.side_effect=[unavailable(429),answer(fixture()),answer(fixture())]
        self.assertEqual(analyze_image('first-photo')['model'],'healthy')
        self.assertEqual(analyze_image('another-photo')['model'],'healthy')
        self.assertEqual([call.kwargs['json']['model'] for call in post.call_args_list],['busy','healthy','healthy'])

    @patch('mixed_food_analysis.time.sleep')
    @patch('mixed_food_analysis._configured_providers',return_value=[('glm','test','model','https://example.invalid')])
    @patch('mixed_food_analysis.requests.post')
    def test_retry_after_is_honoured_without_an_unbounded_retry_loop(self, post, providers, sleep):
        post.side_effect=[unavailable(429,7),answer(fixture())]
        with self.assertRaises(MealAnalysisError) as error:
            analyze_image('photo')
        self.assertEqual(error.exception.code, 'provider_busy')
        self.assertEqual(error.exception.retry_after, 7)
        sleep.assert_not_called()
        self.assertEqual(post.call_count, 1)
        # Refreshes and different photos cannot bypass the same provider cooldown.
        with self.assertRaises(MealAnalysisError):
            analyze_image('another-photo')
        self.assertEqual(post.call_count, 1)

    def test_retry_after_keeps_long_deadlines_and_supports_http_dates(self):
        import time
        from email.utils import formatdate
        self.assertEqual(_retry_after(unavailable(429, 600)), 600)
        response = unavailable(429)
        response.headers['Retry-After'] = formatdate(time.time() + 180, usegmt=True)
        self.assertIn(_retry_after(response), (179, 180))
        for invalid in ('nonsense', 'nan', 'inf'):
            response.headers['Retry-After'] = invalid
            self.assertIsNone(_retry_after(response))

    def test_repeated_rate_limits_back_off_without_shortening_a_deadline(self):
        provider = ('glm', 'test', 'backoff', 'https://example.invalid')
        with patch('mixed_food_analysis.time.monotonic', return_value=100):
            _cool_provider(provider, 'rate_limited')
            self.assertEqual(_provider_cooldown(provider), ('rate_limited', 30))
        with patch('mixed_food_analysis.time.monotonic', return_value=131):
            _cool_provider(provider, 'rate_limited')
            self.assertEqual(_provider_cooldown(provider), ('rate_limited', 60))
            _cool_provider(provider, 'rate_limited', 5)
            self.assertEqual(_provider_cooldown(provider), ('rate_limited', 60))

    @patch('mixed_food_analysis.requests.post')
    def test_concurrent_photos_do_not_start_two_calls_to_the_same_model(self, post):
        provider = ('glm', 'test', 'serial', 'https://example.invalid')
        entered, release = threading.Event(), threading.Event()
        def respond(*args, **kwargs):
            entered.set()
            self.assertTrue(release.wait(2))
            return answer(fixture())
        post.side_effect = respond
        with ThreadPoolExecutor(max_workers=2) as pool:
            owner = pool.submit(_vision_post, provider, {}, (1, 1))
            self.assertTrue(entered.wait(1))
            try:
                with self.assertRaises(MealAnalysisError) as error:
                    _vision_post(provider, {}, (1, 1))
                self.assertEqual(error.exception.code, 'provider_in_flight')
                self.assertEqual(post.call_count, 1)
            finally:
                release.set()
            self.assertEqual(owner.result().status_code, 200)
        self.assertNotIn(provider, _PROVIDER_IN_FLIGHT)

    @patch('mixed_food_analysis.requests.post')
    def test_optional_task_429_cools_primary_and_later_modelling_requests(self, post):
        provider = ('glm', 'test', 'shared', 'https://example.invalid')
        post.return_value = unavailable(429, 45)
        response = _vision_post(provider, {}, (1, 1))
        self.assertEqual(response.status_code, 429)
        with self.assertRaises(MealAnalysisError) as error:
            _vision_post(provider, {}, (1, 1))
        self.assertEqual(error.exception.code, 'provider_busy')
        self.assertEqual(error.exception.retry_after, 45)
        self.assertEqual(post.call_count, 1)

    @patch('mixed_food_analysis._configured_providers',return_value=[('doubao','test','missing','https://example.invalid'),('glm','test','healthy','https://example.invalid')])
    @patch('mixed_food_analysis.requests.post')
    def test_missing_endpoint_is_cooled_down_after_one_failure(self, post, providers):
        post.side_effect=[unavailable(404),answer(fixture()),answer(fixture())]
        analyze_image('first-photo'); analyze_image('second-photo')
        self.assertEqual([call.kwargs['json']['model'] for call in post.call_args_list],['missing','healthy','healthy'])

    @patch('mixed_food_analysis._configured_providers',return_value=[('glm','test','model','https://example.invalid')])
    @patch('mixed_food_analysis.requests.post')
    def test_unexpected_optional_modelling_failure_cannot_discard_valid_nutrition(self, post, providers):
        post.return_value=answer(fixture())
        with patch('mixed_food_analysis._refine_visual_inventory',side_effect=RuntimeError('optional failure')):
            result=analyze_image('photo')
        self.assertEqual(calculate_meal(result)['totals']['calories'],429)
        self.assertEqual(post.call_count,1)


class CacheTests(unittest.TestCase):
    def test_cache_copies_values_expires_and_has_bounded_size(self):
        clock=[0]
        cache=AnalysisResultCache(ttl=10,max_entries=1,clock=lambda:clock[0])
        compute=Mock(return_value={'components':[{'grams':50}]})
        first,hit=cache.get_or_compute('a',compute)
        self.assertFalse(hit)
        first['components'][0]['grams']=999
        self.assertEqual(cache.get_or_compute('a',compute)[0]['components'][0]['grams'],50)
        clock[0]=11
        cache.get_or_compute('a',compute)
        self.assertEqual(compute.call_count,2)
        cache.get_or_compute('b',compute); cache.get_or_compute('a',compute)
        self.assertEqual(compute.call_count,4)

    def test_failures_are_not_cached(self):
        cache=AnalysisResultCache()
        compute=Mock(side_effect=[ValueError('failed'),{'ok':True}])
        with self.assertRaises(ValueError): cache.get_or_compute('a',compute)
        self.assertEqual(cache.get_or_compute('a',compute),({'ok':True},False))

    def test_concurrent_duplicate_requests_only_call_compute_once(self):
        cache=AnalysisResultCache()
        started,release=threading.Event(),threading.Event()
        def compute():
            started.set()
            if not release.wait(2): raise TimeoutError('test did not release owner')
            return {'ok':True}
        compute=Mock(side_effect=compute)
        with ThreadPoolExecutor(max_workers=6) as pool:
            first=pool.submit(cache.get_or_compute,'a',compute)
            self.assertTrue(started.wait(1))
            rest=[pool.submit(cache.get_or_compute,'a',compute) for _ in range(5)]
            release.set()
            self.assertEqual(first.result(),({'ok':True},False))
            for future in rest: self.assertEqual(future.result(),({'ok':True},True))
        self.assertEqual(compute.call_count,1)


if __name__=='__main__': unittest.main()

"""Photo inventory, fragment geometry and recipe provenance regression checks."""
import base64
import copy
import json
import sys
import time
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from mixed_food_analysis import (normalize_analysis, normalize_visual, calculate_meal,
                                 _attach_visual_geometry, _refine_visual_inventory, _needs_decomposition,
                                 parse_model_content, MealAnalysisError, locate_food_foreground, _PROVIDER_COOLDOWNS)
from food_recipe_reference import RecipeSearchParser, RecipeSiteParser, _external_url, lookup_recipe_references
from food_image_geometry import refine_photo_fragments


def raw_inventory(names=('炒鸡丁',)):
    return {'food_detected': True, 'meal_name': '混合炒菜', 'components': [
        {'name': name, 'grams': 100, 'grams_min': 70, 'grams_max': 140, 'kind': 'ingredient',
         'detail_level': 'leaf', 'cooking_method': '炒', 'inferred': False,
         'per100g': {'calories': 120, 'protein': 20 if index == 0 else 2,
                     'carbs': 0 if index == 0 else 5, 'fat': 3}}
        for index, name in enumerate(names)]}


class InventoryTests(unittest.TestCase):
    def test_food_and_nonfood_outlines_are_optional_validated_and_preserved(self):
        raw=raw_inventory()
        food=[[[.1,.2],[.8,.2],[.9,.9],[.1,.9]]]
        raw['model_scene']={'food_regions':food,'non_food_regions':[None,[[0,0],[True,0],[1,1]],[[.3,.3],[.4,.3],[.4,.4]]]}
        result=normalize_analysis(raw)
        self.assertEqual(result['model_scene']['food_regions'],food)
        self.assertEqual(len(result['model_scene']['non_food_regions']),1)
        self.assertEqual(calculate_meal(result)['totals']['calories'],120)

    def test_detailed_optional_outline_is_bounded_instead_of_discarded(self):
        import math
        raw=raw_inventory()
        raw['model_scene']={'food_regions':[[[.5+.4*math.cos(i*math.tau/80),.5+.4*math.sin(i*math.tau/80)] for i in range(80)]]}
        result=normalize_analysis(raw)
        self.assertEqual(len(result['model_scene']['food_regions'][0]),32)

    @patch('mixed_food_analysis._configured_providers',return_value=[('glm','outline-test','glm-4.6v-flash','https://example.invalid')])
    @patch('mixed_food_analysis.requests.post')
    def test_independent_food_outline_uses_real_photo_and_never_makes_nutrition(self,post,providers):
        _PROVIDER_COOLDOWNS.clear()
        food=[[[.1,.2],[.8,.2],[.9,.9],[.1,.9]]]
        response=Mock(status_code=200)
        response.json.return_value={'choices':[{'message':{'content':json.dumps({'food_regions':food,'non_food_regions':[]})}}]}
        post.return_value=response
        result=locate_food_foreground('actual-photo')
        self.assertEqual(result['food_regions'],food)
        self.assertNotIn('components',result)
        self.assertEqual(post.call_args.kwargs['json']['messages'][1]['content'][1]['image_url']['url'],'actual-photo')

    @patch('mixed_food_analysis.refine_food_foreground',side_effect=lambda _image,scene:scene)
    @patch('mixed_food_analysis._configured_providers',return_value=[
        ('glm','outline-fallback-test','glm-4.6v-flash','https://example.invalid'),
        ('glm','outline-fallback-test','glm-4.1v-thinking-flash','https://example.invalid')])
    @patch('mixed_food_analysis.requests.post')
    def test_outline_rate_limit_switches_to_slower_fallback(self,post,providers,refine):
        import requests
        _PROVIDER_COOLDOWNS.clear()
        food=[[[.1,.2],[.8,.2],[.9,.9],[.1,.9]]]
        busy=Mock(status_code=429,headers={'Retry-After':'30'})
        busy.raise_for_status.side_effect=requests.HTTPError(response=busy)
        good=Mock(status_code=200)
        good.json.return_value={'choices':[{'message':{'content':json.dumps({'food_regions':food})}}]}
        post.side_effect=[busy,good]
        try:
            result=locate_food_foreground('real-photo')
            self.assertEqual(result['food_regions'],food)
            self.assertEqual(post.call_count,2)
            self.assertGreater(post.call_args.kwargs['timeout'][1],14)
            self.assertEqual(post.call_args.kwargs['json']['max_tokens'],6000)
            self.assertEqual(post.call_args.kwargs['json']['model'],'glm-4.1v-thinking-flash')
        finally:
            _PROVIDER_COOLDOWNS.clear()

    def test_complete_json_with_trailing_explanation_is_accepted_but_partial_json_is_not(self):
        raw = raw_inventory()
        payload = {'choices': [{'message': {'content': json.dumps(raw) + '\n```\n以上为照片估算。'}}]}
        self.assertEqual(parse_model_content(payload), raw)
        payload['choices'][0]['message']['content'] = '{"food_detected": true, "components": ['
        with self.assertRaises(MealAnalysisError):
            parse_model_content(payload)

    def test_omitted_closing_brace_before_array_end_does_not_invent_nutrition(self):
        content = '{"food_detected":true,"components":[{"name":"test","visual":{"color":"#ffffff"}]}'
        parsed = parse_model_content({'choices': [{'message': {'content': content}}]})
        self.assertEqual(parsed['components'][0]['visual']['color'], '#ffffff')
        with self.assertRaises(MealAnalysisError):
            normalize_analysis(parsed)

    def test_fragments_are_validated_and_tiny_edge_pieces_survive(self):
        geometry = normalize_visual({'cut': 'dice', 'pieces': [
            [.995, .995, .005, .005, 10], [True, 0, .1, .1], [.1, .1, .001, .2],
            [.9, .9, .2, .2], [.1, .1, .1, .1, 400], ['bad']]})
        self.assertEqual(len(geometry['pieces']), 1)
        self.assertAlmostEqual(geometry['region'][2], .005)
        self.assertAlmostEqual(geometry['region'][0] + geometry['region'][2], 1)
        self.assertIsNone(normalize_visual(geometry, inferred=True))

    def test_whole_food_is_one_piece_and_leaf_is_not_decomposed_again(self):
        visual = {'cut': 'whole', 'pieces': [[.1, .1, .2, .2], [.5, .5, .2, .2]]}
        self.assertEqual(len(normalize_visual(visual)['pieces']), 1)
        self.assertFalse(_needs_decomposition({'name': '炒鸡丁', 'kind': 'ingredient', 'detail_level': 'leaf'}))

    def test_model_cut_synonyms_and_missing_cut_keep_photo_refinement_usable(self):
        for supplied, expected in (('cubes', 'dice'), ('segments', 'segment'), ('切片', 'slice'), ('完整', 'whole')):
            visual = normalize_visual({'shape': 'chunks', 'cut': supplied, 'pieces': [[.1,.1,.2,.2], [.5,.5,.2,.2]]})
            self.assertEqual(visual['cut'], expected)
            self.assertEqual(len(visual['pieces']), 1 if expected == 'whole' else 2)
        visual = normalize_visual({'shape': 'unknown', 'pieces': [[.1,.1,.2,.2]]})
        self.assertEqual(visual['cut'], 'chunk')
        self.assertTrue(visual['cut_inferred'])

    def test_colour_and_cut_can_survive_without_fabricated_photo_coordinates(self):
        visual = normalize_visual({'shape': 'chunks', 'color': '#CC3322', 'cut': 'dice'})
        self.assertEqual(visual['color'], '#cc3322')
        self.assertIsNone(visual['region'])
        self.assertNotIn('pieces', visual)
        self.assertIsNone(normalize_visual({'shape': 'chunks', 'color': '#cc3322', 'cut': 'dice'}, inferred=True))

    def test_visible_region_with_uncertain_identity_is_modelled_as_low_confidence(self):
        raw = raw_inventory(('黄色食材块',))
        raw['components'][0].update(inferred=True, confidence='high', evidence='照片可见黄色块，推测为菠萝，也可能是土豆',
            visual={'color': '#e0c560', 'shape': 'chunks', 'cut': 'dice'})
        part = normalize_analysis(raw)['components'][0]
        self.assertFalse(part['inferred'])
        self.assertTrue(part['identity_uncertain'])
        self.assertEqual(part['confidence'], 'low')
        self.assertIsNotNone(part['visual'])

    @patch('mixed_food_analysis.requests.post')
    def test_full_photo_reinspection_replaces_incomplete_meat_nutrition(self, post):
        analysis = normalize_analysis(raw_inventory())
        analysis_id = analysis['analysis_id']
        revised = raw_inventory(('炒鸡丁', '熟青椒块', '熟土豆丁'))
        response = Mock()
        response.json.return_value = {'choices': [{'message': {'content': json.dumps(revised)}}]}
        post.return_value = response
        _refine_visual_inventory(analysis, 'real-photo', ('other', 'test', 'vision', 'https://example.invalid'), time.monotonic()+60)
        self.assertEqual(len(analysis['components']), 3)
        self.assertGreater(calculate_meal(analysis)['totals']['carbs'], 0)
        self.assertEqual(analysis['analysis_id'], analysis_id)
        self.assertNotIn('coverage_warning', analysis)
        self.assertEqual(post.call_args.kwargs['json']['messages'][1]['content'][1]['image_url']['url'], 'real-photo')

    @patch('mixed_food_analysis.requests.post')
    def test_incomplete_reinspection_is_flagged_and_cannot_erase_result(self, post):
        analysis = normalize_analysis(raw_inventory())
        original = copy.deepcopy(analysis['components'])
        post.side_effect = __import__('requests').Timeout()
        _refine_visual_inventory(analysis, 'photo', ('other', 'test', 'vision', 'https://example.invalid'), time.monotonic()+60)
        self.assertEqual(analysis['components'], original)
        self.assertTrue(analysis['coverage_warning'])

    @patch('mixed_food_analysis.requests.post')
    def test_three_ingredient_stir_fry_is_audited_for_omitted_fourth_food(self, post):
        analysis = normalize_analysis(raw_inventory(('鸡肉丁', '绿色茎段', '红椒')))
        revised = raw_inventory(('鸡肉丁', '绿色茎段', '红椒', '黄色蔬菜块'))
        response = Mock()
        response.json.return_value = {'choices': [{'message': {'content': json.dumps(revised)}}]}
        post.return_value = response
        _refine_visual_inventory(analysis, 'photo', ('other', 'test', 'vision', 'https://example.invalid'), time.monotonic()+60)
        self.assertEqual(len(analysis['components']), 4)
        self.assertNotIn('coverage_warning', analysis)

    @patch('mixed_food_analysis.requests.post')
    def test_fragment_positions_are_not_overwritten_by_geometry_followup(self, post):
        analysis = normalize_analysis(raw_inventory())
        visual = normalize_visual({'cut': 'dice', 'pieces': [[.1,.1,.08,.08], [.8,.8,.07,.09]]})
        analysis['components'][0]['visual'] = copy.deepcopy(visual)
        _attach_visual_geometry(analysis, 'photo', ('other', 'test', 'vision', 'https://example.invalid'), time.monotonic()+60)
        post.assert_not_called()
        self.assertEqual(analysis['components'][0]['visual'], visual)

    def test_optional_candidates_cannot_break_nutrition(self):
        for candidates in (None, 'bad', {}, [None, {'name': ''}, {'name': '炒鸡丁', 'confidence': '99%'}]):
            raw = raw_inventory()
            raw['dish_candidates'] = candidates
            result = normalize_analysis(raw)
            self.assertEqual(calculate_meal(result)['totals']['calories'], 120)
            self.assertTrue(all(row['confidence'] in ('high', 'medium', 'low') for row in result['dish_candidates']))


class RecipeReferenceTests(unittest.TestCase):
    def test_recipe_search_site_extracts_dish_and_actual_ingredient_list(self):
        parser = RecipeSiteParser()
        parser.feed('<p class="name"><a href="/recipe/106017410/">辣炒土豆鸡丁</a></p>'
                    '<p class="ing ellipsis"><a>鸡胸肉</a>、<span>土豆</span>、辣椒</p>'
                    '<p class="name"><a href="/recipe/106446829/">宫保鸡丁</a></p><p class="ing">鸡肉、花生</p>')
        rows = parser.finish()
        self.assertEqual(len(rows), 2)
        self.assertEqual(rows[0]['url'], 'https://www.xiachufang.com/recipe/106017410/')
        self.assertIn('土豆', rows[0]['snippet'])

    def test_real_search_result_markup_and_redirect_urls(self):
        url = 'https://www.xiachufang.com/recipe/123456/'
        redirect = 'https://www.bing.com/ck/a?u=a1' + base64.urlsafe_b64encode(url.encode()).decode().rstrip('=')
        parser = RecipeSearchParser()
        parser.feed(f'<ol><li class="b_algo"><h2><a href="{redirect}">鸡丁<em>炒青椒</em>做法</a></h2>'
                    '<div class="b_caption"><p>鸡肉、青椒、干椒，切丁翻炒。</p></div></li></ol>')
        self.assertEqual(parser.results[0]['url'], url)
        self.assertIn('青椒', parser.results[0]['snippet'])
        for unsafe in ('javascript:alert(1)', 'https://user:password@example.com', 'http://localhost/a',
                       'https://www.bing.com/ck/a?u=a1%%%'):
            self.assertIsNone(_external_url(unsafe))

    @patch('food_recipe_reference.requests.get')
    def test_unavailable_online_search_returns_no_fabricated_sources(self, get):
        get.side_effect = __import__('requests').Timeout()
        self.assertEqual(lookup_recipe_references('炒鸡丁'), [])
        self.assertEqual(get.call_args.kwargs['params'], {'q': '炒鸡丁 做法 食材'})


class PhotoFragmentTests(unittest.TestCase):
    def test_foreground_refinement_keeps_food_and_excludes_neutral_plate(self):
        import io
        from PIL import Image,ImageDraw
        from food_foreground import refine_food_foreground
        photo=Image.new('RGB',(160,120),'white')
        draw=ImageDraw.Draw(photo)
        draw.rectangle((30,30,75,90),fill='#338833')
        draw.rectangle((78,35,125,85),fill='#e4d0be')
        buffer=io.BytesIO();photo.save(buffer,format='PNG')
        image='data:image/png;base64,'+base64.b64encode(buffer.getvalue()).decode()
        scene={'food_regions':[[[.16,.2],[.82,.2],[.82,.8],[.16,.8]]],'non_food_regions':[]}
        original=copy.deepcopy(scene)
        result=refine_food_foreground(image,scene)
        self.assertEqual(scene,original)
        mask=result['foreground_mask'];pixels=[]
        for index,length in enumerate(mask['runs']): pixels.extend([index%2]*length)
        self.assertEqual(len(pixels),160*120)
        self.assertEqual(pixels[10*160+10],0)
        self.assertEqual(pixels[50*160+50],1)
        self.assertEqual(pixels[50*160+100],1)

    def image_scene(self, same_color=False):
        import io
        from PIL import Image, ImageDraw
        photo = Image.new('RGB', (400, 300), 'white')
        draw = ImageDraw.Draw(photo)
        regions = {}
        parts = []
        for index, color in enumerate(('#cc3322', '#cc3322' if same_color else '#338833')):
            regions[index] = []
            for row in range(2):
                for column in range(3):
                    x, y = 30 + column*120, 25 + row*140 + index*50
                    draw.rectangle((x, y, x+32, y+28), fill=color)
                    regions[index].append((x, y, x+32, y+28))
            parts.append({'name': '食材'+str(index), 'inferred': False, 'visual': {'cut': 'dice', 'color': color}})
        parts.append({'name': '推测配料', 'inferred': True, 'visual': {'cut': 'dice', 'color': '#ffffff'}})
        buffer = io.BytesIO()
        photo.save(buffer, format='PNG')
        return {'components': parts}, 'data:image/png;base64,'+base64.b64encode(buffer.getvalue()).decode(), regions

    def test_fragment_positions_come_from_pixels_and_never_inferred_ingredients(self):
        scene, image, regions = self.image_scene()
        original_names = [part['name'] for part in scene['components']]
        inferred = copy.deepcopy(scene['components'][2])
        refine_photo_fragments(scene, image)
        for index, part in enumerate(scene['components'][:2]):
            self.assertGreaterEqual(len(part['visual']['pieces']), 4)
            self.assertEqual(part['visual']['geometry_source'], 'photo_color_segmentation')
            self.assertEqual(len(part['visual']['fragment_details']), len(part['visual']['pieces']))
            for x,y,w,h,*_ in part['visual']['pieces']:
                cx, cy = (x+w/2)*400, (y+h/2)*300
                self.assertTrue(any(left <= cx <= right and top <= cy <= bottom for left,top,right,bottom in regions[index]))
        self.assertEqual(scene['components'][2], inferred)
        self.assertEqual([part['name'] for part in scene['components']], original_names)

    def test_similar_colours_are_not_falsely_separated(self):
        scene, image, _ = self.image_scene(same_color=True)
        before = copy.deepcopy(scene)
        refine_photo_fragments(scene, image)
        self.assertEqual(scene, before)


if __name__ == '__main__':
    unittest.main()

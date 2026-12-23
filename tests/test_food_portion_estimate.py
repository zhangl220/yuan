"""The second portion estimate must be arithmetic, honest, and side-effect free."""
import copy
import math
import unittest

import food_portion_estimate as portion


def component(**overrides):
    base = {'name': '白米饭', 'kind': 'ingredient', 'cooking_method': '蒸熟',
            'grams': 150.0, 'grams_min': 100.0, 'grams_max': 200.0, 'confidence': 'high',
            'per100g': {'calories': 116.0, 'protein': 2.6, 'carbs': 25.9, 'fat': .3},
            'visual': {'region': [.1, .1, .2, .1], 'shape': 'mound', 'color': '#f2ead8',
                       'height_ratio': .055, 'layer': 0}}
    base.update(overrides)
    return base


def analysis(**overrides):
    data = {'components': [component()],
            'model_scene': {'container': 'plate', 'container_region': [.06, .06, .8, .56]}}
    data.update(overrides)
    return data


class FoodClassTests(unittest.TestCase):
    def test_name_evidence_beats_shape(self):
        self.assertEqual(portion.food_class('白米饭', 'mound'), 'rice')
        self.assertEqual(portion.food_class('清炒西兰花', 'leaf'), 'leaf_cooked')
        self.assertEqual(portion.food_class('生菜沙拉', 'leaf'), 'leaf_raw')
        self.assertEqual(portion.food_class('鸡胸肉', 'chunks'), 'poultry')
        self.assertEqual(portion.food_class('红烧牛肉', 'chunks'), 'meat')
        self.assertEqual(portion.food_class('水煮蛋', 'egg'), 'egg')

    def test_oil_and_sauce_kinds_win_over_generic_names(self):
        self.assertEqual(portion.food_class('未知', 'generic', kind='oil'), 'fat')
        self.assertEqual(portion.food_class('未知', 'generic', kind='sauce'), 'sauce')

    def test_density_ordering_matches_intuition(self):
        # A heap of leaves must never be as heavy as the same volume of rice.
        leaves = portion.FOOD_CLASSES['leaf_raw']['density']
        rice = portion.FOOD_CLASSES['rice']['density']
        oil = portion.FOOD_CLASSES['fat']['density']
        self.assertLess(leaves, rice)
        self.assertLess(rice, oil)


class TiltTests(unittest.TestCase):
    def test_manual_angle_wins(self):
        cosine, source = portion.tilt_cosine([.05, .05, .8, .56], 2.0, tilt_deg=45)
        self.assertAlmostEqual(cosine, math.cos(math.radians(45)), places=6)
        self.assertEqual(source, 'manual')

    def test_plate_box_aspect_is_a_free_tilt_estimate(self):
        # 0.8 wide, 0.4 tall in normalized units at aspect 2 -> 0.2 height in width units.
        cosine, source = portion.tilt_cosine([.1, .1, .8, .4], 2.0)
        self.assertAlmostEqual(cosine, .25, places=6)
        self.assertEqual(source, 'container_box')

    def test_implausible_or_missing_box_falls_back(self):
        self.assertEqual(portion.tilt_cosine(None, 2.0)[1], 'default')
        self.assertEqual(portion.tilt_cosine([.1, .1, .8, .1], 2.0)[1], 'default')

    def test_tilt_is_clamped(self):
        self.assertGreaterEqual(portion.tilt_cosine([.1, .1, .8, .5], 2.0, tilt_deg=180)[0], 0)
        cosine, _ = portion.tilt_cosine([.1, .1, .8, .5], 2.0, tilt_deg=-30)
        self.assertAlmostEqual(cosine, 1.0, places=6)


class AreaTests(unittest.TestCase):
    def test_fragments_beat_bbox(self):
        visual = {'pieces': [[.1, .1, .2, .1], [.4, .1, .2, .1]], 'region': [.1, .1, .5, .1]}
        area, source = portion.fragment_area(visual, 2.0)
        self.assertEqual(source, 'photo_fragments')
        self.assertAlmostEqual(area, (0.02 / 2) * 2, places=9)

    def test_contour_uses_the_shoelace_area(self):
        square = [[.2, .2], [.4, .2], [.4, .4], [.2, .4]]
        area, source = portion.fragment_area({'contour': square}, 2.0)
        self.assertEqual(source, 'model_contour')
        self.assertAlmostEqual(area, .04 / 2, places=9)

    def test_bbox_fallback_documents_its_fill_factor(self):
        area, source = portion.fragment_area({'region': [.1, .1, .2, .1]}, 2.0)
        self.assertEqual(source, 'bbox_fill_estimate')
        self.assertAlmostEqual(area, .2 * .1 * .68 / 2, places=9)

    def test_no_geometry_means_no_area(self):
        self.assertEqual(portion.fragment_area({}, 2.0), (None, 'none'))


class EstimateTests(unittest.TestCase):
    def test_hand_computed_rice_example(self):
        # No pieces/contour: the box path applies its documented 0.68 fill factor.
        estimate = portion.estimate_portion(component(), analysis()['model_scene'], 2.0, 26.0, 0)
        self.assertTrue(estimate['available'])
        expected_area = .2 * .1 * .68 / 2 * 32.5 ** 2
        # container 0.8 wide with a 26 cm plate -> 32.5 cm per normalized unit
        self.assertAlmostEqual(estimate['cm_per_norm'], 32.5, places=2)
        self.assertAlmostEqual(estimate['area_cm2'], expected_area, places=1)
        self.assertAlmostEqual(estimate['height_cm'], 3.2, places=2)
        self.assertAlmostEqual(estimate['volume_cm3'], expected_area * 3.2 * .68, places=1)
        self.assertAlmostEqual(estimate['grams'], expected_area * 3.2 * .68 * .78, delta=.1)
        self.assertEqual(estimate['density_class'], 'rice')
        self.assertEqual(estimate['area_source'], 'bbox_fill_estimate')

    def test_measured_fragments_beat_the_box(self):
        measured = component()
        measured['visual'] = {**measured['visual'], 'pieces': [[.1, .1, .2, .1]]}
        estimate = portion.estimate_portion(measured, analysis()['model_scene'], 2.0, 26.0, 0)
        self.assertEqual(estimate['area_source'], 'photo_fragments')
        self.assertAlmostEqual(estimate['area_cm2'], .01 * 32.5 ** 2, places=1)

    def test_tilt_scales_the_area_by_one_over_cosine(self):
        flat = portion.estimate_portion(component(), analysis()['model_scene'], 2.0, 26.0, 0)
        tilted = portion.estimate_portion(component(), analysis()['model_scene'], 2.0, 26.0, 60)
        self.assertAlmostEqual(tilted['area_cm2'] / flat['area_cm2'], 2.0, places=1)

    def test_plate_diameter_drives_the_whole_scale(self):
        small = portion.estimate_portion(component(), analysis()['model_scene'], 2.0, 20.0, 0)
        large = portion.estimate_portion(component(), analysis()['model_scene'], 2.0, 40.0, 0)
        self.assertAlmostEqual(large['grams'] / small['grams'], 4.0, places=1)

    def test_gram_sclae_is_linear_in_area(self):
        big = component()
        big['visual'] = {**big['visual'], 'region': [.1, .1, .4, .2]}
        small = portion.estimate_portion(component(), analysis()['model_scene'], 2.0, 26.0, 0)
        heavy = portion.estimate_portion(big, analysis()['model_scene'], 2.0, 26.0, 0)
        self.assertAlmostEqual(heavy['area_cm2'] / small['area_cm2'], 4.0, places=1)

    def test_relative_height_ratio_moves_the_heap(self):
        tall = component()
        tall['visual'] = {**tall['visual'], 'height_ratio': .11}
        short = portion.estimate_portion(component(), analysis()['model_scene'], 2.0, 26.0, 0)
        high = portion.estimate_portion(tall, analysis()['model_scene'], 2.0, 26.0, 0)
        self.assertGreater(high['grams'], short['grams'] * 1.8)
        self.assertLessEqual(high['height_cm'], 12.0)

    def test_leaf_pile_is_lighter_than_rice_for_the_same_footprint(self):
        salad = component(name='生菜沙拉', cooking_method='生')
        salad['visual'] = {**salad['visual'], 'shape': 'leaf'}
        rice = portion.estimate_portion(component(), analysis()['model_scene'], 2.0, 26.0, 0)
        leaves = portion.estimate_portion(salad, analysis()['model_scene'], 2.0, 26.0, 0)
        self.assertLess(leaves['grams'], rice['grams'] * .5)

    def test_explicit_reasons_instead_of_invented_numbers(self):
        self.assertEqual(portion.estimate_portion(component(visual=None), analysis()['model_scene'], 2.0)['reason'],
                         'no_photo_geometry')
        self.assertEqual(portion.estimate_portion(component(), analysis()['model_scene'], None)['reason'],
                         'no_image_size')
        self.assertEqual(portion.estimate_portion(component(), {'container_region': None}, 2.0)['reason'],
                         'no_container_scale')

    def test_area_larger_than_the_plate_is_refused(self):
        huge = component()
        huge['visual'] = {**huge['visual'], 'region': [0, 0, .95, .95], 'pieces': [[0, 0, .95, .95]]}
        self.assertEqual(portion.estimate_portion(huge, analysis()['model_scene'], 2.0, 12.0)['reason'],
                         'area_exceeds_plate')

    def test_unknown_container_uses_a_preset_plate(self):
        estimate = portion.estimate_portion(component(), {'container': 'bowl', 'container_region': [.1, .1, .8, .5]},
                                            2.0)
        self.assertTrue(estimate['available'])
        self.assertEqual(estimate['plate_cm'], 14.0)
        self.assertAlmostEqual(estimate['cos_tilt'], .3125, delta=.001)


class AttachTests(unittest.TestCase):
    def test_nutrition_is_bit_identical_and_the_second_opinion_is_new(self):
        data = analysis()
        before = copy.deepcopy(data)
        portion.attach_estimates(data, 2.0, 26.0, 0)
        # The invariant the rest of the pipeline relies on: grams and per100g untouched.
        self.assertEqual(data['components'][0]['grams'], before['components'][0]['grams'])
        self.assertEqual(data['components'][0]['per100g'], before['components'][0]['per100g'])
        self.assertTrue(data['components'][0]['portion_estimate']['available'])
        self.assertTrue(data['portion_summary']['available'])

    def test_changing_geometry_moves_the_estimate_but_not_the_nutrition(self):
        first, second = analysis(), analysis()
        second['components'][0]['visual'] = {**second['components'][0]['visual'], 'region': [.1, .1, .4, .2]}
        portion.attach_estimates(first, 2.0, 26.0, 0)
        portion.attach_estimates(second, 2.0, 26.0, 0)
        self.assertEqual(first['components'][0]['grams'], second['components'][0]['grams'])
        self.assertGreater(second['components'][0]['portion_estimate']['grams'],
                           first['components'][0]['portion_estimate']['grams'] * 1.5)

    def test_disagreement_downgrades_confidence_and_says_so(self):
        data = analysis()
        # Measured fragments are strong evidence, so a 40% gap is already a conflict.
        data['components'][0]['visual'] = {**data['components'][0]['visual'],
                                           'pieces': [[.1, .1, .2, .1]]}
        data['components'][0]['grams'] = 60.0     # model overestimates about 3x
        data['components'][0]['grams_min'] = 50.0
        data['components'][0]['grams_max'] = 70.0
        portion.attach_estimates(data, 2.0, 26.0, 0)
        self.assertEqual(data['components'][0]['portion_estimate']['area_source'], 'photo_fragments')
        self.assertTrue(data['components'][0]['portion_conflict'])
        self.assertEqual(data['components'][0]['confidence'], 'low')
        self.assertTrue(data['portion_summary']['conflict'])
        self.assertIn('相差', data['portion_summary']['note'])

    def test_a_box_only_area_needs_a_larger_gap_before_it_raises_an_alarm(self):
        data = analysis()
        data['components'][0]['grams'] = 30.0     # box area is ~18 g, so this is a ~40% gap
        data['components'][0]['grams_min'] = 24.0
        data['components'][0]['grams_max'] = 36.0
        portion.attach_estimates(data, 2.0, 26.0, 0)
        estimate = data['components'][0]['portion_estimate']
        self.assertEqual(estimate['area_source'], 'bbox_fill_estimate')
        self.assertGreater(abs(estimate['disagreement_pct']), 40)
        self.assertFalse(estimate['conflict'])
        self.assertEqual(data['components'][0]['confidence'], 'high')

    def test_agreement_keeps_confidence(self):
        data = analysis()
        geometry = portion.estimate_portion(data['components'][0], data['model_scene'], 2.0, 26.0, 0)
        data['components'][0]['grams'] = geometry['grams']
        data['components'][0]['grams_min'] = geometry['grams'] * .8
        data['components'][0]['grams_max'] = geometry['grams'] * 1.2
        portion.attach_estimates(data, 2.0, 26.0, 0)
        self.assertFalse(data['components'][0].get('portion_conflict', False))
        self.assertEqual(data['components'][0]['confidence'], 'high')

    def test_unlocatable_meal_reports_the_missing_reason(self):
        data = analysis(model_scene={'container': 'plate', 'container_region': None})
        portion.attach_estimates(data, 2.0)
        self.assertFalse(data['portion_summary']['available'])
        self.assertIn('缺少可用的照片位置或标尺', data['portion_summary']['note'])
        self.assertEqual(data['components'][0]['portion_estimate']['reason'], 'no_container_scale')

    def test_image_aspect_of_a_real_data_url(self):
        import base64
        import io
        from PIL import Image
        buffer = io.BytesIO()
        Image.new('RGB', (800, 400)).save(buffer, 'JPEG')
        url = 'data:image/jpeg;base64,' + base64.b64encode(buffer.getvalue()).decode()
        self.assertAlmostEqual(portion.image_aspect(url), 2.0, places=3)
        self.assertIsNone(portion.image_aspect('not-an-image'))


if __name__ == '__main__':
    unittest.main()

import os
import sys
import unittest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from app import parse_natural_language_food


class AiAnalysisFallbackTest(unittest.TestCase):
    def test_food_parser_returns_stable_shape_without_api_key(self):
        old_key = os.environ.pop('GEMINI_API_KEY', None)
        try:
            result = parse_natural_language_food('一碗米饭和100克鸡胸肉', 'lunch')
        finally:
            if old_key:
                os.environ['GEMINI_API_KEY'] = old_key

        self.assertIn('success', result)
        self.assertIn('food_items', result)
        self.assertIn('original_description', result)
        self.assertEqual(result['original_description'], '一碗米饭和100克鸡胸肉')


if __name__ == '__main__':
    unittest.main()

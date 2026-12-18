import unittest

from main import extract_ocr_result, split_typable_text


class ExtractOcrResultTests(unittest.TestCase):
    def test_legacy_result_shape(self):
        results = [
            [[[0, 0], [10, 0], [10, 10], [0, 10]], ("Hello", 0.92)],
            [[[0, 20], [10, 20], [10, 30], [0, 30]], ("World", 0.88)],
        ]

        text, confidence = extract_ocr_result(results)

        self.assertEqual(text, "Hello\nWorld")
        self.assertAlmostEqual(confidence, 90.0)

    def test_modern_dict_shape(self):
        results = {
            "rec_texts": ["OCR", "works"],
            "rec_scores": [0.95, 0.85],
        }

        text, confidence = extract_ocr_result(results)

        self.assertEqual(text, "OCR\nworks")
        self.assertAlmostEqual(confidence, 90.0)

    def test_empty_result(self):
        text, confidence = extract_ocr_result([])

        self.assertEqual(text, "")
        self.assertEqual(confidence, 0.0)

    def test_nested_modern_dict_shape(self):
        results = {
            "res": {
                "rec_texts": ["Fast", "OCR"],
                "rec_scores": [0.99, 0.91],
            }
        }

        text, confidence = extract_ocr_result(results)

        self.assertEqual(text, "Fast\nOCR")
        self.assertAlmostEqual(confidence, 95.0)

    def test_typable_segments_split_special_keys(self):
        segments = split_typable_text("Hello\tworld\nNext")

        self.assertEqual(segments, ["Hello", "\t", "world", "\n", "Next"])

    def test_typable_segments_preserve_empty_text(self):
        self.assertEqual(split_typable_text(""), [""])


if __name__ == "__main__":
    unittest.main()

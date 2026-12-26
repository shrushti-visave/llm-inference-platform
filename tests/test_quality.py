import json
import tempfile
import unittest
from pathlib import Path

from quality.compare_quality import compare
from quality.evaluate_quality import answer_letter


class QualityTests(unittest.TestCase):
    def test_answer_parser_and_strict_format_are_distinct(self):
        self.assertEqual(answer_letter("A"), "A")
        self.assertEqual(answer_letter("a."), "A")
        self.assertEqual(answer_letter("B because the sum is 12"), "B")
        self.assertIsNone(answer_letter("The answer is B"))

    def test_comparison_requires_matching_dataset_and_model_revision(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            common = {"record_type": "manifest", "model_id": "model", "model_revision": "sha", "dataset_sha256": "data"}
            baseline = root / "base.jsonl"
            quantized = root / "quant.jsonl"
            baseline.write_text("\n".join(json.dumps(x) for x in [
                {**common, "label": "none"},
                {"record_type": "quality_case", "case_id": "a", "exact_match": True},
                {"record_type": "quality_case", "case_id": "b", "exact_match": False},
            ]), encoding="utf-8")
            quantized.write_text("\n".join(json.dumps(x) for x in [
                {**common, "label": "bitsandbytes-4bit"},
                {"record_type": "quality_case", "case_id": "a", "exact_match": True},
                {"record_type": "quality_case", "case_id": "b", "exact_match": True},
            ]), encoding="utf-8")
            report = compare(baseline, quantized)
            self.assertEqual(report["cases"], 2)
            self.assertEqual(report["accuracy_delta_quantized_minus_baseline"], 0.5)

            quantized.write_text("\n".join(json.dumps(x) for x in [
                {**common, "label": "bitsandbytes-4bit", "dataset_sha256": "other"},
                {"record_type": "quality_case", "case_id": "a", "exact_match": True},
                {"record_type": "quality_case", "case_id": "b", "exact_match": True},
            ]), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "dataset_sha256"):
                compare(baseline, quantized)


if __name__ == "__main__":
    unittest.main()

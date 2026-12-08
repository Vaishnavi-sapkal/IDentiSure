"""Regression checks for PassportEye MRZ status classification.

The frozen experiment report is used as input data only. These tests never
rerun PassportEye or Tesseract, so OCR-version changes cannot make them flaky.
"""

import json
import sys
import unittest
from collections import Counter
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT / "backend"))

from app.mrz.extractor import classify_passporteye_raw_text
from app.mrz.validator import validate_checks


REPORT_PATH = PROJECT_ROOT / "docs" / "passporteye_mrz_experiment.json"


class PassportEyeReportRegressionTests(unittest.TestCase):
    """Protect status semantics against accidental production regressions."""

    @classmethod
    def setUpClass(cls):
        cls.report = json.loads(REPORT_PATH.read_text(encoding="utf-8"))
        cls.records = cls.report["per_image_results"]

    def test_report_guardrails(self):
        self.assertEqual(self.report["dataset_sample_count"], 400)
        self.assertEqual(len(self.records), 400)
        self.assertEqual(self.report["detection_metrics"]["detection_success"], 400)
        self.assertEqual(self.report["detection_metrics"]["detection_failures"], 0)
        self.assertEqual(self.report["passporteye_metrics"]["full_mrz_exact"], 162)

    def test_production_classifier_on_stored_passporteye_raw_text(self):
        """Run the production classifier directly on every stored raw result."""
        statuses = Counter(
            classify_passporteye_raw_text(record["passporteye_raw"])["status"]
            for record in self.records
        )
        self.assertEqual(
            statuses,
            Counter(
                {
                    "needs_review": 225,
                    "all_checks_valid": 175,
                }
            ),
        )

    def test_near_td3_length_defects_remain_reviewable(self):
        classification = classify_passporteye_raw_text(
            "P<UTOERIKSSON<<ANNA<MARIA<<<<<<<<<<<<<<<<<<<\n"
            "L898902C36UTO7408122F1204159ZE184226B<<<<<1"
        )
        self.assertEqual(classification["status"], "needs_review")
        self.assertIn("invalid_line_lengths", classification["reasons"])

    def test_clearly_different_shape_is_unsupported(self):
        classification = classify_passporteye_raw_text("A" * 36 + "\n" + "B" * 36)
        self.assertEqual(classification["status"], "unsupported_format")
        self.assertIn("unsupported_mrz_shape", classification["reasons"])

    def test_every_ground_truth_second_line_passes_all_five_checks(self):
        self.assertTrue(
            all(
                all(
                    result["valid"]
                    for result in validate_checks(record["ground_truth_line1"]).values()
                )
                for record in self.records
            )
        )


if __name__ == "__main__":
    unittest.main()

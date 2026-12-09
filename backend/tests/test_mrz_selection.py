"""Regression tests for pure MRZ preprocessing-cascade selection."""

import json
import sys
import unittest
from collections import Counter
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT / "backend"))

from app.mrz.selection import select_lines
from app.mrz.variants import MRZ_VARIANT_ORDER


RESULTS_PATH = PROJECT_ROOT / "docs" / "full_image_variant_mrz_results.jsonl"
TEST_SPLIT_PATH = PROJECT_ROOT / "docs" / "splits" / "test.jsonl"


def load_records():
    return [
        json.loads(line)
        for line in RESULTS_PATH.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def metrics(records):
    selected = [
        (record, select_lines(record["variants"], MRZ_VARIANT_ORDER))
        for record in records
    ]
    return {
        "line0": sum(item["line0"]["text"] == record["truth_line0"] for record, item in selected),
        "line1": sum(item["line1"]["text"] == record["truth_line1"] for record, item in selected),
        "full": sum(
            item["line0"]["text"] == record["truth_line0"]
            and item["line1"]["text"] == record["truth_line1"]
            for record, item in selected
        ),
        "line1_sources": Counter(
            item["line1"]["source_variant"] or "none" for _record, item in selected
        ),
    }


class MrzSelectionTests(unittest.TestCase):
    def test_selection_uses_first_qualifying_detected_variant_per_line(self):
        selection = select_lines(
            {
                "V0": {"detected": True, "line0": "a" * 44, "line0_qualifies": True, "line1": "bad", "line1_qualifies": False},
                "V1": {"detected": False, "line0": "b" * 44, "line0_qualifies": True, "line1": "c" * 44, "line1_qualifies": True},
                "V2": {"detected": True, "line0": "d" * 44, "line0_qualifies": True, "line1": "e" * 44, "line1_qualifies": True},
            },
            ("V0", "V1", "V2"),
        )
        self.assertEqual(selection["line0"], {"text": "a" * 44, "source_variant": "V0", "qualified": True})
        self.assertEqual(selection["line1"], {"text": "e" * 44, "source_variant": "V2", "qualified": True})

    def test_full_order_metrics_match_frozen_experiment(self):
        measured = metrics(load_records())
        self.assertEqual((measured["line0"], measured["line1"], measured["full"]), (343, 360, 304))
        self.assertEqual(
            measured["line1_sources"],
            Counter({"V0": 273, "V1": 14, "V2": 51, "V3": 9, "V4": 14, "none": 39}),
        )

    def test_test_split_passport_metrics_match_frozen_experiment(self):
        test_images = {
            json.loads(line)["image"]
            for line in TEST_SPLIT_PATH.read_text(encoding="utf-8").splitlines()
            if line.strip()
        }
        records = [record for record in load_records() if record["image"] in test_images]
        self.assertEqual(len(records), 62)
        measured = metrics(records)
        self.assertEqual((measured["line0"], measured["line1"], measured["full"]), (53, 56, 48))

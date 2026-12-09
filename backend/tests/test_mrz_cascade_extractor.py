"""Tests for the threaded PassportEye preprocessing cascade."""

import sys
import unittest
import json
from collections import Counter
from unittest.mock import AsyncMock, patch
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT / "backend"))

from app.mrz.extractor import (
    classify_cascade_selection,
    extract_mrz_cascade_from_bytes,
    extract_mrz_from_bytes,
)
from app.mrz.selection import select_lines
from app.mrz.variants import MRZ_VARIANT_ORDER


VALID_CHECKS = {
    name: {"evaluated": True, "valid": True}
    for name in ("passport_number", "date_of_birth", "date_of_expiry", "optional_data", "composite")
}


def extraction(line0, line1, detected=True):
    return {
        "detected": detected,
        "error": None,
        "raw_mrz": f"{line0}\n{line1}" if detected else "",
        "line0": line0,
        "line1": line1,
        "checks": VALID_CHECKS if line1 else {},
    }


class MrzCascadeExtractorTests(unittest.IsolatedAsyncioTestCase):
    async def test_runs_every_variant_in_threadpool_and_selects_lines(self):
        variant_pngs = {name: name.encode() for name in MRZ_VARIANT_ORDER}
        outcomes = [
            extraction("A" * 44, "bad"),
            extraction("B" * 43, "C" * 44),
            extraction("D" * 44, "E" * 44),
            extraction("", "", detected=False),
            extraction("F" * 44, "G" * 44),
        ]
        with patch("app.mrz.extractor.build_mrz_variant_pngs", return_value=variant_pngs), patch(
            "app.mrz.extractor.run_in_threadpool", new_callable=AsyncMock, side_effect=outcomes
        ) as threaded:
            result = await extract_mrz_cascade_from_bytes(b"upload")

        self.assertEqual(threaded.await_count, 5)
        for name, call in zip(MRZ_VARIANT_ORDER, threaded.await_args_list):
            self.assertEqual(call.args, (extract_mrz_from_bytes, variant_pngs[name], f"{name}.png"))
        self.assertEqual(result["selection"]["line0"]["source_variant"], "V0")
        self.assertEqual(result["selection"]["line1"]["source_variant"], "V1")
        self.assertTrue(result["candidates"]["V1"]["line1_qualifies"])
        self.assertFalse(result["candidates"]["V0"]["line1_qualifies"])
        self.assertFalse(result["candidates"]["V3"]["line0_qualifies"])
        for candidate in result["candidates"].values():
            self.assertIn("detected", candidate)
            self.assertIn("line0_length", candidate)
            self.assertIn("line1_length", candidate)
            self.assertIn("line0_qualifies", candidate)
            self.assertIn("line1_qualifies", candidate)
            self.assertIn("seconds", candidate)
            self.assertGreaterEqual(candidate["seconds"], 0)

    async def test_v0_only_reproduces_frozen_status_regression(self):
        results_path = PROJECT_ROOT / "docs" / "full_image_variant_mrz_results.jsonl"
        records = [
            json.loads(line)
            for line in results_path.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        statuses = Counter()
        for record in records:
            v0 = dict(record["variants"]["V0"])
            v0["raw_mrz"] = v0.pop("raw")
            candidates = {"V0": v0}
            selection = select_lines(candidates, ("V0",))
            statuses[classify_cascade_selection(candidates, selection)["classification"]["status"]] += 1
        self.assertEqual(statuses, Counter({"needs_review": 225, "all_checks_valid": 175}))

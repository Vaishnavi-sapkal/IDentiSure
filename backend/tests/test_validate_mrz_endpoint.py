"""Stubbed API contract tests for the MRZ preprocessing cascade."""

import io
import sys
import unittest
from unittest.mock import AsyncMock, patch
from pathlib import Path

from fastapi.testclient import TestClient
from PIL import Image


PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT / "backend"))

from app.main import app
from app.mrz.selection import select_lines
from app.mrz.variants import MRZ_VARIANT_ORDER


LINE0 = "P<UTOERIKSSON<<ANNA<MARIA<<<<<<<<<<<<<<<<<<<"
LINE1 = "L898902C36UTO7408122F1204159ZE184226B<<<<<10"
VALID_CHECKS = {
    name: {"evaluated": True, "valid": True}
    for name in ("passport_number", "date_of_birth", "date_of_expiry", "optional_data", "composite")
}


def candidate(name, line0=LINE0, line1=LINE1):
    return {
        "detected": True,
        "error": None,
        "raw_mrz": f"{line0}\n{line1}",
        "line0": line0,
        "line1": line1,
        "line0_length": len(line0),
        "line1_length": len(line1),
        "line0_qualifies": len(line0) == 44,
        "line1_qualifies": len(line1) == 44,
        "checks": VALID_CHECKS,
        "seconds": 0.01,
    }


class ValidateMrzEndpointTests(unittest.TestCase):
    def test_debug_response_contains_cascade_metadata_and_variant_raw_text(self):
        candidates = {"V0": candidate("V0")}
        cascade = {
            "candidates": candidates,
            "selection": select_lines(candidates, MRZ_VARIANT_ORDER),
        }
        image_bytes = io.BytesIO()
        Image.new("RGB", (2, 2), "white").save(image_bytes, format="PNG")
        with patch(
            "app.main.extract_mrz_cascade_from_bytes", new=AsyncMock(return_value=cascade)
        ):
            with TestClient(app) as client:
                response = client.post(
                    "/validate-mrz?debug=true",
                    files={"file": ("passport.png", image_bytes.getvalue(), "image/png")},
                )

        self.assertEqual(response.status_code, 200)
        body = response.json()
        self.assertEqual(body["status"], "all_checks_valid")
        self.assertEqual(body["source_variant_line0"], "V0")
        self.assertEqual(body["source_variant_line1"], "V0")
        self.assertTrue(body["line0_qualified"])
        self.assertTrue(body["line1_qualified"])
        self.assertTrue(body["data_line_verified"])
        self.assertTrue(body["name_line_length_ok"])
        self.assertEqual(body["checks_coverage_note"], "Nationality and sex are not covered by check digits.")
        self.assertEqual([item["name"] for item in body["variants_tried"]], ["V0"])
        self.assertTrue(all("raw_mrz" in item for item in body["variants_tried"]))

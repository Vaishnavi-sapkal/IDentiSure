"""Pixel-equivalence checks for the offline MRZ preprocessing variants."""

import sys
import unittest
from pathlib import Path

import cv2
import numpy as np


PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT / "backend"))

from app.mrz.variants import MRZ_VARIANT_ORDER, build_mrz_variant_pngs


IMAGES = PROJECT_ROOT / "datasets" / "sidtd" / "templates" / "templates" / "Images" / "reals"
RUNNER_VARIANTS = PROJECT_ROOT / "docs" / "crops" / "full_image_mrz_variants"
SAMPLES = ("aze_passport_00", "grc_passport_00", "lva_passport_00", "srb_passport_00")


class MrzVariantTests(unittest.TestCase):
    def test_upload_decode_matches_runner_imread_and_saved_variants(self):
        """All encoded variants match the runner's lossless PNG pixels."""
        for stem in SAMPLES:
            with self.subTest(image=stem):
                image_path = IMAGES / f"{stem}.jpg"
                image_bytes = image_path.read_bytes()
                decoded_upload = cv2.imdecode(
                    np.frombuffer(image_bytes, dtype=np.uint8), cv2.IMREAD_COLOR
                )
                decoded_runner = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
                self.assertIsNotNone(decoded_upload)
                self.assertIsNotNone(decoded_runner)
                self.assertTrue(np.array_equal(decoded_upload, decoded_runner))

                variants = build_mrz_variant_pngs(image_bytes)
                self.assertEqual(tuple(variants), MRZ_VARIANT_ORDER)
                for name in MRZ_VARIANT_ORDER:
                    generated = cv2.imdecode(
                        np.frombuffer(variants[name], dtype=np.uint8),
                        cv2.IMREAD_UNCHANGED,
                    )
                    saved = cv2.imread(
                        str(RUNNER_VARIANTS / name / f"{stem}.png"),
                        cv2.IMREAD_UNCHANGED,
                    )
                    self.assertIsNotNone(generated)
                    self.assertIsNotNone(saved)
                    self.assertTrue(np.array_equal(generated, saved), name)

    def test_undecodable_bytes_raise_clear_error(self):
        with self.assertRaisesRegex(ValueError, "OpenCV could not decode"):
            build_mrz_variant_pngs(b"not an image")

"""In-memory PNG preprocessing variants used by the MRZ cascade."""

import cv2
import numpy as np


MRZ_VARIANT_ORDER = ("V0", "V1", "V2", "V3", "V4")
CLAHE_CLIP_LIMIT = 2.0
CLAHE_TILE_GRID_SIZE = (8, 8)
ADAPTIVE_THRESHOLD_BLOCK_SIZE = 31
ADAPTIVE_THRESHOLD_C = 10


def build_mrz_variant_pngs(image_bytes: bytes) -> dict[str, bytes]:
    """Decode upload bytes and return the runner's variants as in-memory PNGs.

    V0 deliberately represents OpenCV's decoded pixels encoded losslessly as
    PNG, rather than preserving the uploaded file bytes.
    """
    image = cv2.imdecode(np.frombuffer(image_bytes, dtype=np.uint8), cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError("OpenCV could not decode the uploaded image bytes.")

    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    variants = {
        "V0": image,
        "V1": gray,
        "V2": cv2.createCLAHE(
            clipLimit=CLAHE_CLIP_LIMIT,
            tileGridSize=CLAHE_TILE_GRID_SIZE,
        ).apply(gray),
        "V3": cv2.adaptiveThreshold(
            gray,
            255,
            cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
            cv2.THRESH_BINARY,
            ADAPTIVE_THRESHOLD_BLOCK_SIZE,
            ADAPTIVE_THRESHOLD_C,
        ),
        "V4": cv2.threshold(
            gray,
            0,
            255,
            cv2.THRESH_BINARY + cv2.THRESH_OTSU,
        )[1],
    }
    encoded = {}
    for name in MRZ_VARIANT_ORDER:
        success, png = cv2.imencode(".png", variants[name])
        if not success:
            raise RuntimeError(f"OpenCV could not encode MRZ variant {name} as PNG.")
        encoded[name] = png.tobytes()
    return encoded

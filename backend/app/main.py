"""FastAPI endpoints for manifest-backed SIDTD OCR extraction."""
import torch
from torch import nn
from torchvision.models import resnet50
from torchvision import transforms
import json
from functools import lru_cache
from io import BytesIO
from pathlib import Path
from time import perf_counter

import easyocr
import numpy as np
from fastapi import FastAPI, File, HTTPException, UploadFile
from PIL import Image, UnidentifiedImageError

from app.mrz.extractor import (
    classify_cascade_selection,
    extract_mrz_cascade_from_bytes,
)
from app.mrz.variants import MRZ_VARIANT_ORDER


PROJECT_ROOT = Path(__file__).resolve().parents[2]
TAMPER_CHECKPOINT_PATH = (
    PROJECT_ROOT / "backend" / "checkpoints" / "resnet50_baseline_best.pt"
)

TAMPER_IMAGE_SIZE = (224, 224)

TAMPER_MEAN = (0.485, 0.456, 0.406)
TAMPER_STD = (0.229, 0.224, 0.225)
MANIFEST_PATH = PROJECT_ROOT / "docs" / "manifest.jsonl"
REQUIRED_BBOX_KEYS = ("x", "y", "width", "height")

app = FastAPI()


def levenshtein_distance(left: str, right: str) -> int:
    """Return the character-level Levenshtein edit distance."""
    if len(left) < len(right):
        left, right = right, left

    previous_row = list(range(len(right) + 1))
    for left_index, left_character in enumerate(left, start=1):
        current_row = [left_index]
        for right_index, right_character in enumerate(right, start=1):
            insertion = current_row[-1] + 1
            deletion = previous_row[right_index] + 1
            substitution = previous_row[right_index - 1] + (
                left_character != right_character
            )
            current_row.append(min(insertion, deletion, substitution))
        previous_row = current_row

    return previous_row[-1]


def character_similarity(ground_truth: str, prediction: str) -> float:
    """Use the normalized Levenshtein similarity from the test OCR script."""
    maximum_length = max(len(ground_truth), len(prediction))
    if maximum_length == 0:
        return 1.0
    return 1 - levenshtein_distance(ground_truth, prediction) / maximum_length


@lru_cache(maxsize=1)
def load_manifest_by_image() -> dict[str, dict]:
    """Read the manifest once and index its rows by image filename."""
    rows_by_image = {}
    with MANIFEST_PATH.open("r", encoding="utf-8") as manifest_file:
        for line_number, line in enumerate(manifest_file, start=1):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError as error:
                raise RuntimeError(
                    f"Invalid JSON in manifest line {line_number}."
                ) from error

            image_name = row.get("image")
            if isinstance(image_name, str):
                rows_by_image[image_name] = row

    return rows_by_image


@lru_cache(maxsize=1)
def get_ocr_reader() -> easyocr.Reader:
    """Create one EasyOCR Reader and reuse it for all extraction requests."""
    return easyocr.Reader(["en"])


def build_tamper_model() -> nn.Module:
    """Create the ResNet-50 architecture used during training."""
    model = resnet50(weights=None)
    model.fc = nn.Linear(model.fc.in_features, 1)
    return model


@lru_cache(maxsize=1)
def get_tamper_model() -> nn.Module:
    """Load the trained ResNet-50 checkpoint once and reuse it."""
    model = build_tamper_model()

    state_dict = torch.load(
        TAMPER_CHECKPOINT_PATH,
        map_location="cpu",
    )

    model.load_state_dict(state_dict)
    model.eval()

    return model


@lru_cache(maxsize=1)
def get_tamper_transform() -> transforms.Compose:
    """Return the exact preprocessing used during ResNet-50 training."""
    return transforms.Compose([
        transforms.Resize(TAMPER_IMAGE_SIZE),
        transforms.ToTensor(),
        transforms.Normalize(
            mean=TAMPER_MEAN,
            std=TAMPER_STD,
        ),
    ])


def get_bbox(annotation: dict) -> dict:
    """Validate and return an x/y/width/height bbox from a field annotation."""
    if not isinstance(annotation, dict):
        raise ValueError("field annotation is not an object")

    missing_keys = [key for key in REQUIRED_BBOX_KEYS if key not in annotation]
    if missing_keys:
        raise ValueError(f"field bbox is missing: {', '.join(missing_keys)}")

    bbox = {key: annotation[key] for key in REQUIRED_BBOX_KEYS}
    if not all(isinstance(value, (int, float)) for value in bbox.values()):
        raise ValueError("field bbox values must be numeric")
    if bbox["width"] < 0 or bbox["height"] < 0:
        raise ValueError("field bbox width and height must not be negative")
    return bbox


def crop_to_rgb(image: Image.Image, bbox: dict) -> Image.Image:
    """Crop a field in memory and return RGB pixels suitable for EasyOCR."""
    x, y = bbox["x"], bbox["y"]
    right = x + bbox["width"]
    bottom = y + bbox["height"]
    crop = image.crop((x, y, right, bottom))
    return crop.convert("RGB") if crop.mode != "RGB" else crop.copy()


def error_field_result(annotation: object, error: Exception) -> dict:
    """Return a stable field response when one annotation or OCR call fails."""
    ground_truth = ""
    bbox = None
    if isinstance(annotation, dict) and "value" in annotation:
        ground_truth = str(annotation["value"])
    if isinstance(annotation, dict):
        try:
            bbox = get_bbox(annotation)
        except ValueError:
            pass

    return {
        "bbox": bbox,
        "ground_truth": ground_truth,
        "raw_ocr": [],
        "prediction": "",
        "exact_match": False,
        "character_similarity": 0.0,
        "error": f"{type(error).__name__}: {error}",
    }


def extract_field(reader: easyocr.Reader, image: Image.Image, annotation: dict) -> dict:
    """OCR one field crop while retaining raw EasyOCR output separately."""
    bbox = get_bbox(annotation)
    ground_truth = str(annotation.get("value", ""))
    crop = crop_to_rgb(image, bbox)

    # This retains EasyOCR's returned list. Joining follows the test script.
    raw_ocr = reader.readtext(np.array(crop), detail=0)
    prediction = " ".join(raw_ocr)

    return {
        "bbox": bbox,
        "ground_truth": ground_truth,
        "raw_ocr": raw_ocr,
        "prediction": prediction,
        "exact_match": ground_truth == prediction,
        "character_similarity": character_similarity(ground_truth, prediction),
    }


@app.get("/health")
def health_check():
    return {"status": "ok"}


@app.post("/extract")
async def extract_manifest_fields(file: UploadFile = File(...)):
    """Extract every annotated field for one uploaded real SIDTD image."""
    if not file.filename:
        raise HTTPException(status_code=400, detail="Uploaded file is missing a filename.")

    image_name = Path(file.filename).name
    if not image_name:
        raise HTTPException(status_code=400, detail="Uploaded file has an invalid filename.")

    try:
        manifest_row = load_manifest_by_image().get(image_name)
    except (OSError, RuntimeError) as error:
        raise HTTPException(
            status_code=500, detail=f"Unable to load manifest: {error}"
        ) from error

    if manifest_row is None:
        raise HTTPException(
            status_code=404, detail=f"Image '{image_name}' was not found in the manifest."
        )
    if manifest_row.get("label") != "real":
        raise HTTPException(
            status_code=422,
            detail="Only real SIDTD images are supported by this endpoint.",
        )

    annotations = manifest_row.get("fields")
    if not isinstance(annotations, dict) or not annotations:
        raise HTTPException(
            status_code=422,
            detail=f"Real manifest row '{image_name}' has no annotated fields.",
        )

    try:
        upload_bytes = await file.read()
    finally:
        await file.close()

    try:
        uploaded_image = Image.open(BytesIO(upload_bytes))
        uploaded_image.load()
    except (UnidentifiedImageError, OSError, ValueError) as error:
        raise HTTPException(
            status_code=400, detail=f"Uploaded file is not a readable image: {error}"
        ) from error

    try:
        reader = get_ocr_reader()
    except Exception as error:
        raise HTTPException(
            status_code=503, detail=f"EasyOCR could not be initialized: {error}"
        ) from error

    extracted_fields = {}
    try:
        for field_name, annotation in annotations.items():
            try:
                extracted_fields[field_name] = extract_field(
                    reader, uploaded_image, annotation
                )
            except Exception as error:
                extracted_fields[field_name] = error_field_result(annotation, error)
    finally:
        uploaded_image.close()

    return {
        "image": image_name,
        "field_count": len(extracted_fields),
        "fields": extracted_fields,
    }

@app.post("/detect-tamper")
async def detect_tamper(file: UploadFile = File(...)):
    """Run the whole-document tamper classifier on an uploaded image."""

    try:
        upload_bytes = await file.read()
    finally:
        await file.close()

    try:
        uploaded_image = Image.open(BytesIO(upload_bytes))
        uploaded_image.load()
    except (UnidentifiedImageError, OSError, ValueError) as error:
        raise HTTPException(
            status_code=400,
            detail=f"Uploaded file is not a readable image: {error}",
        ) from error

    if uploaded_image.mode != "RGB":
        uploaded_image = uploaded_image.convert("RGB")

    try:
        model = get_tamper_model()
        transform = get_tamper_transform()
    except Exception as error:
        raise HTTPException(
            status_code=503,
            detail=f"Tamper detection model could not be initialized: {error}",
        ) from error

    try:
        tensor = transform(uploaded_image).unsqueeze(0)

        with torch.inference_mode():
            logit = model(tensor)
            probability = torch.sigmoid(logit).item()

    finally:
        uploaded_image.close()

    return {
        "image": file.filename,
        "is_fake": probability >= 0.5,
        "fake_probability": probability,
        "confidence": max(probability, 1 - probability),
    }


@app.post("/validate-mrz")
async def validate_mrz(file: UploadFile = File(...), debug: bool = False):
    """Extract and validate a strict ICAO TD3 MRZ from an uploaded image."""
    if not file.filename:
        raise HTTPException(status_code=400, detail="Uploaded file is missing a filename.")

    try:
        upload_bytes = await file.read()
    finally:
        await file.close()

    try:
        uploaded_image = Image.open(BytesIO(upload_bytes))
        uploaded_image.load()
    except (UnidentifiedImageError, OSError, ValueError) as error:
        raise HTTPException(
            status_code=400,
            detail=f"Uploaded file is not a readable image: {error}",
        ) from error
    finally:
        if "uploaded_image" in locals():
            uploaded_image.close()

    started = perf_counter()
    try:
        cascade = await extract_mrz_cascade_from_bytes(upload_bytes)
    except ValueError as error:
        raise HTTPException(status_code=400, detail=str(error)) from error

    candidates = cascade["candidates"]
    selected = classify_cascade_selection(candidates, cascade["selection"])
    classification = selected["classification"]
    variants_tried = []
    for name in MRZ_VARIANT_ORDER:
        if name not in candidates:
            break
        candidate = candidates[name]
        tried = {
            "name": name,
            "detected": candidate["detected"],
            "line0_length": candidate["line0_length"],
            "line1_length": candidate["line1_length"],
            "qualifies": {
                "line0": candidate["line0_qualifies"],
                "line1": candidate["line1_qualifies"],
            },
            "seconds": candidate["seconds"],
        }
        if debug:
            tried["raw_mrz"] = candidate["raw_mrz"]
        variants_tried.append(tried)

    response = {
        "image": file.filename,
        "raw_mrz": selected["raw_mrz"],
        "normalized_mrz": classification["normalized_mrz"],
        "line0": classification["line0"],
        "line1": classification["line1"],
        "line0_length": classification["line0_length"],
        "line1_length": classification["line1_length"],
        "structural_failures": classification["structural_failures"],
        "checks": classification["checks"],
        "data_line_verified": selected["data_line_verified"],
        "name_line_length_ok": selected["name_line_length_ok"],
        "checks_coverage": classification["checks_coverage"],
        "source_variant_line0": selected["source_variant_line0"],
        "source_variant_line1": selected["source_variant_line1"],
        "line0_qualified": selected["line0_qualified"],
        "line1_qualified": selected["line1_qualified"],
        "variants_tried": variants_tried,
        "checks_coverage_note": classification["checks_coverage"],
        "processing_seconds": perf_counter() - started,
        "reasons": classification["reasons"],
        "error": None,
    }

    for candidate in candidates.values():
        if candidate["error"] not in (None, "PassportEye returned no raw MRZ text."):
            raise HTTPException(
                status_code=503,
                detail=f"MRZ extraction engine failed: {candidate['error']}",
            )

    if not any(candidate["detected"] for candidate in candidates.values()):
        return {
            **response,
            "status": "mrz_not_found",
        }

    return {
        **response,
        "status": classification["status"],
    }

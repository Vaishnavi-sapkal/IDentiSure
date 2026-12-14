"""PassportEye extraction helpers for uploaded images and TD3 MRZ splitting."""

from pathlib import Path
from tempfile import NamedTemporaryFile
from time import perf_counter

from passporteye import read_mrz
from starlette.concurrency import run_in_threadpool

from app.mrz.normalizer import normalize_conservative
from app.mrz.selection import select_lines
from app.mrz.validator import MRZ_ALLOWED, structural_failures, validate_checks
from app.mrz.variants import MRZ_VARIANT_ORDER, build_mrz_variant_pngs


# A TD3 line is 44 characters. Small OCR length deviations are still
# passport-like and belong in review, not the unsupported-format bucket.
PASSPORT_LIKE_MIN_LINE_LENGTH = 40
PASSPORT_LIKE_MAX_LINE_LENGTH = 48
CHECKS_COVERAGE_NOTE = "Nationality and sex are not covered by check digits."
LINE1_STRUCTURAL_FAILURE_PREFIXES = (
    "line1_",
    "passport_number_",
    "nationality_",
    "date_of_birth_",
    "sex_",
    "date_of_expiry_",
    "optional_data_",
    "composite_",
)


def extract_raw_text(mrz_result) -> tuple[str, dict]:
    """Extract raw MRZ text from a PassportEye result across supported versions."""
    details = mrz_result.to_dict() if hasattr(mrz_result, "to_dict") else {}
    raw_text = details.get("raw_text") if isinstance(details, dict) else None
    if not isinstance(raw_text, str):
        raw_text = getattr(mrz_result, "raw_text", "")
    return (
        raw_text if isinstance(raw_text, str) else "",
        dict(details) if isinstance(details, dict) else {},
    )


def split_td3(raw_text: str) -> tuple[str, str | None, str | None, bool, bool]:
    """Normalize text and split only actual two-line or 88-character TD3 output.

    Malformed output is retained in ``normalized`` but is never padded or
    truncated to force a two-line, 44-character representation.
    """
    normalized = normalize_conservative(raw_text)
    normalized_lines = [
        normalize_conservative(line)
        for line in raw_text.splitlines()
        if normalize_conservative(line)
    ]
    line0 = line1 = None
    if len(normalized_lines) == 2:
        line0, line1 = normalized_lines
    elif len(normalized) == 88:
        line0, line1 = normalized[:44], normalized[44:]
    valid_length = line0 is not None and len(line0) == 44 and len(line1) == 44
    invalid_characters = bool(normalized) and any(
        character not in MRZ_ALLOWED for character in normalized
    )
    return normalized, line0, line1, valid_length, invalid_characters


def validation_facts(line0: str | None, line1: str | None, failures: list[str], checks: dict) -> dict:
    """Return explicit line-level validation facts without using ground truth."""
    line1_failures = [
        failure
        for failure in failures
        if failure.startswith(LINE1_STRUCTURAL_FAILURE_PREFIXES)
    ]
    all_checks_evaluated_and_valid = (
        len(checks) == 5
        and all(
            result.get("evaluated") and result.get("valid")
            for result in checks.values()
        )
    )
    return {
        "data_line_verified": (
            line1 is not None
            and len(line1) == 44
            and not line1_failures
            and all_checks_evaluated_and_valid
        ),
        "name_line_length_ok": line0 is not None and len(line0) == 44,
        "checks_coverage": CHECKS_COVERAGE_NOTE,
    }


def classify_passporteye_raw_text(raw_text: str) -> dict:
    """Classify raw PassportEye text without correcting any OCR characters.

    The result is intentionally derived solely from PassportEye text. A
    near-TD3 two-line result with incorrect lengths remains reviewable, while
    text with a clearly different line shape is unsupported.
    """
    normalized, line0, line1, valid_length, invalid_characters = split_td3(raw_text)
    line0_length = len(line0) if line0 is not None else None
    line1_length = len(line1) if line1 is not None else None

    if not raw_text.strip():
        checks = {}
        failures = []
        return {
            "status": "mrz_not_found",
            "normalized_mrz": normalized,
            "line0": line0,
            "line1": line1,
            "line0_length": line0_length,
            "line1_length": line1_length,
            "valid_td3_length": valid_length,
            "invalid_characters": invalid_characters,
            "structural_failures": failures,
            "checks": checks,
            **validation_facts(line0, line1, failures, checks),
            "reasons": ["no_raw_mrz_text"],
        }

    failures = structural_failures(line0, line1)
    if invalid_characters and "invalid_characters" not in failures:
        failures.append("invalid_characters")
    checks = validate_checks(line1)
    facts = validation_facts(line0, line1, failures, checks)
    check_reasons = [
        f"{name}_check_digit_invalid"
        for name, result in checks.items()
        if result["evaluated"] and not result["valid"]
    ]
    if any(not result["evaluated"] for result in checks.values()):
        check_reasons.append("checks_not_evaluated_invalid_length")

    is_passport_like_shape = valid_length or (
        line0_length is not None
        and line1_length is not None
        and (
            PASSPORT_LIKE_MIN_LINE_LENGTH <= line0_length <= PASSPORT_LIKE_MAX_LINE_LENGTH
            or PASSPORT_LIKE_MIN_LINE_LENGTH <= line1_length <= PASSPORT_LIKE_MAX_LINE_LENGTH
        )
    )
    if not is_passport_like_shape:
        return {
            "status": "unsupported_format",
            "normalized_mrz": normalized,
            "line0": line0,
            "line1": line1,
            "line0_length": line0_length,
            "line1_length": line1_length,
            "valid_td3_length": valid_length,
            "invalid_characters": invalid_characters,
            "structural_failures": failures,
            "checks": checks,
            **facts,
            "reasons": ["unsupported_mrz_shape", *failures, *check_reasons],
        }

    reasons = list(failures)
    if not valid_length:
        reasons.insert(0, "invalid_line_lengths")
    reasons.extend(check_reasons)
    return {
        "status": "all_checks_valid" if not reasons else "needs_review",
        "normalized_mrz": normalized,
        "line0": line0,
        "line1": line1,
        "line0_length": line0_length,
        "line1_length": line1_length,
        "valid_td3_length": valid_length,
        "invalid_characters": invalid_characters,
        "structural_failures": failures,
        "checks": checks,
        **facts,
        "reasons": reasons,
    }


def extract_mrz_from_bytes(image_bytes: bytes, filename: str | None = None) -> dict:
    """Run PassportEye on uploaded bytes and return extraction facts.

    PassportEye accepts file paths, so upload bytes are written to a temporary
    file and removed in every outcome. This function reports extraction facts
    only; it does not determine API status or validate check digits.
    """
    suffix = Path(filename or "upload.jpg").suffix or ".jpg"
    temporary_path = None
    raw_text, details, extraction_error = "", {}, None
    try:
        with NamedTemporaryFile(delete=False, suffix=suffix) as temporary_file:
            temporary_file.write(image_bytes)
            temporary_path = Path(temporary_file.name)

        result = read_mrz(str(temporary_path))
        if result is not None:
            raw_text, details = extract_raw_text(result)
    except Exception as error:
        extraction_error = f"{type(error).__name__}: {error}"
    finally:
        if temporary_path is not None:
            temporary_path.unlink(missing_ok=True)

    classification = classify_passporteye_raw_text(raw_text)
    has_raw_text = bool(raw_text.strip())
    return {
        "detected": has_raw_text,
        "error": extraction_error or (
            None if has_raw_text else "PassportEye returned no raw MRZ text."
        ),
        "raw_mrz": raw_text,
        "passporteye_details": details,
        **classification,
    }


def qualifies_data_line(line: str | None, checks: dict) -> bool:
    """Match the experiment's line-1 qualification rule."""
    return (
        len(line or "") == 44
        and len(checks) == 5
        and all(item.get("evaluated") and item.get("valid") for item in checks.values())
    )


async def extract_mrz_cascade_from_bytes(image_bytes: bytes) -> dict:
    """Extract MRZ candidates across preprocessing variants without blocking ASGI.

    PassportEye itself remains in the established temporary-file extractor;
    each invocation is moved to Starlette's worker threadpool.
    """
    variant_pngs = build_mrz_variant_pngs(image_bytes)
    candidates = {}
    selection = None
    for name in MRZ_VARIANT_ORDER:
        started = perf_counter()
        extraction = await run_in_threadpool(
            extract_mrz_from_bytes, variant_pngs[name], f"{name}.png"
        )
        line0 = extraction["line0"] or ""
        line1 = extraction["line1"] or ""
        candidates[name] = {
            **extraction,
            "line0": line0,
            "line1": line1,
            "line0_length": len(line0) if extraction["line0"] is not None else None,
            "line1_length": len(line1) if extraction["line1"] is not None else None,
            "line0_qualifies": len(line0) == 44,
            "line1_qualifies": qualifies_data_line(line1, extraction["checks"]),
            "seconds": perf_counter() - started,
        }
        selection = select_lines(candidates, MRZ_VARIANT_ORDER)
        if selection["line0"]["qualified"] and selection["line1"]["qualified"]:
            break
    return {"candidates": candidates, "selection": selection}


def classify_cascade_selection(candidates: dict, selection: dict) -> dict:
    """Classify selected lines, falling back to V0 unchanged when needed."""
    v0 = candidates["V0"]
    chosen = {}
    for line_name in ("line0", "line1"):
        item = selection[line_name]
        if item["qualified"]:
            chosen[line_name] = item
        else:
            chosen[line_name] = {
                "text": v0["line0" if line_name == "line0" else "line1"] or "",
                "source_variant": "V0",
                "qualified": False,
            }

    uses_non_v0_line = any(
        item["qualified"] and item["source_variant"] != "V0"
        for item in selection.values()
    )
    if not uses_non_v0_line:
        raw_mrz = v0["raw_mrz"]
    else:
        raw_mrz = f"{chosen['line0']['text']}\n{chosen['line1']['text']}"
    classification = classify_passporteye_raw_text(raw_mrz)
    line1_failures = [
        failure
        for failure in classification["structural_failures"]
        if failure.startswith(LINE1_STRUCTURAL_FAILURE_PREFIXES)
    ]
    return {
        "raw_mrz": raw_mrz,
        "classification": classification,
        "source_variant_line0": chosen["line0"]["source_variant"],
        "source_variant_line1": chosen["line1"]["source_variant"],
        "line0_qualified": chosen["line0"]["qualified"],
        "line1_qualified": chosen["line1"]["qualified"],
        "data_line_verified": chosen["line1"]["qualified"] and not line1_failures,
        "name_line_length_ok": chosen["line0"]["qualified"],
    }

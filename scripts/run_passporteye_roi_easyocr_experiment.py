"""Offline ROI/EasyOCR MRZ benchmark; it does not call application endpoints."""

import json
import sys
import time
from collections import Counter
from pathlib import Path

import easyocr
import numpy as np
from PIL import Image
from passporteye import read_mrz


PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT / "backend"))

from app.mrz.normalizer import normalize_conservative
from app.mrz.validator import validate_checks


SOURCE_REPORT = PROJECT_ROOT / "docs" / "passporteye_mrz_experiment.json"
IMAGE_DIR = PROJECT_ROOT / "datasets" / "sidtd" / "templates" / "templates" / "Images" / "reals"
ROI_DIR = PROJECT_ROOT / "docs" / "crops" / "passporteye_roi_easyocr_benchmark"
REPORT_PATH = PROJECT_ROOT / "docs" / "passporteye_roi_easyocr_experiment.json"


def raw_text(result):
    details = result.to_dict() if hasattr(result, "to_dict") else {}
    value = details.get("raw_text") if isinstance(details, dict) else None
    return value if isinstance(value, str) else getattr(result, "raw_text", "") or ""


def split_text(text):
    lines = [normalize_conservative(line) for line in text.splitlines()]
    lines = [line for line in lines if line]
    if len(lines) == 2:
        return lines
    joined = normalize_conservative(text)
    return [joined[:44], joined[44:]] if len(joined) == 88 else ["", ""]


def easyocr_lines(reader, roi):
    """Join EasyOCR tokens by their detected row, then normalize each row."""
    image = np.asarray(roi)
    if image.dtype != np.uint8:
        image = np.clip(image * (255 if image.max() <= 1 else 1), 0, 255).astype(np.uint8)
    tokens = reader.readtext(image, detail=1, paragraph=False)
    if not tokens:
        return "", ""
    rows = []
    for box, text, _confidence in tokens:
        center_y = sum(point[1] for point in box) / len(box)
        center_x = sum(point[0] for point in box) / len(box)
        placed = False
        for row in rows:
            if abs(center_y - row["y"]) <= max(8, row["height"] * 0.75):
                row["tokens"].append((center_x, text))
                row["y"] = (row["y"] + center_y) / 2
                placed = True
                break
        if not placed:
            height = max(point[1] for point in box) - min(point[1] for point in box)
            rows.append({"y": center_y, "height": height, "tokens": [(center_x, text)]})
    rows.sort(key=lambda row: row["y"])
    lines = [normalize_conservative("".join(text for _, text in sorted(row["tokens"]))) for row in rows]
    if len(lines) == 2:
        return lines[0], lines[1]
    joined = normalize_conservative("".join(lines))
    return (joined[:44], joined[44:]) if len(joined) == 88 else ("", "")


def qualifies(line0, line1):
    return len(line0) == 44 and len(line1) == 44 and all(
        check["valid"] for check in validate_checks(line1).values()
    )


def save_roi(roi, path):
    pixels = np.asarray(roi)
    if pixels.dtype != np.uint8:
        pixels = np.clip(pixels * (255 if pixels.max() <= 1 else 1), 0, 255).astype(np.uint8)
    Image.fromarray(pixels).save(path)


def main():
    source = json.loads(SOURCE_REPORT.read_text(encoding="utf-8"))["per_image_results"]
    ROI_DIR.mkdir(parents=True, exist_ok=True)
    reader = easyocr.Reader(["en"])
    records = []
    start = time.perf_counter()
    for index, previous in enumerate(source, start=1):
        image_name = previous["image"]
        error = None
        pe0 = pe1 = easy0 = easy1 = ""
        roi_path = None
        try:
            result = read_mrz(str(IMAGE_DIR / image_name), save_roi=True)
            if result is None or "roi" not in result.aux:
                raise RuntimeError("PassportEye returned no ROI")
            roi_path = ROI_DIR / f"{Path(image_name).stem}.png"
            save_roi(result.aux["roi"], roi_path)
            pe0, pe1 = split_text(raw_text(result))
            easy0, easy1 = easyocr_lines(reader, result.aux["roi"])
        except Exception as exception:
            error = f"{type(exception).__name__}: {exception}"
        pe_ok, easy_ok = qualifies(pe0, pe1), qualifies(easy0, easy1)
        source_name = "passporteye" if pe_ok else "easyocr" if easy_ok else "none"
        selected0, selected1 = (pe0, pe1) if source_name == "passporteye" else (easy0, easy1) if source_name == "easyocr" else ("", "")
        records.append({
            "image": image_name, "roi": str(roi_path.relative_to(PROJECT_ROOT)) if roi_path else None,
            "error": error, "truth_line0": previous["ground_truth_line0"], "truth_line1": previous["ground_truth_line1"],
            "passporteye_line0": pe0, "passporteye_line1": pe1, "passporteye_qualifies": pe_ok,
            "easyocr_line0": easy0, "easyocr_line1": easy1, "easyocr_qualifies": easy_ok,
            "selected_source": source_name, "selected_line0": selected0, "selected_line1": selected1,
        })
        if index % 10 == 0 or index == len(source):
            print(f"Processed {index}/{len(source)}")

    selected = [record for record in records if record["selected_source"] != "none"]
    line_stats = {}
    for line in ("line0", "line1"):
        baseline_exact = sum(r[f"passporteye_{line}"] == r[f"truth_{line}"] for r in records)
        selected_exact = sum(r[f"selected_{line}"] == r[f"truth_{line}"] for r in records)
        regressions = [r["image"] for r in records if r[f"passporteye_{line}"] == r[f"truth_{line}"] and r[f"selected_{line}"] != r[f"truth_{line}"]]
        line_stats[line] = {"passporteye_only_exact": baseline_exact, "selected_exact": selected_exact,
                            "delta": selected_exact - baseline_exact, "regressions": regressions}
    false_valid = [r["image"] for r in selected if r["selected_line1"] != r["truth_line1"]]
    wrong_length = [r for r in records if len(r["passporteye_line1"]) != 44]
    wrong_length_improved = [r["image"] for r in wrong_length if r["selected_line1"] == r["truth_line1"] and r["passporteye_line1"] != r["truth_line1"]]
    report = {
        "configuration": {"passporteye_call": "read_mrz(path, save_roi=True)", "roi_directory": str(ROI_DIR.relative_to(PROJECT_ROOT)), "easyocr": "EasyOCR on the saved PassportEye ROI", "normalizer": "normalize_conservative", "selection": "PassportEye if its two lines are 44 chars and line1 passes all five checks; otherwise qualifying EasyOCR; otherwise none", "ground_truth_used_only_for": "scoring"},
        "samples": len(records), "roi_images_saved": sum(r["roi"] is not None for r in records), "errors": sum(r["error"] is not None for r in records),
        "selection_counts": dict(Counter(r["selected_source"] for r in records)), "line_metrics": line_stats,
        "selected_check_passing_but_not_exact_data_lines": {"count": len(false_valid), "images": false_valid},
        "passporteye_wrong_length_data_lines": {"count": len(wrong_length), "improved_to_exact": len(wrong_length_improved), "images": wrong_length_improved},
        "elapsed_seconds": time.perf_counter() - start, "per_image_results": records,
    }
    REPORT_PATH.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({key: report[key] for key in ("samples", "roi_images_saved", "errors", "selection_counts", "line_metrics", "selected_check_passing_but_not_exact_data_lines", "passporteye_wrong_length_data_lines", "elapsed_seconds")}, indent=2))


if __name__ == "__main__":
    main()

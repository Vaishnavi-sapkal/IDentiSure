"""Offline PassportEye image-variant experiment; no application endpoint is called."""

import json
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import cv2
from passporteye import read_mrz


PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT / "backend"))

from app.mrz.extractor import extract_raw_text, split_td3
from app.mrz.validator import validate_checks


SOURCE_REPORT = PROJECT_ROOT / "docs" / "passporteye_mrz_experiment.json"
TEST_SPLIT = PROJECT_ROOT / "docs" / "splits" / "test.jsonl"
IMAGES = PROJECT_ROOT / "datasets" / "sidtd" / "templates" / "templates" / "Images" / "reals"
VARIANT_DIR = PROJECT_ROOT / "docs" / "crops" / "full_image_mrz_variants"
RESULTS_PATH = PROJECT_ROOT / "docs" / "full_image_variant_mrz_results.jsonl"
REPORT_PATH = PROJECT_ROOT / "docs" / "full_image_variant_mrz_experiment.json"
VARIANTS = ("V0", "V1", "V2", "V3", "V4")


def make_variants(image):
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    return {
        "V0": image,
        "V1": gray,
        "V2": cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(gray),
        "V3": cv2.adaptiveThreshold(gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                                    cv2.THRESH_BINARY, 31, 10),
        "V4": cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)[1],
    }


def qualifies_data(line):
    checks = validate_checks(line)
    return len(line) == 44 and all(item["evaluated"] and item["valid"] for item in checks.values())


def recognize(variant_path):
    started = time.perf_counter()
    raw, error = "", None
    try:
        result = read_mrz(str(variant_path))
        if result is not None:
            raw, _details = extract_raw_text(result)
    except Exception as exception:
        error = f"{type(exception).__name__}: {exception}"
    _normalized, line0, line1, _valid_length, _invalid = split_td3(raw)
    line0, line1 = line0 or "", line1 or ""
    return {
        "raw": raw, "line0": line0, "line1": line1,
        "detected": bool(raw.strip()), "error": error,
        "line0_qualifies": len(line0) == 44,
        "line1_qualifies": qualifies_data(line1),
        "seconds": time.perf_counter() - started,
    }


def process(item):
    name = item["image"]
    source = cv2.imread(str(IMAGES / name), cv2.IMREAD_COLOR)
    if source is None:
        raise FileNotFoundError(name)
    paths = {}
    for variant, pixels in make_variants(source).items():
        directory = VARIANT_DIR / variant
        directory.mkdir(parents=True, exist_ok=True)
        path = directory / f"{Path(name).stem}.png"
        if not cv2.imwrite(str(path), pixels):
            raise RuntimeError(f"Could not write {path}")
        paths[variant] = path
    return {
        "image": name, "truth_line0": item["ground_truth_line0"], "truth_line1": item["ground_truth_line1"],
        "variants": {variant: recognize(paths[variant]) for variant in VARIANTS},
    }


def exact_metrics(records, variant):
    outputs = [record["variants"][variant] for record in records]
    return {
        "detection_count": sum(output["detected"] for output in outputs),
        "detection_rate": 100 * sum(output["detected"] for output in outputs) / len(records),
        "line0_exact": sum(output["line0"] == record["truth_line0"] for record, output in zip(records, outputs)),
        "line1_exact": sum(output["line1"] == record["truth_line1"] for record, output in zip(records, outputs)),
        "full_exact": sum(output["line0"] == record["truth_line0"] and output["line1"] == record["truth_line1"] for record, output in zip(records, outputs)),
        "average_seconds": sum(output["seconds"] for output in outputs) / len(records),
    }


def choose(record, line, qualifier):
    for variant in VARIANTS:
        result = record["variants"][variant]
        if result[qualifier]:
            return variant, result[line]
    return "none", ""


def selection(records):
    result = []
    for record in records:
        line0_variant, line0 = choose(record, "line0", "line0_qualifies")
        line1_variant, line1 = choose(record, "line1", "line1_qualifies")
        result.append({**record, "selected_line0_variant": line0_variant, "selected_line0": line0,
                       "selected_line1_variant": line1_variant, "selected_line1": line1})
    return result


def insertion_cases(records):
    cases = []
    for record in records:
        v0 = record["variants"]["V0"]["line1"]
        truth = record["truth_line1"]
        if len(v0) == len(truth) + 1:
            for index in range(len(v0)):
                if v0[:index] + v0[index + 1:] == truth:
                    cases.append({"image": record["image"], "inserted": v0[index]})
                    break
    return cases


def summarize(records):
    selected = selection(records)
    line0_regressions = [r["image"] for r in selected if r["variants"]["V0"]["line0"] == r["truth_line0"] and r["selected_line0"] != r["truth_line0"]]
    line1_regressions = [r["image"] for r in selected if r["variants"]["V0"]["line1"] == r["truth_line1"] and r["selected_line1"] != r["truth_line1"]]
    v0_wrong_data = [r for r in records if len(r["variants"]["V0"]["line1"]) != 44]
    v0_wrong_name = [r for r in records if len(r["variants"]["V0"]["line0"]) != 44]
    v0_wrong_data_names = {r["image"] for r in v0_wrong_data}
    v0_wrong_name_names = {r["image"] for r in v0_wrong_name}
    insertions = insertion_cases(records)
    by_image = {r["image"]: r for r in selected}
    def fixed_by(variant, cases):
        return sum(by_image[c["image"]]["variants"][variant]["line1"] == by_image[c["image"]]["truth_line1"] for c in cases)
    return {
        "samples": len(records),
        "variants": {variant: exact_metrics(records, variant) for variant in VARIANTS},
        "combined": {
            "line0_exact": sum(r["selected_line0"] == r["truth_line0"] for r in selected),
            "line1_exact": sum(r["selected_line1"] == r["truth_line1"] for r in selected),
            "full_exact": sum(r["selected_line0"] == r["truth_line0"] and r["selected_line1"] == r["truth_line1"] for r in selected),
            "line0_sources": {variant: sum(r["selected_line0_variant"] == variant for r in selected) for variant in (*VARIANTS, "none")},
            "line1_sources": {variant: sum(r["selected_line1_variant"] == variant for r in selected) for variant in (*VARIANTS, "none")},
            "line0_regressions": line0_regressions,
            "line1_regressions": line1_regressions,
            "selected_check_valid_line1_not_exact": [r["image"] for r in selected if r["selected_line1_variant"] != "none" and r["selected_line1"] != r["truth_line1"]],
        },
        "v0_wrong_length_data_lines": {"count": len(v0_wrong_data), "selected_exact": sum(r["selected_line1"] == r["truth_line1"] for r in selected if r["image"] in v0_wrong_data_names), "supplied_by": {variant: sum(r["selected_line1_variant"] == variant and r["selected_line1"] == r["truth_line1"] for r in selected if r["image"] in v0_wrong_data_names) for variant in VARIANTS}},
        "v0_wrong_length_name_lines": {"count": len(v0_wrong_name), "selected_exact": sum(r["selected_line0"] == r["truth_line0"] for r in selected if r["image"] in v0_wrong_name_names), "supplied_by": {variant: sum(r["selected_line0_variant"] == variant and r["selected_line0"] == r["truth_line0"] for r in selected if r["image"] in v0_wrong_name_names) for variant in VARIANTS}},
        "clean_single_insertions": {"count": len(insertions), "inserted_5_count": sum(c["inserted"] == "5" for c in insertions), "fixed_by": {variant: fixed_by(variant, insertions) for variant in ("V1", "V2", "V3", "V4")}, "five_fixed_by": {variant: fixed_by(variant, [c for c in insertions if c["inserted"] == "5"]) for variant in ("V1", "V2", "V3", "V4")}},
        "per_image_selection": selected,
    }


def main():
    source = json.loads(SOURCE_REPORT.read_text(encoding="utf-8"))["per_image_results"]
    complete = {}
    if RESULTS_PATH.exists():
        for line in RESULTS_PATH.read_text(encoding="utf-8").splitlines():
            if line.strip():
                record = json.loads(line)
                complete[record["image"]] = record
    missing = [item for item in source if item["image"] not in complete]
    with RESULTS_PATH.open("a", encoding="utf-8") as output, ThreadPoolExecutor(max_workers=4) as executor:
        futures = {executor.submit(process, item): item["image"] for item in missing}
        for index, future in enumerate(as_completed(futures), start=1):
            record = future.result()
            complete[record["image"]] = record
            output.write(json.dumps(record, ensure_ascii=False) + "\n")
            output.flush()
            if index % 10 == 0 or index == len(missing):
                print(f"Processed {index}/{len(missing)}")
    records = [complete[item["image"]] for item in source]
    test_names = {json.loads(line)["image"] for line in TEST_SPLIT.read_text(encoding="utf-8").splitlines() if line.strip()}
    report = {"configuration": {"variant_order": list(VARIANTS), "V0": "original decoded image, lossless PNG", "V1": "grayscale, lossless PNG", "V2": "grayscale + CLAHE clipLimit=2.0 tileGridSize=8x8, lossless PNG", "V3": "grayscale + adaptive Gaussian threshold blockSize=31 C=10, lossless PNG", "V4": "grayscale + Otsu, lossless PNG", "selection": "per line, first qualifying variant in V0>V1>V2>V3>V4; ground truth only for scoring"}, "all_400": summarize(records), "test_split": summarize([record for record in records if record["image"] in test_names])}
    REPORT_PATH.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"all_400": {key: report["all_400"][key] for key in ("variants", "combined", "v0_wrong_length_data_lines", "v0_wrong_length_name_lines", "clean_single_insertions")}, "test_split": {key: report["test_split"][key] for key in ("samples", "variants", "combined")}}, indent=2))
    assert not report["all_400"]["combined"]["line0_regressions"], report["all_400"]["combined"]["line0_regressions"]
    assert not report["all_400"]["combined"]["line1_regressions"], report["all_400"]["combined"]["line1_regressions"]


if __name__ == "__main__":
    main()

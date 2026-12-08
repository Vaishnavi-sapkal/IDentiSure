"""Rescore the saved ROI benchmark with independent, validation-only line selection."""

import json
import sys
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT / "backend"))

from app.mrz.validator import validate_checks
INPUT_PATH = PROJECT_ROOT / "docs" / "passporteye_roi_easyocr_experiment.json"
OUTPUT_PATH = PROJECT_ROOT / "docs" / "passporteye_roi_easyocr_per_line_experiment.json"


def select_name(record):
    """Name line has only the exact 44-character eligibility requirement."""
    if len(record["passporteye_line0"]) == 44:
        return "passporteye", record["passporteye_line0"]
    if len(record["easyocr_line0"]) == 44:
        return "easyocr", record["easyocr_line0"]
    return "none", ""


def select_data(record):
    """Data line requires 44 chars plus all five check digits, precomputed without truth."""
    passporteye_checks = validate_checks(record["passporteye_line1"])
    easyocr_checks = validate_checks(record["easyocr_line1"])
    passporteye_qualifies = len(record["passporteye_line1"]) == 44 and all(
        check["valid"] for check in passporteye_checks.values()
    )
    easyocr_qualifies = len(record["easyocr_line1"]) == 44 and all(
        check["valid"] for check in easyocr_checks.values()
    )
    if passporteye_qualifies:
        return "passporteye", record["passporteye_line1"]
    if easyocr_qualifies:
        return "easyocr", record["easyocr_line1"]
    return "none", ""


def line_report(records, index, selector):
    line = f"line{index}"
    truth = f"truth_{line}"
    passporteye = f"passporteye_{line}"
    easyocr = f"easyocr_{line}"
    selected = []
    for record in records:
        source, value = selector(record)
        selected.append({**record, "selected_source": source, "selected_value": value})
    baseline_exact = sum(record[passporteye] == record[truth] for record in records)
    exact = sum(record["selected_value"] == record[truth] for record in selected)
    regressions = [
        record["image"] for record in selected
        if record[passporteye] == record[truth] and record["selected_value"] != record[truth]
    ]
    easy = [record for record in selected if record["selected_source"] == "easyocr"]
    # These are the selection defects: the baseline did not meet the line's gate.
    gate_defects = [record for record in selected if record["selected_source"] != "passporteye"]
    return {
        "baseline_passporteye_exact": baseline_exact,
        "selected_exact": exact,
        "delta": exact - baseline_exact,
        "selected_from_easyocr": {"count": len(easy), "exact": sum(r["selected_value"] == r[truth] for r in easy)},
        "none_selected": sum(record["selected_source"] == "none" for record in selected),
        "regressions": regressions,
        "gate_defects": {"count": len(gate_defects), "improved_to_exact": sum(r["selected_value"] == r[truth] and r[passporteye] != r[truth] for r in gate_defects)},
        "results": selected,
    }


def main():
    original = json.loads(INPUT_PATH.read_text(encoding="utf-8"))
    records = original["per_image_results"]
    name = line_report(records, 0, select_name)
    data = line_report(records, 1, select_data)
    paired = [
        {"image": record["image"], "truth0": record["truth_line0"], "truth1": record["truth_line1"],
         "line0_source": name["results"][index]["selected_source"], "line0": name["results"][index]["selected_value"],
         "line1_source": data["results"][index]["selected_source"], "line1": data["results"][index]["selected_value"]}
        for index, record in enumerate(records)
    ]
    full_baseline = sum(r["passporteye_line0"] == r["truth_line0"] and r["passporteye_line1"] == r["truth_line1"] for r in records)
    full_selected = sum(r["line0"] == r["truth0"] and r["line1"] == r["truth1"] for r in paired)
    false_valid_data = [
        r["image"] for r in data["results"]
        if r["selected_source"] != "none" and r["selected_value"] != r["truth_line1"]
    ]
    wrong_length_data = [r for r in records if len(r["passporteye_line1"]) != 44]
    wrong_length_name = [r for r in records if len(r["passporteye_line0"]) != 44]
    easy_failures = [
        {"image": r["image"], "roi": r["roi"], "easyocr_line0": r["easyocr_line0"], "easyocr_line1": r["easyocr_line1"],
         "truth_line0": r["truth_line0"], "truth_line1": r["truth_line1"]}
        for r in records
        if r["easyocr_line0"] != r["truth_line0"] or r["easyocr_line1"] != r["truth_line1"]
    ][:5]
    report = {
        "configuration": {
            "input": str(INPUT_PATH.relative_to(PROJECT_ROOT)),
            "selection": {"line0": "PassportEye if length == 44; otherwise EasyOCR if length == 44; else none", "line1": "PassportEye if length == 44 and all five checks valid; otherwise EasyOCR if it qualifies; else none"},
            "ground_truth_used_only_for": "scoring and regression assertions",
            "roi_split": "EasyOCR tokens were grouped by bounding-box vertical center into rows, tokens ordered left-to-right within a row, each row conservatively normalized; exactly two rows were used, otherwise a normalized 88-character concatenation was split at 44/44, otherwise both lines were empty.",
        },
        "samples": len(records),
        "line0": {key: value for key, value in name.items() if key != "results"},
        "line1": {key: value for key, value in data.items() if key != "results"},
        "full_mrz": {"baseline_passporteye_exact": full_baseline, "selected_exact": full_selected, "delta": full_selected - full_baseline},
        "selected_check_valid_data_lines_not_exact": {"count": len(false_valid_data), "images": false_valid_data},
        "improvements": {
            "passporteye_wrong_length_data_lines": {"count": len(wrong_length_data), "improved_to_exact": sum(data["results"][records.index(r)]["selected_value"] == r["truth_line1"] and r["passporteye_line1"] != r["truth_line1"] for r in wrong_length_data)},
            "passporteye_wrong_length_name_lines": {"count": len(wrong_length_name), "improved_to_exact": sum(name["results"][records.index(r)]["selected_value"] == r["truth_line0"] and r["passporteye_line0"] != r["truth_line0"] for r in wrong_length_name)},
        },
        "easyocr_failure_examples": easy_failures,
        "per_image_selection": paired,
    }
    report["regression_assertions"] = {
        "line0_passed": not report["line0"]["regressions"],
        "line1_passed": not report["line1"]["regressions"],
    }
    OUTPUT_PATH.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({key: report[key] for key in ("line0", "line1", "full_mrz", "selected_check_valid_data_lines_not_exact", "improvements", "easyocr_failure_examples")}, indent=2))
    assert report["regression_assertions"]["line0_passed"], f"line0 regressions: {report['line0']['regressions']}"
    assert report["regression_assertions"]["line1_passed"], f"line1 regressions: {report['line1']['regressions']}"


if __name__ == "__main__":
    main()

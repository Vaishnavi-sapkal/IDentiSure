"""Rescore saved full-image variant MRZ results without OCR reruns."""

import json
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parent.parent
RESULTS_PATH = PROJECT_ROOT / "docs" / "full_image_variant_mrz_results.jsonl"
TEST_PATH = PROJECT_ROOT / "docs" / "splits" / "test.jsonl"
OUTPUT_PATH = PROJECT_ROOT / "docs" / "full_image_variant_set_rescore.json"
ALL_VARIANTS = ("V0", "V1", "V2", "V3", "V4")
SETS = {
    "a_v0_v1_v2_v3_v4": ("V0", "V1", "V2", "V3", "V4"),
    "b_v0_v1_v2_v4": ("V0", "V1", "V2", "V4"),
    "c_v0_v1_v2": ("V0", "V1", "V2"),
    "d_v0_v2_v1_v4": ("V0", "V2", "V1", "V4"),
    **{f"leave_out_{variant.lower()}": tuple(item for item in ALL_VARIANTS if item != variant) for variant in ALL_VARIANTS},
}


def select(record, variants, line, qualification):
    for variant in variants:
        candidate = record["variants"][variant]
        if candidate[qualification]:
            return variant, candidate[line]
    return "none", ""


def score(records, variants):
    selected = []
    runs, seconds = [], []
    for record in records:
        line0_source, line0 = select(record, variants, "line0", "line0_qualifies")
        line1_source, line1 = select(record, variants, "line1", "line1_qualifies")
        attempted = []
        elapsed = 0.0
        for variant in variants:
            attempted.append(variant)
            elapsed += record["variants"][variant]["seconds"]
            candidate = record["variants"][variant]
            if candidate["line0_qualifies"] and candidate["line1_qualifies"]:
                break
        runs.append(len(attempted))
        seconds.append(elapsed)
        selected.append({"image": record["image"], "truth_line0": record["truth_line0"], "truth_line1": record["truth_line1"], "line0": line0, "line1": line1, "line0_source": line0_source, "line1_source": line1_source})
    return {
        "variant_order": list(variants),
        "line0_exact": sum(item["line0"] == item["truth_line0"] for item in selected),
        "line1_exact": sum(item["line1"] == item["truth_line1"] for item in selected),
        "full_mrz_exact": sum(item["line0"] == item["truth_line0"] and item["line1"] == item["truth_line1"] for item in selected),
        "selected_line0_44_but_not_exact": sum(len(item["line0"]) == 44 and item["line0"] != item["truth_line0"] for item in selected),
        "expected_passporteye_runs_per_passport": sum(runs) / len(records),
        "estimated_average_seconds": sum(seconds) / len(records),
        "sources": {line: {variant: sum(item[f"{line}_source"] == variant for item in selected) for variant in (*variants, "none")} for line in ("line0", "line1")},
        "data_line_failures": [item["image"] for item in selected if item["line1"] != item["truth_line1"]],
    }


def main():
    records = [json.loads(line) for line in RESULTS_PATH.read_text(encoding="utf-8").splitlines() if line.strip()]
    if len(records) != 400:
        raise ValueError(f"Expected 400 saved records, found {len(records)}")
    test_images = {json.loads(line)["image"] for line in TEST_PATH.read_text(encoding="utf-8").splitlines() if line.strip()}
    test_records = [record for record in records if record["image"] in test_images]
    all_scores = {name: score(records, variants) for name, variants in SETS.items()}
    test_scores = {name: score(test_records, variants) for name, variants in SETS.items()}
    test_any_data_failure = sorted({image for report in test_scores.values() for image in report["data_line_failures"]})
    baseline = all_scores["a_v0_v1_v2_v3_v4"]["line1_exact"]
    viable = [
        {"set": name, "variant_count": len(SETS[name]), "line1_exact": result["line1_exact"], "runs": result["expected_passporteye_runs_per_passport"], "seconds": result["estimated_average_seconds"]}
        for name, result in all_scores.items()
        if result["line1_exact"] >= baseline - 1
    ]
    viable.sort(key=lambda item: (item["variant_count"], item["runs"], item["seconds"]))
    report = {
        "configuration": {"input": str(RESULTS_PATH.relative_to(PROJECT_ROOT)), "no_passporteye_reruns": True, "short_circuit": "Run variants in order and stop after the first variant whose line0 and line1 both qualify.", "line_selection": "Within attempted variants, choose independently the first qualifying line0 and line1."},
        "all_400": all_scores,
        "test_split": {"samples": len(test_records), "sets": test_scores, "passports_with_any_data_line_failure": test_any_data_failure},
        "recommendation_candidates_within_one_data_line_of_full_set": viable,
        "recommendation": viable[0] if viable else None,
    }
    OUTPUT_PATH.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    compact = {name: {key: value for key, value in result.items() if key not in ("sources", "data_line_failures")} for name, result in all_scores.items()}
    print(json.dumps({"all_400": compact, "test_any_data_failures": test_any_data_failure, "recommendation": report["recommendation"]}, indent=2))


if __name__ == "__main__":
    main()

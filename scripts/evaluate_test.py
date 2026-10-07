"""Test-set evaluation for the ResNet-50 SIDTD tamper classifier.

Loads the best checkpoint from training, runs inference on the held-out
test split only, and reports accuracy/precision/recall/F1 both overall
and broken down by forgery_type and by real-vs-fake.
"""

import json
from pathlib import Path

import torch
from torch import nn
from torchvision.models import resnet50
from sklearn.metrics import confusion_matrix, classification_report

from document_dataset import PROJECT_ROOT, make_split_dataloaders

CHECKPOINT_PATH = "/content/drive/MyDrive/IDentiSure/dataset/checkpoints/resnet50_baseline_best.pt"
TEST_SPLIT_PATH = PROJECT_ROOT / "docs" / "splits" / "test.jsonl"
REPORT_PATH = PROJECT_ROOT / "docs" / "test_evaluation_report.json"
RESULTS_PATH = PROJECT_ROOT / "docs" / "test_evaluation_results.jsonl"


def build_model_for_inference() -> nn.Module:
    model = resnet50(weights=None)
    model.fc = nn.Linear(model.fc.in_features, 1)
    return model


def main() -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    model = build_model_for_inference()
    model.load_state_dict(torch.load(CHECKPOINT_PATH, map_location=device))
    model.to(device)
    model.eval()

    loaders = make_split_dataloaders(batch_size=16)
    test_loader = loaders["test"]

    # Per-sample results are needed, not just aggregate accuracy, so we
    # don't reuse run_epoch() here -- collect individual predictions.
    all_preds, all_labels, all_probs = [], [], []
    with torch.inference_mode():
        for images, labels in test_loader:
            images = images.to(device)
            logits = model(images)
            probs = torch.sigmoid(logits).squeeze(1).cpu()
            preds = (probs >= 0.5).int()
            all_preds.extend(preds.tolist())
            all_labels.extend(labels.int().tolist())
            all_probs.extend(probs.tolist())

    # Join back to forgery_type using the split file's row order.
    # IMPORTANT: this assumes the test DataLoader has shuffle=False and
    # preserves the same row order as the raw jsonl -- verify this before
    # trusting the join.
    test_rows = [json.loads(line) for line in TEST_SPLIT_PATH.open()]
    assert len(test_rows) == len(all_preds), "Row count mismatch -- check shuffle=False on test_loader"

    results = []
    for row, pred, label, prob in zip(test_rows, all_preds, all_labels, all_probs):
        results.append({
            "image": row["image"],
            "true_label": label,
            "predicted_label": pred,
            "predicted_probability": prob,
            "forgery_type": row.get("forgery_type"),  # None for real images
        })

    # Save full per-image results so specific failures can be inspected later
    with RESULTS_PATH.open("w") as f:
        for r in results:
            f.write(json.dumps(r) + "\n")

    # Overall metrics
    overall_report = classification_report(all_labels, all_preds, target_names=["real", "fake"], output_dict=True)
    overall_cm = confusion_matrix(all_labels, all_preds).tolist()

    # Real-only false positive rate
    real_rows = [r for r in results if r["true_label"] == 0]
    real_false_positives = sum(1 for r in real_rows if r["predicted_label"] == 1)
    real_fpr = real_false_positives / len(real_rows) if real_rows else None

    # Breakdown by forgery_type
    by_forgery_type = {}
    for ftype in ["Inpaint_and_Rewrite", "Crop_and_Replace"]:
        subset = [r for r in results if r["forgery_type"] == ftype]
        if subset:
            correct = sum(1 for r in subset if r["predicted_label"] == r["true_label"])
            by_forgery_type[ftype] = {
                "samples": len(subset),
                "correct": correct,
                "accuracy": correct / len(subset),
            }

    report = {
        "overall": overall_report,
        "overall_confusion_matrix": overall_cm,  # [[TN, FP], [FN, TP]]
        "real_images": {
            "total": len(real_rows),
            "false_positives": real_false_positives,
            "false_positive_rate": real_fpr,
        },
        "by_forgery_type": by_forgery_type,
    }

    REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
    REPORT_PATH.write_text(json.dumps(report, indent=2))

    print(f"Overall accuracy: {overall_report['accuracy']:.4f}")
    print(f"Confusion matrix [[TN, FP], [FN, TP]]: {overall_cm}")
    print(f"Real-image false positive rate: {real_fpr:.4f} ({real_false_positives}/{len(real_rows)})")
    for ftype, stats in by_forgery_type.items():
        print(f"{ftype}: {stats['accuracy']:.4f} ({stats['correct']}/{stats['samples']})")
    print(f"Report saved to: {REPORT_PATH}")
    print(f"Per-image results saved to: {RESULTS_PATH}")


if __name__ == "__main__":
    main()
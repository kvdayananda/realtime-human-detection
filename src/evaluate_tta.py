"""Exploratory same-split test-time augmentation assessment.

The existing held-out split has already been evaluated. This second fixed
candidate is NOT a fresh independent test. Never tune on test scores.
"""
import argparse
import json
from pathlib import Path

from accuracy_boost import ROOT, DATA, WEIGHTS, sha256, split_fingerprint, score_detector
from evaluation import metrics, split_samples, tune


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--baseline-report", type=Path, default=ROOT / "runs" / "accuracy_boost_20261227" / "report.json")
    p.add_argument("--output", type=Path, default=ROOT / "runs" / "accuracy_tta_20261227.json")
    p.add_argument("--threads", type=int, default=6)
    args = p.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    import torch
    from torchvision.datasets import ImageFolder
    from ultralytics import YOLO

    torch.set_num_threads(args.threads)
    data = ImageFolder(DATA)
    train, val, test = split_samples(data.samples, 42)
    ref = json.loads(args.baseline_report.read_text())
    fingerprint = split_fingerprint(data, [("train", train), ("val", val), ("test", test)])
    if ref["split"]["sha256"] != fingerprint or ref["weights_sha256"] != sha256(WEIGHTS):
        raise ValueError("Baseline report does not match the model and data split")
    model = YOLO(str(WEIGHTS))
    if getattr(model.model, "end2end", False) or type(model.model.model[-1]).__name__ != "Detect":
        raise ValueError("This model does not support native augmented prediction")
    val_scores, val_seconds = score_detector(model, [data.samples[i][0] for i in val],
                                              640, "cpu", 8, augment=True)
    vl = [data.targets[i] for i in val]
    threshold = tune(vl, val_scores, 0.35)
    val_metrics = metrics(vl, val_scores, threshold)
    ref_val = ref["validation"]["detector"]["metrics"]
    report = {"scope": "Exploratory repeated split; folder-label agreement, not mAP, count, face or tracking",
              "weights_sha256": ref["weights_sha256"], "split_sha256": fingerprint,
              "candidate": {"imgsz": 640, "augment": True, "threshold": threshold},
              "validation": val_metrics, "validation_reference": ref_val,
              "test": None, "test_reference": ref["test"]["selected_detector"],
              "validation_seconds": round(val_seconds, 2)}
    print("Validation choice locked:", threshold, val_metrics, flush=True)
    if val_metrics["accuracy"] > ref_val["accuracy"]:
        score, seconds = score_detector(model, [data.samples[i][0] for i in test],
                                         640, "cpu", 8, augment=True)
        report["test"] = metrics([data.targets[i] for i in test], score, threshold)
        report["test_seconds"] = round(seconds, 2)
    else:
        report["note"] = "Validation did not exceed selected baseline; no repeated test run."
    args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    main()

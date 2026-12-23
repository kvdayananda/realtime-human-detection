"""Evaluate the three FitRange engines on the same reviewed still frames."""
import argparse
import csv
import hashlib
import json
import math
import time
from pathlib import Path

import cv2
import numpy as np

from ai.evaluation.eval_detection import calculate_box_iou, parse_yolo_label
from ai.evaluation.eval_segmentation import calculate_mask_iou_dice

ROOT = Path(__file__).resolve().parents[2]


def reviewed(root):
    with (root / "manifest.csv").open(encoding="utf-8-sig", newline="") as stream:
        rows = list(csv.DictReader(stream))
    selected, pending, seen = [], [], set()
    for row in rows:
        key = row["image_id"]
        status = row["annotation_status"]
        if key in seen or Path(row["filename"]).stem != key:
            raise ValueError(f"Invalid or duplicate image ID {key}")
        seen.add(key)
        if status == "pending_human_annotation":
            pending.append(key)
            continue
        expected = {"human_verified": "yes", "verified_empty": "no"}
        if status not in expected or expected[status] != row["human_present"]:
            raise ValueError(f"Inconsistent review status for {key}")
        selected.append(row)
    if not selected:
        raise ValueError("No verified images")
    return selected, pending


def load_sample(root, row):
    key = row["image_id"]
    positive = row["human_present"] == "yes"
    image = cv2.imread(str(root / "images" / row["filename"]))
    labels = root / "annotations"
    mask = cv2.imread(str(labels / "segmentation" / (key + ".png")), 0)
    h, w = int(row["height"]), int(row["width"])
    if image is None or image.shape[:2] != (h, w) or mask is None or mask.shape != (h, w):
        raise ValueError(f"Missing or misaligned image or mask for {key}")
    path = labels / "detection" / (key + ".txt")
    for line in path.read_text().splitlines():
        if not line.strip():
            continue
        cls, x, y, bw, bh = map(float, line.split())
        if cls != 0 or not (0 <= x <= 1 and 0 <= y <= 1 and 0 < bw <= 1 and 0 < bh <= 1):
            raise ValueError(f"Invalid person label for {key}")
    boxes = parse_yolo_label(path, w, h)
    if bool(boxes) != positive or bool(mask.any()) != positive:
        raise ValueError(f"Labels disagree with presence for {key}")
    pose_path = labels / "pose" / (key + ".json")
    points = {}
    if pose_path.exists():
        data = json.loads(pose_path.read_text())
        if len(boxes) != 1 or data["status"] != "human_verified" or not data["points"]:
            raise ValueError(f"Expected reviewed single-person landmarks for {key}")
        for i, x, y in data["points"]:
            if type(i) != int or i in points or not (0 <= i < 33 and 0 <= x < w and 0 <= y < h):
                raise ValueError(f"Invalid pose landmark for {key}")
            points[i] = (x, y)
    return image, boxes, mask, points


def score(result, boxes, mask, points):
    remaining = list(boxes)
    detections = sorted(result["detections"], key=lambda d: -d["confidence"])
    for det in detections:
        overlaps = [calculate_box_iou(det["bbox"], box) for box in remaining]
        if overlaps and max(overlaps) >= 0.5:
            remaining.pop(int(np.argmax(overlaps)))
    tp = len(boxes) - len(remaining)
    pred = result["composite_mask"]
    iou, dice = calculate_mask_iou_dice(pred, mask)
    pose = result["pose"]
    hits = 0
    if points and pose["has_pose"]:
        x1, y1, x2, y2 = boxes[0]
        radius = 0.1 * max(x2 - x1, y2 - y1)
        h, w = mask.shape
        for lm in pose["landmarks"]:
            if lm["id"] in points:
                xy = lm["x"] * w, lm["y"] * h
                hits += int(math.dist(xy, points[lm["id"]]) <= radius)
    return dict(positive=bool(boxes), tp=tp, fp=len(detections)-tp, fn=len(remaining),
                mask_present=bool(pred.any()), iou=iou, dice=dice, pose=bool(pose["has_pose"]),
                hits=hits, points=len(points))


def ratio(a, b):
    return a / b if b else None


def summarize(rows):
    pos = [r for r in rows if r["positive"]]
    neg = [r for r in rows if not r["positive"]]
    tp, fp, fn, hits, points = (sum(r[k] for r in rows) for k in ("tp", "fp", "fn", "hits", "points"))
    return {
        "positive_images": len(pos), "negative_images": len(neg),
        "detection_iou50": dict(tp=tp, fp=fp, fn=fn, precision=ratio(tp, tp+fp),
                                recall=ratio(tp, tp+fn), f1=ratio(2*tp, 2*tp+fp+fn),
                                empty_false_alarms=sum(r["fp"] > 0 for r in neg)),
        "segmentation": dict(positive_mean_iou=ratio(sum(r["iou"] for r in pos), len(pos)),
                             positive_mean_dice=ratio(sum(r["dice"] for r in pos), len(pos)),
                             empty_false_alarms=sum(r["mask_present"] for r in neg)),
        "pose": dict(positive_images_with_pose=sum(r["pose"] for r in pos),
                     empty_false_alarms=sum(r["pose"] for r in neg),
                     annotated_points=points, pck_at_10pct_box=ratio(hits, points)),
    }


def benchmark(root, pipeline):
    selected, pending = reviewed(root)
    rows, seen = [], set()
    for row in selected:
        image, boxes, mask, points = load_sample(root, row)
        digest = hashlib.sha256(image).digest()
        if digest in seen:
            raise ValueError(f"Duplicate benchmark frame {row['image_id']}")
        seen.add(digest)
        if not rows:
            pipeline.process_frame(image)  # warm up runtimes
        start = time.perf_counter()
        result = pipeline.process_frame(image)
        elapsed = 1000 * (time.perf_counter() - start)
        rows.append(dict(image_id=row["image_id"], milliseconds=elapsed,
                         **score(result, boxes, mask, points)))
    times = [r["milliseconds"] for r in rows]
    return dict(summary=summarize(rows), pending=pending,
                latency_ms=dict(median=float(np.median(times)), p95=float(np.percentile(times, 95))),
                frames=rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, default=ROOT / "dataset/independent_validation")
    parser.add_argument("--output", type=Path, default=ROOT / "runs/unified/benchmark.json")
    parser.add_argument("--nano", action="store_true", help="Use nano ONNX models and Lite pose")
    parser.add_argument("--det-conf", type=float, default=0.4)
    parser.add_argument("--seg-conf", type=float, default=0.4)
    parser.add_argument("--pose-conf", type=float, default=0.5)
    args = parser.parse_args()
    from ai.pipeline.mirror_pipeline import FitRangeMirrorPipeline

    suffix = "_nano" if args.nano else ""
    models = ROOT / "models"
    paths = dict(detection_model_path=models / f"human_detection/human_detection{suffix}.onnx",
                 segmentation_model_path=models / f"human_segmentation/human_segmentation{suffix}.onnx",
                 pose_model_path=models / "pose" / ("pose_landmarker_lite.task" if args.nano
                                                   else "pose_landmarker_full.task"))
    thresholds = dict(det_conf=args.det_conf, seg_conf=args.seg_conf, pose_conf=args.pose_conf)
    if not all(0 < t <= 1 for t in thresholds.values()):
        parser.error("Confidence thresholds must be in (0, 1]")
    pipeline = FitRangeMirrorPipeline(**paths, **thresholds, single_person_mode=False,
                                      pose_static_mode=True, providers=["CPUExecutionProvider"])
    try:
        report = benchmark(args.dataset, pipeline)
    finally:
        pipeline.close()
    report["thresholds"] = thresholds
    report["weights_sha256"] = {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in paths.values()}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    print(json.dumps(report["summary"], indent=2))
    print(f"Pending review: {len(report['pending'])}. Saved {args.output}")


if __name__ == "__main__":
    main()

import tempfile
import unittest
from pathlib import Path

import cv2
import numpy as np

from ai.evaluation.benchmark import benchmark, score, summarize
from src.evaluation import split_samples


def prediction(boxes, mask, points=()):
    return dict(detections=[dict(bbox=b, confidence=0.9) for b in boxes],
                composite_mask=mask, pose=dict(has_pose=bool(points), landmarks=points))


class UnifiedTests(unittest.TestCase):
    def test_matching_and_empty_controls(self):
        box = [0, 0, 10, 10]
        mask = np.ones((10, 10), dtype=np.uint8)
        empty = mask * 0
        positive = score(prediction([box, box], empty), [box], mask, {1: (5, 5)})
        negative = score(prediction([], empty), [], empty, {})
        metrics = summarize([positive, negative])
        self.assertEqual(metrics["detection_iou50"]["precision"], .5)
        self.assertEqual(metrics["segmentation"]["positive_mean_iou"], 0)
        self.assertEqual(metrics["pose"]["pck_at_10pct_box"], 0)
        self.assertIsNone(summarize([negative])["pose"]["pck_at_10pct_box"])

    def test_pck_uses_box_size_and_missing_points(self):
        mask = np.ones((100, 100), dtype=np.uint8)
        pred = prediction([], mask, [dict(id=1, x=.51, y=.5), dict(id=2, x=.53, y=.5)])
        out = score(pred, [[40, 40, 60, 60]], mask, {1: (50, 50), 2: (50, 50), 3: (0, 0)})
        self.assertEqual((out["hits"], out["points"]), (1, 3))

    def test_manifest_end_to_end(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for folder in ("images", "annotations/detection", "annotations/segmentation"):
                (root / folder).mkdir(parents=True)
            (root / "manifest.csv").write_text(
                "image_id,filename,width,height,human_present,annotation_status\n"
                "a,a.png,10,10,yes,human_verified\nb,b.png,10,10,yes,pending_human_annotation\n")
            mask = np.full((10, 10), 255, dtype=np.uint8)
            cv2.imwrite(str(root / "images/a.png"), mask)
            cv2.imwrite(str(root / "annotations/segmentation/a.png"), mask)
            label = root / "annotations/detection/a.txt"
            label.write_text("0 0.5 0.5 1 1")

            class FakePipeline:
                def process_frame(self, image):
                    return prediction([[0, 0, 10, 10]], mask)

            out = benchmark(root, FakePipeline())
            self.assertEqual(out["pending"], ["b"])
            self.assertEqual(out["summary"]["detection_iou50"]["f1"], 1)
            label.write_text("")
            with self.assertRaises(ValueError):
                benchmark(root, FakePipeline())

    def test_exclude_source_and_identical_copies(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            manifest = root / "dataset/independent_validation/manifest.csv"
            manifest.parent.mkdir(parents=True)
            manifest.write_text("original_source_path\n0.png\n")
            samples = []
            for i in range(42):
                path = root / f"{i}.png"
                path.write_text(str(i % 41))
                samples.append((path, i % 2))
            groups = split_samples(samples, manifest=manifest)
            self.assertEqual(set(sum(groups, [])), set(range(1, 41)))

    def test_calibration_only_uses_validation(self):
        from ai.evaluation.calibrate_mirror import recommend

        class Pipeline:
            def process_frame(self, path):
                if path == "held-out":
                    raise AssertionError("accessed test sample")
                return dict(detections=[dict(confidence=float(path))], segmentations=[])

        report = recommend(Pipeline(), [("0.2", 0), ("0.3", 1), ("held-out", 1)], [0, 1])
        self.assertEqual(report["detections"]["threshold"], 0.30)
        self.assertEqual(report["segmentations"]["threshold"], 0.40)

"""Suggest ONNX presence thresholds without looking at the mirror benchmark."""
import argparse
import json

from ai.evaluation.benchmark import ROOT
from src.evaluation import metrics, split_samples, tune


def recommend(pipeline, samples, ids):
    labels = []
    scores = {"detections": [], "segmentations": []}
    for i in ids:
        path, label = samples[i]
        result = pipeline.process_frame(str(path))
        labels.append(label)
        for key, values in scores.items():
            values.append(max((item["confidence"] for item in result[key]), default=0.0))
    report = {}
    for key, values in scores.items():
        cutoff = tune(labels, values, 0.40)
        report[key] = dict(threshold=cutoff, baseline=metrics(labels, values, 0.40),
                           validation=metrics(labels, values, cutoff))
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--nano", action="store_true")
    args = parser.parse_args()
    from ai.pipeline.mirror_pipeline import FitRangeMirrorPipeline

    data = ROOT / "dataset"
    samples = [(p, label) for label in (0, 1)
               for p in sorted((data / "human detection dataset" / str(label)).rglob("*"))
               if p.suffix.lower() in {".png", ".jpg", ".jpeg", ".bmp", ".webp"}]
    _, validation, _ = split_samples(samples, manifest=data / "independent_validation/manifest.csv")
    suffix = "_nano" if args.nano else ""
    pipeline = FitRangeMirrorPipeline(
        detection_model_path=ROOT / f"models/human_detection/human_detection{suffix}.onnx",
        segmentation_model_path=ROOT / f"models/human_segmentation/human_segmentation{suffix}.onnx",
        det_conf=0.05, seg_conf=0.05, enable_pose=False, single_person_mode=False,
    )
    try:
        print(json.dumps(recommend(pipeline, samples, validation), indent=2))
    finally:
        pipeline.close()


if __name__ == "__main__":
    main()

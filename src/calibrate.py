"""Compare YOLO person presence thresholds using the classifier's split."""
import json
from pathlib import Path

from evaluation import metrics, split_samples, tune

ROOT = Path(__file__).resolve().parents[1]


def main():
    from torchvision.datasets import ImageFolder
    from ultralytics import YOLO

    data = ImageFolder(ROOT / "dataset" / "human detection dataset")
    if data.classes != ["0", "1"]:
        raise ValueError("Expected 0 (absent) and 1 (present)")
    _, validation, test = split_samples(data.samples, manifest=ROOT / "dataset/independent_validation/manifest.csv")
    model = YOLO(str(ROOT / "models" / "yolo11n.pt"))

    def predict(ids):
        scores = []
        for i in ids:
            result = model.predict(source=data.samples[i][0], classes=[0], conf=0.05,
                                   imgsz=640, verbose=False)[0]
            scores.append(max(result.boxes.conf.tolist(), default=0.0))
        return [data.targets[i] for i in ids], scores

    threshold = tune(*predict(validation), default=0.35)
    labels, scores = predict(test)
    report = {"validation_choice": threshold, "test": {
        str(t): metrics(labels, scores, t) for t in (0.25, 0.35, threshold)
    }}
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()

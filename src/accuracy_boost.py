"""Select one improved still-image presence recipe on validation, then test once.

This is not a bounding-box, tracking, face, count or live-camera benchmark.
The held-out labels are folder labels, not manually audited ground truth.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import time
from pathlib import Path

from evaluation import metrics, split_samples, tune

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "dataset" / "human detection dataset"
WEIGHTS = ROOT / "models" / "yolo11n.pt"
BACKBONE = "shipped-yolo11n:pooled-layers-4-6-10:256px"
SIZES = (640, 960)
DEFAULT_THRESHOLD = 0.35


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as file:
        for chunk in iter(lambda: file.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def blend(first, second, alpha):
    if len(first) != len(second) or not 0 <= alpha <= 1:
        raise ValueError("Incompatible scores or blend weight")
    return [(1 - alpha) * a + alpha * b for a, b in zip(first, second)]


def choice(labels, recipes, default=DEFAULT_THRESHOLD):
    """Recipes are ordered from least to most complex for stable ties."""
    selected = None
    for name, scores in recipes:
        threshold = tune(labels, scores, default)
        result = metrics(labels, scores, threshold)
        candidate = (name, threshold, result)
        if selected is None or result["accuracy"] > selected[2]["accuracy"]:
            selected = candidate
    if selected is None:
        raise ValueError("No candidate recipes")
    return selected


def split_fingerprint(data, groups):
    digest = hashlib.sha256()
    for group_name, indices in groups:
        for i in indices:
            path, label = data.samples[i]
            digest.update(f"{group_name}:{Path(path).relative_to(DATA).as_posix()}:{label}:{sha256(path)}\n".encode())
    return digest.hexdigest()


def score_detector(model, paths, size, device="cpu", batch=8, augment=False):
    """Score matched square-padded batches for both baseline and candidate."""
    scores = []
    start = time.perf_counter()
    for offset in range(0, len(paths), batch):
        chunk = paths[offset:offset + batch]
        results = model.predict(source=[str(p) for p in chunk], classes=[0], conf=0.05,
                                imgsz=size, rect=False, device=device, max_det=100, augment=augment,
                                verbose=False)
        if len(results) != len(chunk):
            raise ValueError("Detector returned the wrong number of results")
        for result in results:
            boxes = result.boxes
            scores.append(max(boxes.conf.tolist(), default=0.0) if boxes is not None else 0.0)
        if offset % (batch * 5) == 0 or offset + batch >= len(paths):
            print(f"YOLO {size}: {min(offset + batch, len(paths))}/{len(paths)}", flush=True)
    return scores, time.perf_counter() - start


def backbone(device):
    from ultralytics import YOLO
    from torchvision import transforms
    from torchvision.transforms import InterpolationMode

    # Extract pooled feature maps from the existing detector backbone.
    # No external weight downloads and no training on evaluation images.
    model = YOLO(str(WEIGHTS)).model.float().eval().to(device)
    preprocess = transforms.Compose([
        transforms.Resize((256, 256), interpolation=InterpolationMode.BILINEAR,
                          antialias=True),
        transforms.ToTensor(),
    ])
    return model, preprocess


def embed(model, preprocess, paths, device, batch=16):
    import numpy as np
    import torch
    from PIL import Image

    result = []
    start = time.perf_counter()
    with torch.inference_mode():
        for offset in range(0, len(paths), batch):
            tensors = []
            for path in paths[offset:offset + batch]:
                with Image.open(path) as image:
                    tensors.append(preprocess(image.convert("RGB")))
            images = torch.stack(tensors).to(device)
            vectors = torch.stack(model.predict(images, embed=[4, 6, 10]))
            result.append(vectors.cpu().numpy())
            if offset % (batch * 5) == 0 or offset + batch >= len(paths):
                print(f"YOLO backbone features: {min(offset + batch, len(paths))}/{len(paths)}", flush=True)
    return np.concatenate(result), time.perf_counter() - start


def fit_heads(train_x, train_y, validation_x):
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler

    scaler = StandardScaler().fit(train_x)
    x = scaler.transform(train_x)
    val = scaler.transform(validation_x)
    candidates = []
    for c in (0.01, 0.1, 1.0, 10.0):
        clf = LogisticRegression(C=c, max_iter=1000, random_state=42)
        clf.fit(x, train_y)
        # Fold scaling into the linear head for portable inference.
        coef = (clf.coef_[0] / scaler.scale_)
        intercept = float(clf.intercept_[0] - coef @ scaler.mean_)
        candidates.append((c, coef.tolist(), intercept, clf.predict_proba(val)[:, 1].tolist()))
    return candidates


def head_prob(features, coef, intercept):
    import numpy as np

    z = np.asarray(features, dtype=np.float64) @ np.asarray(coef, dtype=np.float64) + intercept
    return (1.0 / (1.0 + np.exp(-np.clip(z, -700, 700)))).tolist()



def load_presence_recipe(path):
    """Read embedded JSON coefficients or a verified Safetensors model export."""
    path = Path(path)
    recipe = json.loads(path.read_text(encoding="utf-8"))
    if "head_weights" in recipe:
        import numpy as np
        from safetensors.numpy import load_file

        name = recipe["head_weights"]
        if not isinstance(name, str) or Path(name).name != name or not name.endswith(".safetensors"):
            raise ValueError("Invalid model weight filename")
        weight_path = path.parent / name
        if sha256(weight_path) != recipe["head_weights_sha256"]:
            raise ValueError("Learned head weights do not match configuration")
        tensors = load_file(str(weight_path))
        if set(tensors) != {"coefficient", "intercept"}:
            raise ValueError("Unexpected model tensors")
        coef, intercept = tensors["coefficient"], tensors["intercept"]
        if (coef.shape != (512,) or intercept.shape != (1,) or
                not np.isfinite(coef).all() or not np.isfinite(intercept).all()):
            raise ValueError("Invalid learned head shape or values")
        recipe["coef"] = coef.tolist()
        recipe["intercept"] = float(intercept[0])
    return recipe


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT / "runs" / "accuracy_boost")
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--device", default="cpu", choices=["cpu", "cuda"])
    parser.add_argument("--detector-only", action="store_true")
    parser.add_argument("--batch", type=int, default=8)
    parser.add_argument("--predict", type=Path, nargs="+", help="Use a saved presence_recipe.json")
    parser.add_argument("--recipe", type=Path, default=ROOT / "runs" / "accuracy_boost" / "presence_recipe.json")
    args = parser.parse_args()
    if args.threads < 1 or args.batch < 1:
        parser.error("--threads and --batch must be positive")
    import torch
    import torchvision
    import ultralytics
    from torchvision.datasets import ImageFolder
    from ultralytics import YOLO

    torch.set_num_threads(args.threads)
    torch.manual_seed(42)
    if args.predict:
        recipe = load_presence_recipe(args.recipe)
        if recipe["weights_sha256"] != sha256(WEIGHTS):
            raise ValueError("YOLO weights do not match recipe")
        if recipe["backbone"] not in (None, BACKBONE):
            raise ValueError("Unknown backbone")
        model = YOLO(str(WEIGHTS))
        ys, _ = score_detector(model, args.predict, recipe["imgsz"], args.device, args.batch,
                               augment=bool(recipe.get("augment", False)))
        if recipe["alpha"]:
            net, transform = backbone(args.device)
            feats, _ = embed(net, transform, args.predict, args.device)
            hs = head_prob(feats, recipe["coef"], recipe["intercept"])
            scores = blend(ys, hs, recipe["alpha"])
        else:
            scores = ys
        for path, score in zip(args.predict, scores):
            print(json.dumps({"image": str(path), "person_present": score >= recipe["threshold"],
                              "presence_score": score, "threshold": recipe["threshold"]}))
        return

    if args.output.exists():
        raise FileExistsError(f"Use a new output directory: {args.output}")
    data = ImageFolder(DATA)
    if data.classes != ["0", "1"]:
        raise ValueError("Expected class 0=absent, 1=present")
    train, val, test = split_samples(data.samples, 42)

    def paths(ids):
        return [data.samples[i][0] for i in ids]

    def labels(ids):
        return [data.targets[i] for i in ids]

    vl, tl = labels(val), labels(test)
    model = YOLO(str(WEIGHTS))
    score_val, times = {}, {}
    for size in SIZES:
        score_val[size], seconds = score_detector(model, paths(val), size, args.device, args.batch)
        times[f"validation_yolo_{size}"] = seconds
    det_size, det_threshold, det_val = choice(vl, [(s, score_val[s]) for s in SIZES])
    print("Locked detector:", det_size, det_threshold, det_val, flush=True)

    # The learned head sees training data only. Select C, blend weight and
    # threshold using validation only. Test features/predictions come later.
    candidate_recipes = [((s, 0.0, None), score_val[s]) for s in SIZES]
    heads = {}
    net = transform = None
    if not args.detector_only:
        net, transform = backbone(args.device)
        train_x, duration = embed(net, transform, paths(train), args.device)
        times["training_features"] = duration
        val_x, duration = embed(net, transform, paths(val), args.device)
        times["validation_features"] = duration
        for c, coef, intercept, pred in fit_heads(train_x, labels(train), val_x):
            heads[c] = (coef, intercept)
            for size in SIZES:
                for alpha in (0.25, 0.5, 0.75, 1.0):
                    candidate_recipes.append(((size, alpha, c),
                                              blend(score_val[size], pred, alpha)))
    (size, alpha, c), threshold, selected_val = choice(vl, candidate_recipes)
    print("Locked presence recipe:", size, alpha, c, threshold, selected_val, flush=True)

    # No changes to the chosen recipes after this point.
    test_scores = {}
    for s in sorted({640, det_size, size}):
        test_scores[s], duration = score_detector(model, paths(test), s, args.device, args.batch)
        times[f"test_yolo_{s}"] = duration
    coef = intercept = None
    candidate = test_scores[size]
    if alpha:
        coef, intercept = heads[c]
        test_x, duration = embed(net, transform, paths(test), args.device)
        times["test_features"] = duration
        candidate = blend(candidate, head_prob(test_x, coef, intercept), alpha)
    weights_digest = sha256(WEIGHTS)
    recipe = {"version": 1, "scope": "still-image binary person presence",
              "weights_sha256": weights_digest, "imgsz": size, "alpha": alpha,
              "regularization_c": c, "backbone": BACKBONE if alpha else None,
              "coef": coef, "intercept": intercept, "threshold": threshold}
    report = {
        "scope": "Still-image folder-label agreement only; no box, count, face, tracking or webcam metrics.",
        "seed": 42,
        "detector_batch": args.batch,
        "detector_rect": False,
        "split": {"train": len(train), "validation": len(val), "test": len(test),
                  "sha256": split_fingerprint(data, [("train", train), ("val", val), ("test", test)])},
        "weights_sha256": weights_digest,
        "versions": {"torch": torch.__version__, "torchvision": torchvision.__version__,
                     "ultralytics": ultralytics.__version__},
        "validation": {"detector": {"imgsz": det_size, "threshold": det_threshold, "metrics": det_val},
                       "presence": {"imgsz": size, "alpha": alpha, "C": c,
                                    "threshold": threshold, "metrics": selected_val}},
        "test": {"yolo_640_025": metrics(tl, test_scores[640], 0.25),
                 "yolo_640_035": metrics(tl, test_scores[640], 0.35),
                 "selected_detector": metrics(tl, test_scores[det_size], det_threshold),
                 "selected_presence": metrics(tl, candidate, threshold)},
        "elapsed_seconds": {k: round(v, 2) for k, v in times.items()},
    }
    args.output.mkdir(parents=True)
    (args.output / "presence_recipe.json").write_text(json.dumps(recipe, indent=2) + "\n", encoding="utf-8")
    (args.output / "report.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    main()

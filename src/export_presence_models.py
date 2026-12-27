"""Export the measured experimental learned head as Safetensors, not a new detector."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from safetensors.numpy import save_file, load_file

ROOT = Path(__file__).resolve().parents[1]
RUN = ROOT / "runs" / "accuracy_boost_20261227"


def file_sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def export(source, tta_source, destination):
    source = Path(source)
    tta_source = Path(tta_source)
    destination = Path(destination)
    r = json.loads(source.read_text(encoding="utf-8"))
    tta = json.loads(tta_source.read_text(encoding="utf-8"))
    if r["backbone"] != "shipped-yolo11n:pooled-layers-4-6-10:256px" or not r["alpha"]:
        raise ValueError("Expected the measured learned presence candidate")
    coef = np.asarray(r["coef"], dtype=np.float64)
    bias = np.asarray([r["intercept"]], dtype=np.float64)
    if coef.shape != (512,) or not np.isfinite(coef).all() or not np.isfinite(bias).all():
        raise ValueError("Invalid learned head")
    names = ("presence_head_candidate.safetensors", "presence_head_candidate_config.json", "yolo11n_recall_candidate.json")
    destination.mkdir(parents=True, exist_ok=True)
    if any((destination / n).exists() for n in names):
        raise FileExistsError("Use a fresh destination; existing model files are not overwritten")
    weights = destination / names[0]
    save_file({"coefficient": coef, "intercept": bias}, str(weights),
              metadata={"architecture":"yolo11n frozen backbone + trained linear presence head",
                        "status":"experimental; not a replacement for original detector"})
    loaded = load_file(str(weights))
    np.testing.assert_array_equal(loaded["coefficient"], coef)
    np.testing.assert_array_equal(loaded["intercept"], bias)
    cfg = dict(r)
    del cfg["coef"]
    del cfg["intercept"]
    cfg.update({"model_status": "experimental: not selected over YOLO on held-out test",
                "head_weights": names[0], "head_weights_sha256": file_sha(weights),
                "test_image_accuracy": 133 / 138,
                "note": "Requires original models/yolo11n.pt; no bounding boxes, counts or tracking."})
    (destination / names[1]).write_text(json.dumps(cfg, indent=2) + "\n", encoding="utf-8")
    tta.update({"model_status":"optional recall-focused still-image inference; not retrained YOLO weights",
                "test_image_accuracy":134/138,
                "test_recall":81/84, "test_precision":81/82,
                "note":"Uses original yolo11n.pt with test-time augmentation. Exploratory repeated split, one additional false alarm."})
    (destination / names[2]).write_text(json.dumps(tta, indent=2) + "\n", encoding="utf-8")
    return names


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT / "models")
    a = parser.parse_args()
    print("Exported:", ", ".join(export(RUN / "presence_recipe.json", RUN / "tta_presence_recipe.json", a.output)))

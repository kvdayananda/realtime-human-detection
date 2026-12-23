"""Shared binary image-level evaluation for the two person models."""
import csv
import hashlib
from pathlib import Path

from sklearn.model_selection import train_test_split


def split_samples(samples, seed=42, manifest=None):
    # The independent set was re-encoded, so reserve original paths too.
    reserved_paths = set()
    if manifest is not None:
        with manifest.open(encoding="utf-8-sig", newline="") as stream:
            reserved_paths = {(manifest.parents[2] / row["original_source_path"]).resolve()
                              for row in csv.DictReader(stream)}
        if not reserved_paths.issubset({Path(path).resolve() for path, _ in samples}):
            raise ValueError("Cannot resolve every benchmark source in training dataset")
    groups = {}
    for i, (path, label) in enumerate(samples):
        digest = hashlib.sha256(Path(path).read_bytes()).digest()
        groups.setdefault(digest, []).append(i)

    kept = []
    for indices in groups.values():
        if any(Path(samples[i][0]).resolve() in reserved_paths for i in indices):
            continue
        if len({samples[i][1] for i in indices}) > 1:
            print("Skipping conflicting labels:", [str(samples[i][0]) for i in indices])
        else:
            kept.append(indices[0])

    def split(ids, fraction):
        return train_test_split(ids, test_size=fraction, random_state=seed,
                                stratify=[samples[i][1] for i in ids])

    train, reserved = split(kept, 0.30)
    val, test = split(reserved, 0.50)
    return train, val, test


def metrics(labels, scores, threshold):
    if len(labels) == 0 or len(labels) != len(scores):
        raise ValueError("Expected one score per labeled image")
    tp = tn = fp = fn = 0
    for label, score in zip(labels, scores):
        if label == 1:
            if score >= threshold:
                tp += 1
            else:
                fn += 1
        elif score >= threshold:
            fp += 1
        else:
            tn += 1
    return dict(accuracy=(tp + tn) / len(labels), precision=tp / max(tp + fp, 1),
                recall=tp / max(tp + fn, 1), f1=2 * tp / max(2 * tp + fp + fn, 1),
                tp=tp, tn=tn, fp=fp, fn=fn)


def tune(labels, scores, default):
    """Maximize validation accuracy, preferring the default in a tie."""
    candidates = [default] + [i / 100 for i in range(10, 91, 5)]
    return max(candidates, key=lambda t: (metrics(labels, scores, t)["accuracy"],
                                          -abs(t - default)))

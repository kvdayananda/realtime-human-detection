"""Flag possible near-duplicate images across the exact-hash data split.

Difference-hash proximity is only a review signal, not proof of duplicate
scenes or wrong labels. It never edits dataset images or class labels.
"""
import argparse
import json
from collections import Counter
from pathlib import Path

from PIL import Image, ImageOps

from evaluation import split_samples

DATA = Path(__file__).resolve().parents[1] / "dataset" / "human detection dataset"


def dhash(path):
    with Image.open(path) as im:
        resized = ImageOps.grayscale(im.convert("RGB")).resize((9, 8))
        pixels = list(resized.getdata())
    result = 0
    for y in range(8):
        for x in range(8):
            result = (result << 1) | (pixels[y * 9 + x] > pixels[y * 9 + x + 1])
    return result


def audit(samples, distance=4):
    if not 0 <= distance <= 64:
        raise ValueError("Distance must be between 0 and 64")
    train, validation, test = split_samples(samples)
    sections = {i: name for name, ids in (("train", train), ("validation", validation),
                                         ("test", test)) for i in ids}
    hashes = {i: dhash(samples[i][0]) for i in sections}
    pairs, opposite = Counter(), Counter()
    ids = list(sections)
    for pos, i in enumerate(ids):
        for j in ids[pos + 1:]:
            if sections[i] != sections[j] and (hashes[i] ^ hashes[j]).bit_count() <= distance:
                key = " / ".join(sorted([sections[i], sections[j]]))
                pairs[key] += 1
                if samples[i][1] != samples[j][1]:
                    opposite[key] += 1
    return {
        "method": f"64-bit difference hash, Hamming distance <={distance} across exact-deduplicated splits; candidate near-duplicates only, may include false matches; no labels changed",
        "split_counts": dict(Counter(sections.values())),
        "cross_split_candidate_pairs": dict(pairs),
        "opposite_folder_label_pairs": dict(opposite),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--distance", type=int, default=4)
    args = parser.parse_args()
    allowed = {".png", ".jpg", ".jpeg", ".bmp", ".webp"}
    samples = [(str(p), int(c)) for c in ("0", "1") for p in sorted((DATA / c).rglob("*"))
               if p.is_file() and p.suffix.lower() in allowed]
    print(json.dumps(audit(samples, args.distance), indent=2))


if __name__ == "__main__":
    main()

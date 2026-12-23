# FitRange Mirror model comparison

## Results on 23 December 2026

Both configurations ran on the same 31 reviewed positive scenes (59 boxes) and 30 empty controls from revision 840df08. The remaining 69 positives were excluded pending review. There were no pose point annotations, so landmark accuracy is unknown.

| Measure | YOLO11s + Full | YOLO11n + Lite |
|---|---:|---:|
| Detection precision | 67.14% | 70.31% |
| Detection recall | 79.66% | 76.27% |
| Detection F1 | 72.87% | 73.17% |
| Matched / extra / missed boxes | 47 / 23 / 12 | 45 / 19 / 14 |
| Mean mask IoU | 48.59% | 43.43% |
| Mean Dice | 64.66% | 58.06% |
| Positive scenes with pose | 24 / 31 | 26 / 31 |
| Detection false alarms on empty scenes | 1 / 30 | 1 / 30 |
| Segmentation false alarms on empty scenes | 1 / 30 | 1 / 30 |
| Pose false alarms on empty scenes | 3 / 30 | 5 / 30 |

[Default frame results](benchmarks/default.json) · [Nano frame results](benchmarks/nano.json)

Both runs used existing weights. The CPU runs shared resources with other processes, so timings are diagnostic only. Runtime versions were Python 3.12, ONNX Runtime 1.20.1, OpenCV 4.11.0, MediaPipe 0.10.21 and NumPy 1.26.4.

## Run the benchmark

Run from the repository root in a Python 3.11 or 3.12 environment with the repository dependencies. The two commands use the same list of reviewed images. Save reports under separate names.

```bash
python -m ai.evaluation.benchmark --nano --output runs/unified/nano.json
python -m ai.evaluation.benchmark --output runs/unified/default.json
```

The default uses human_detection.onnx, human_segmentation.onnx and pose_landmarker_full.task. The smaller configuration uses the two _nano.onnx files and pose_landmarker_lite.task. The runner records weight hashes, confidence settings, frame IDs, per-frame scores and CPU pipeline latency after one warmup. It uses all people and static pose mode. It excludes disk reads, rendering and scoring from latency. Results on still images do not measure live tracking or webcam FPS.

## Scoring

- Detection matches predictions in descending confidence order to at most one unused person box at IoU ≥ 0.50. Precision, recall and F1 use pooled box counts at the specified cutoff. These differ from AP and whole-image accuracy.
- Segmentation compares the combined person mask with the annotated foreground. IoU and Dice average over positive images only. Empty-scene false alarms count images separately for each model.
- Pose presence counts positive frames returning a pose, even in a crowd. A returned pose can still have wrong landmarks. PCK is null without human-reviewed point annotations.
- Pending rows in manifest.csv are excluded and listed in the report. Missing reviewed labels, duplicate frames and inconsistent dimensions stop the run. Status comes from the repository manifest. The benchmark does not certify annotation quality.

For keypoint scoring, place an optional file such as `dataset/independent_validation/annotations/pose/val_pos_001.json` alongside the existing annotation directories. Use only reviewed single-person frames. This example illustrates the format with hypothetical coordinates.

```json
{"status":"human_verified","points":[[11,101,90],[12,154,93]]}
```

Each point contains a MediaPipe landmark ID (0–32), x and y in original image pixels. Include only visible, manually annotated points. PCK counts points within 10% of the longer ground-truth box side. Missing predicted points and missed poses count as misses. A point file cannot be generated from the predictions under test.

## Training and calibration

The separate image classifier and original YOLO webcam utilities are under src. New training and calibration runs reserve all manifest source paths, including pending cases, and their exact copies before stratifying. Existing weights have unknown training overlap. Use independent new sessions for a final deployment check.

```bash
python src/calibrate.py
python src/train.py --baseline
python src/train.py
python -m unittest discover -s src -p test_evaluation.py
python -m unittest tests.test_benchmark
```

Calibration selects a validation cutoff for the legacy PyTorch YOLO11n presence classifier. It does not modify the mirror defaults. The ResNet candidate uses color jitter, frozen batch normalization statistics and staged layer4 fine-tuning. Checkpoints and validation-selected thresholds go to runs/resnet_baseline and runs/resnet_candidate. The legacy face runner processes clean frames before drawing. It requires a MediaPipe version with the solutions API.

Use `python -m ai.evaluation.calibrate_mirror` (optionally with --nano) to suggest ONNX detection and segmentation cutoffs from the separate folder-label validation split. These optimize image presence accuracy only, using maximum confidence per image. They are not estimates of box F1 or mask IoU. No settings are automatically applied.

For the mirror, pass --det-conf, --seg-conf and --pose-conf to the benchmark to evaluate preselected settings. Choose thresholds on separate calibration images before reporting held-out scores. The default cutoffs are 0.40, 0.40 and 0.50.

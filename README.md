# Real-time human and face detection

The webcam uses YOLO11n with ByteTrack for people and MediaPipe for faces.
ResNet-18 is a separate whole-image presence classifier. Its output does
not locate people or change the webcam count.

## What the saved results measure

At commit dde9de1, runs/full_dataset_check/preliminary_report.csv has
518 true positives, 346 true negatives, 16 false positives and 41 false
negatives against the folder labels. That is 93.81% image agreement,
97.00% precision and 92.67% recall at the check script's 0.25 threshold.
The webcam uses 0.35. The CSV has no confidence scores or annotations for
boxes, tracks or faces. It cannot measure those tasks or predict the effect
of a different threshold.

The training and calibration scripts hash file contents. They keep one
copy of each same-label duplicate (0/161.png and 0/205.png, 1/214.png
and 1/244.png) and skip both conflicting copies (0/162.png and
1/394.png). Review the latter before relabeling. This leaves 641 training,
138 validation and 138 test images. Similar frames can still cross splits.
For deployment, also evaluate on separate labeled camera sessions.

## Compare candidates

From the project root with Python 3.11 and matching PyTorch and torchvision
builds installed, install the remaining dependencies in a virtual environment.
MediaPipe must provide the legacy solutions API.

```sh
python -m pip install "numpy<2" "opencv-contrib-python<4.12" "opencv-python<4.12" mediapipe==0.10.21 ultralytics lap scikit-learn safetensors
python -m unittest discover -s src -p test_evaluation.py
python src/calibrate.py
python src/train.py --baseline
python src/train.py
python src/detect.py
```

YOLO calibration compares the two existing cutoffs with a validation-selected
cutoff on held-out still images. To try the validation choice, pass its value
to --person-conf in detect.py. Check missed people, false alarms, ID changes
and FPS on representative clips before adopting it. Tracking can change the
outcome. No default is changed automatically.

ResNet training downloads pretrained weights on first use. The baseline
repeats the original recipe on the new split. The candidate adds color
augmentation, freezes batch normalization statistics and fine-tunes layer4
after two warm-up epochs. Each saves its best validation-loss checkpoint
and positive_threshold in runs/resnet_baseline or runs/resnet_candidate.
Re-running a recipe replaces its own outputs. Compare test accuracy and
recall at 0.5 and at the validation-selected threshold. Keep the original
models until benchmarks support replacing them.

Face detection runs before drawing any overlays. Compare --face-model 0
(short range) and --face-model 1 (full range) using the same labeled scenes.
Use --face-conf to adjust the cutoff. Press Q to quit.

## Accuracy improvement experiment

`src/accuracy_boost.py` compares the original YOLO11n at 640px with a
960px candidate and an optional learned presence head using the shipped YOLO backbone. It uses
the same exact-hash-cleaned 70/15/15 split as the earlier evaluation.
The linear head is fitted only on training images; proposed confidence,
image size and optional blend with YOLO are selected on validation
images before the final test is scored. The exported recipe predicts
whether an image contains a person, not a location or number of people.

```sh
python -m pip install ultralytics torchvision scikit-learn pillow
python -m unittest discover -s src -p test_evaluation.py
python -m unittest discover -s src -p test_accuracy_boost.py
python src/audit_split.py
python src/accuracy_boost.py --threads 4
python src/accuracy_boost.py --recipe runs/accuracy_boost/presence_recipe.json --predict path/to/image.jpg
```

The benchmark uses matched square-padded batches at both resolutions.
It uses the shipped YOLO weights and a small newly trained linear head on
pooled backbone features (no external model download). Pass `--detector-only`
to skip the learned head. Use a new `--output` directory on each run to
preserve previous evidence. Accuracy refers to folder-label agreement
on 138 held-out still images; it does not establish 100% performance,
bounding-box mAP, person count, tracking, or face detection accuracy.

The webcam has an optional `--person-imgsz 960` argument; its default
resolution and confidence are unchanged. A validated still-image detector
setting must also be checked against representative webcam recordings for
latency, missed people, false alarms and track consistency before adopting
it. A presence classifier must never invent boxes or count people.

The split audit flags candidate near duplicates using a 64-bit difference
hash. Treat those pairs as a review queue, not definitive label errors.
Exact duplicate/conflict removal cannot establish independence of
similar images or camera sessions; use a separate session-level test
with reviewed labels and bounding boxes for stronger evidence.

### Measured offline results (27 December 2026)

Run: `runs/accuracy_boost_20261227/report.json`. Code at the measured
offline benchmark revision: `3ffffa2`. CPU; exact same 138-image test set
for all rows below. The original 93.81% full-folder report used a different
evaluation scope, so it cannot be subtracted from these results to claim
an accuracy gain.

| Method | Correct / 138 | Accuracy | Precision | Recall | False positives | Missed positives |
|---|---:|---:|---:|---:|---:|---:|
| YOLO 640px, confidence 0.35 (original default) | 134 | 97.10% | 100.00% | 95.24% | 0 | 4 |
| YOLO 640px, confidence 0.25 | 134 | 97.10% | 100.00% | 95.24% | 0 | 4 |
| Validation-selected YOLO 640px, confidence 0.20 | 134 | 97.10% | 100.00% | 95.24% | 0 | 4 |
| Validation-selected YOLO + learned presence head | 133 | 96.38% | 98.77% | 95.24% | 1 | 4 |

The learned head performed better on validation (96.38% vs 94.93%) but
worse on the held-out test. The saved `presence_recipe.json` is therefore
experimental, not the recommended replacement. Keep the shipped YOLO
weights and original webcam defaults. The difference-hash audit identified
15 candidate near-duplicate cross-split pairs (7 train/test, 2
validation/test); this is a limitation of the current benchmark. Review
camera-session separation and actual detection annotations before making
a deployment claim.

### Additional recall-focused augmentation experiment

Run: `runs/accuracy_tta_20261227.json`. This second candidate reused the
same split after the first benchmark, so its test result is exploratory
and is not a new independent evaluation. Native YOLO test-time
augmentation (scaled and flipped inputs) was locked on validation at
640px and confidence 0.40 before evaluating the test. Validation accuracy
increased from 94.93% to 97.10%. On the 138-image test, accuracy tied the
unaugmented baseline at 97.10% (134/138), with recall 96.43% vs 95.24%.
It missed three positive images rather than four, but introduced one
false alarm (precision 98.78% vs 100.00%). This is a recall/precision
trade-off, not a verified overall accuracy increase. The extra inference
is slower (312 seconds vs 74 seconds in the measured CPU test).
Keep the existing webcam defaults unless a separate labeled camera
benchmark supports a change.

To try the optional recall-focused **still-image** recipe locally:

```sh
python src/accuracy_boost.py --recipe runs/accuracy_boost_20261227/tta_presence_recipe.json --predict path/to/image.jpg
```

For further accuracy work, review false negatives and potential label
conflicts on a development split; collect an entirely new labeled test
set separated by camera session before claiming a real improvement.

### Model artifacts in models/

The original `human_classifier.safetensors` is the ResNet classifier;
`human_classifier_config.json` is its configuration (not another model);
`yolo11n.pt` contains the detector weights. They are unchanged: no
candidate achieved a higher held-out accuracy and the binary
folder labels do not provide the bounding-box annotations needed
to fine-tune the detector properly.

The new measured candidates are now available as actual model artifacts:

- `models/presence_head_candidate.safetensors` contains the 512 trained
  coefficients and intercept from the offline YOLO-backbone classifier.
  It is **not** a full ResNet or YOLO checkpoint, and scored 96.38%;
  use its matching configuration with the shipped YOLO weights.
- `models/presence_head_candidate_config.json` describes the learned
  head and verifies its SHA-256 before loading it.
- `models/yolo11n_recall_candidate.json` is the separate, optional
  test-time augmentation configuration, not newly trained YOLO weights.
  It achieved 97.10% exploratory still-image agreement with higher recall
  but one additional false alarm.

```sh
python -m pip install safetensors
python src/accuracy_boost.py --recipe models/presence_head_candidate_config.json --predict path/to/image.jpg
python src/accuracy_boost.py --recipe models/yolo11n_recall_candidate.json --predict path/to/image.jpg
```

The Safetensors export is lossless (64-bit floating-point coefficients
and intercept stored exactly). The original experiment JSON remains
available in runs/. To recreate the three artifacts without overwriting
existing files, use `python src/export_presence_models.py --output models_export`.

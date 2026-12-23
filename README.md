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

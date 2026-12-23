import argparse
from pathlib import Path
import json
import random

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Subset
from torchvision import datasets, transforms, models
from evaluation import split_samples, tune, metrics
from sklearn.metrics import (
    accuracy_score,
    classification_report,
)
from safetensors.torch import save_file


# --------------------------------------------------
# Configuration
# --------------------------------------------------

parser = argparse.ArgumentParser()
parser.add_argument("--baseline", action="store_true",
                    help="Repeat the original training recipe on the cleaned split")
baseline = parser.parse_args().baseline

PROJECT_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_DIR / "dataset" / "human detection dataset"
MODEL_DIR = PROJECT_DIR / "runs" / ("resnet_baseline" if baseline else "resnet_candidate")

MODEL_DIR.mkdir(parents=True, exist_ok=True)

SEED = 42
IMAGE_SIZE = 224
BATCH_SIZE = 8
EPOCHS = 8 if baseline else 15
LEARNING_RATE = 0.0001

random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

print(f"Device: {DEVICE}")
print(f"Dataset: {DATA_DIR}")


# --------------------------------------------------
# Image transformations
# --------------------------------------------------

train_transform = transforms.Compose([
    transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
    transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.1)
    if not baseline else nn.Identity(),
    transforms.RandomHorizontalFlip(p=0.5),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225],
    ),
])

eval_transform = transforms.Compose([
    transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225],
    ),
])


# --------------------------------------------------
# Dataset
# --------------------------------------------------

base_dataset = datasets.ImageFolder(DATA_DIR)

if base_dataset.classes != ["0", "1"]:
    raise ValueError(
        f"Expected two classes, found: {base_dataset.classes}"
    )

print("\nClass mapping:")
for index, name in enumerate(base_dataset.classes):
    print(f"  {index}: {name}")

train_indices, val_indices, test_indices = split_samples(
    base_dataset.samples, SEED, PROJECT_DIR / "dataset/independent_validation/manifest.csv"
)

print("\nDataset split:")
print(f"  Training:   {len(train_indices)}")
print(f"  Validation: {len(val_indices)}")
print(f"  Testing:    {len(test_indices)}")


# Use separate dataset objects so training augmentation
# does not affect validation and test images.
train_dataset = datasets.ImageFolder(
    DATA_DIR,
    transform=train_transform,
)

eval_dataset = datasets.ImageFolder(
    DATA_DIR,
    transform=eval_transform,
)

train_loader = DataLoader(
    Subset(train_dataset, train_indices),
    batch_size=BATCH_SIZE,
    shuffle=True,
    num_workers=0,
)

val_loader = DataLoader(
    Subset(eval_dataset, val_indices),
    batch_size=BATCH_SIZE,
    shuffle=False,
    num_workers=0,
)

test_loader = DataLoader(
    Subset(eval_dataset, test_indices),
    batch_size=BATCH_SIZE,
    shuffle=False,
    num_workers=0,
)


# --------------------------------------------------
# Model
# --------------------------------------------------

print("\nLoading pretrained ResNet-18...")

try:
    weights = models.ResNet18_Weights.DEFAULT
    model = models.resnet18(weights=weights)
except Exception as error:
    raise RuntimeError(
        "Could not load pretrained ResNet-18 weights. "
        "Check your internet connection and try again."
    ) from error

# Freeze the pretrained feature extractor.
for parameter in model.parameters():
    parameter.requires_grad = False

# Warm up the new head before fine-tuning the last residual block.
model.fc = nn.Linear(model.fc.in_features, 2)
model = model.to(DEVICE)

criterion = nn.CrossEntropyLoss()

if baseline:
    optimizer = torch.optim.Adam(model.fc.parameters(), lr=LEARNING_RATE)
else:
    optimizer = torch.optim.AdamW(
        [{"params": model.fc.parameters(), "lr": LEARNING_RATE * 5},
         {"params": model.layer4.parameters(), "lr": LEARNING_RATE / 5}],
    )


# --------------------------------------------------
# Evaluation helper
# --------------------------------------------------

def evaluate(loader):
    model.eval()

    all_labels = []
    scores = []
    total_loss = 0.0

    with torch.no_grad():
        for images, labels in loader:
            images = images.to(DEVICE)
            labels = labels.to(DEVICE)

            outputs = model(images)
            loss = criterion(outputs, labels)

            probabilities = outputs.softmax(dim=1)[:, 1]

            total_loss += loss.item() * images.size(0)

            all_labels.extend(labels.cpu().tolist())
            scores.extend(probabilities.cpu().tolist())

    average_loss = total_loss / len(loader.dataset)

    accuracy = accuracy_score(
        all_labels, [int(p >= 0.5) for p in scores]
    )

    return average_loss, accuracy, all_labels, scores


# --------------------------------------------------
# Training
# --------------------------------------------------

best_val_loss = float("inf")
best_weights = None
patience = 3
epochs_without_improvement = 0

print("\nStarting training...\n")

for epoch in range(EPOCHS):
    if not baseline and epoch == 2:
        model.layer4.requires_grad_(True)
    model.train()
    # Keep pretrained running statistics stable with small batches.
    for module in model.modules():
        if not baseline and isinstance(module, nn.BatchNorm2d):
            module.eval()

    running_loss = 0.0

    for images, labels in train_loader:
        images = images.to(DEVICE)
        labels = labels.to(DEVICE)

        optimizer.zero_grad()

        outputs = model(images)
        loss = criterion(outputs, labels)

        loss.backward()
        optimizer.step()

        running_loss += loss.item() * images.size(0)

    train_loss = running_loss / len(train_loader.dataset)

    val_loss, val_accuracy, _, _ = evaluate(val_loader)

    print(
        f"Epoch {epoch + 1}/{EPOCHS} | "
        f"Train loss: {train_loss:.4f} | "
        f"Validation loss: {val_loss:.4f} | "
        f"Validation accuracy: {val_accuracy:.4f}"
    )

    if val_loss < best_val_loss:
        best_val_loss = val_loss

        # Copy tensors to ordinary CPU tensors for export.
        best_weights = {
            key: value.detach().cpu().contiguous().clone()
            for key, value in model.state_dict().items()
        }

        epochs_without_improvement = 0
    else:
        epochs_without_improvement += 1

    if epochs_without_improvement >= patience:
        print("Early stopping: validation loss did not improve.")
        break


# --------------------------------------------------
# Save best model
# --------------------------------------------------

if best_weights is None:
    raise RuntimeError("Training did not produce model weights.")

model.load_state_dict(best_weights)
_, _, val_labels, val_scores = evaluate(val_loader)
threshold = tune(val_labels, val_scores, 0.5)

weights_path = MODEL_DIR / "human_classifier.safetensors"

save_file(best_weights, str(weights_path))

config = {
    "positive_threshold": threshold,
    "architecture": "resnet18",
    "num_classes": 2,
    "class_to_idx": base_dataset.class_to_idx,
    "image_size": IMAGE_SIZE,
    "normalization": {
        "mean": [0.485, 0.456, 0.406],
        "std": [0.229, 0.224, 0.225],
    },
    "best_validation_loss": best_val_loss,
}

config_path = MODEL_DIR / "human_classifier_config.json"

with open(config_path, "w", encoding="utf-8") as file:
    json.dump(config, file, indent=4)


# --------------------------------------------------
# Test best model
# --------------------------------------------------

test_loss, _, y_true, scores = evaluate(test_loader)
y_pred = [int(p >= threshold) for p in scores]
test_accuracy = accuracy_score(y_true, y_pred)
print("Default threshold:", metrics(y_true, scores, 0.5))
print("Validation threshold:", threshold, metrics(y_true, scores, threshold))

print("\nFinal test results")
print("-" * 40)
print(f"Test loss:     {test_loss:.4f}")
print(f"Test accuracy: {test_accuracy:.4f}")

print("\nClassification report:")
print(
    classification_report(
        y_true,
        y_pred,
        labels=list(range(len(base_dataset.classes))),
        target_names=base_dataset.classes,
        zero_division=0,
    )
)

print(f"\nSafetensors weights: {weights_path}")
print(f"Model configuration: {config_path}")
print("\nTraining completed.")
"""
Evaluate the trained ArSignModel on the held-out test set.

Reproduces the numbers in classification_report.txt and saves:
  - outputs/reports/classification_report.txt
  - outputs/figures/confusion_matrix.png

Run from the project root:
    python src/evaluation/evaluate.py
"""

import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import matplotlib.pyplot as plt
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    precision_recall_fscore_support,
)

_ROOT = Path(__file__).resolve().parents[2]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

import config
from src.model import ArSignModel
from src.dataloader import get_dataloaders

DEVICE = config.DEVICE


def load_best_model(num_classes, class_names_fallback):
    if not config.BEST_MODEL_PATH.exists():
        raise FileNotFoundError(
            f"Trained weights not found at {config.BEST_MODEL_PATH}. "
            "Train the model first: python src/training/train_model.py"
        )
    checkpoint = torch.load(config.BEST_MODEL_PATH, map_location=DEVICE)
    class_names = checkpoint.get("class_names", class_names_fallback)
    model = ArSignModel(num_classes=checkpoint.get("num_classes", num_classes))
    model.load_state_dict(checkpoint["model_state_dict"])
    model.to(DEVICE).eval()
    return model, class_names


@torch.no_grad()
def evaluate():
    config.set_seed(config.RANDOM_SEED)

    (_, _, test_loader, _, _, test_dataset) = get_dataloaders()
    class_names = test_dataset.classes

    model, class_names = load_best_model(len(class_names), class_names)
    criterion = nn.CrossEntropyLoss()

    all_preds, all_labels = [], []
    running_loss, total = 0.0, 0

    for images, labels in test_loader:
        images = images.to(DEVICE)
        labels = labels.to(DEVICE)
        outputs = model(images)
        running_loss += criterion(outputs, labels).item() * images.size(0)
        total += labels.size(0)
        _, predicted = torch.max(outputs, 1)
        all_preds.extend(predicted.cpu().numpy())
        all_labels.extend(labels.cpu().numpy())

    all_preds = np.array(all_preds)
    all_labels = np.array(all_labels)

    test_loss = running_loss / total
    test_acc = (all_preds == all_labels).mean()
    precision, recall, f1, _ = precision_recall_fscore_support(
        all_labels, all_preds, average="weighted", zero_division=0
    )

    report = classification_report(
        all_labels, all_preds, target_names=class_names, digits=2, zero_division=0
    )

    header = (
        "FINAL TEST EVALUATION\n"
        + "=" * 60 + "\n"
        + f"Test Loss     : {test_loss:.4f}\n"
        + f"Test Accuracy : {test_acc * 100:.2f}%\n"
        + f"Precision     : {precision:.4f}\n"
        + f"Recall        : {recall:.4f}\n"
        + f"F1-score      : {f1:.4f}\n\n"
    )
    full_report = header + report

    print(full_report)

    config.REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    config.FIGURES_DIR.mkdir(parents=True, exist_ok=True)

    (config.REPORTS_DIR / "classification_report.txt").write_text(
        full_report, encoding="utf-8"
    )

    cm = confusion_matrix(all_labels, all_preds)
    plt.figure(figsize=(12, 10))
    plt.imshow(cm, interpolation="nearest", cmap="Blues")
    plt.title("ArSignTutor Confusion Matrix (Test Set)")
    plt.colorbar()
    ticks = np.arange(len(class_names))
    plt.xticks(ticks, class_names, rotation=90, fontsize=7)
    plt.yticks(ticks, class_names, fontsize=7)
    plt.xlabel("Predicted")
    plt.ylabel("True")
    plt.tight_layout()
    plt.savefig(config.FIGURES_DIR / "confusion_matrix.png", dpi=200)
    plt.close()

    print(f"Saved report  -> {config.REPORTS_DIR / 'classification_report.txt'}")
    print(f"Saved figure  -> {config.FIGURES_DIR / 'confusion_matrix.png'}")


if __name__ == "__main__":
    evaluate()

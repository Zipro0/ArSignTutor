"""
Train ArSignModel (MobileNetV2) on the processed ArASL dataset.

All hyper-parameters come from config.py. The best checkpoint (by validation
accuracy) is saved together with the class-name ordering so inference can map
output indices back to the correct letters.
"""

import sys
from pathlib import Path

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.tensorboard import SummaryWriter
from tqdm import tqdm

_ROOT = Path(__file__).resolve().parents[2]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

import config
from src.model import ArSignModel
from src.dataloader import get_dataloaders

DEVICE = config.DEVICE


def run_epoch(model, loader, criterion, optimizer=None, desc="Train"):
    """Run one epoch. Pass optimizer=None for evaluation mode."""
    is_train = optimizer is not None
    model.train() if is_train else model.eval()

    running_loss = 0.0
    correct = 0
    total = 0

    context = torch.enable_grad() if is_train else torch.no_grad()
    with context:
        for images, labels in tqdm(loader, desc=desc, leave=False):
            images = images.to(DEVICE)
            labels = labels.to(DEVICE)

            if is_train:
                optimizer.zero_grad()

            outputs = model(images)
            loss = criterion(outputs, labels)

            if is_train:
                loss.backward()
                optimizer.step()

            running_loss += loss.item() * images.size(0)
            _, predicted = torch.max(outputs, 1)
            correct += (predicted == labels).sum().item()
            total += labels.size(0)

    return running_loss / total, correct / total


def main():
    config.set_seed(config.RANDOM_SEED)

    print("=" * 60)
    print("ARSIGNTUTOR TRAINING STARTED")
    print("=" * 60)
    print(f"Using device: {DEVICE}")

    (train_loader, val_loader, _,
     train_dataset, val_dataset, _) = get_dataloaders()

    class_names = train_dataset.classes
    num_classes = len(class_names)

    print(f"Train samples     : {len(train_dataset)}")
    print(f"Validation samples: {len(val_dataset)}")
    print(f"Number of classes : {num_classes}")
    print("-" * 60)

    model = ArSignModel(num_classes=num_classes).to(DEVICE)

    criterion = nn.CrossEntropyLoss(label_smoothing=config.LABEL_SMOOTHING)
    optimizer = optim.Adam(
        model.parameters(),
        lr=config.LEARNING_RATE,
        weight_decay=config.WEIGHT_DECAY,
    )
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="max", factor=0.5, patience=2
    )

    config.MODELS_DIR.mkdir(parents=True, exist_ok=True)

    log_dir = config.OUTPUTS_DIR / "tensorboard_logs"
    log_dir.mkdir(parents=True, exist_ok=True)
    writer = SummaryWriter(log_dir=str(log_dir))

    best_val_acc = 0.0

    for epoch in range(config.NUM_EPOCHS):
        print(f"\nEpoch [{epoch + 1}/{config.NUM_EPOCHS}]")
        print("-" * 60)

        train_loss, train_acc = run_epoch(
            model, train_loader, criterion, optimizer, desc="Training"
        )
        val_loss, val_acc = run_epoch(
            model, val_loader, criterion, optimizer=None, desc="Validation"
        )
        scheduler.step(val_acc)

        print(f"Train Loss: {train_loss:.4f} | Train Acc: {train_acc * 100:.2f}%")
        print(f"Val   Loss: {val_loss:.4f} | Val   Acc: {val_acc * 100:.2f}%")

        writer.add_scalar("Loss/train", train_loss, epoch + 1)
        writer.add_scalar("Loss/val",   val_loss,   epoch + 1)
        writer.add_scalar("Acc/train",  train_acc,  epoch + 1)
        writer.add_scalar("Acc/val",    val_acc,    epoch + 1)

        if val_acc > best_val_acc:
            best_val_acc = val_acc
            torch.save(
                {
                    "model_state_dict": model.state_dict(),
                    "class_names": class_names,
                    "num_classes": num_classes,
                    "best_val_acc": best_val_acc,
                    "epoch": epoch + 1,
                },
                config.BEST_MODEL_PATH,
            )
            print(f"Best model saved (val acc: {best_val_acc * 100:.2f}%)")

    writer.close()

    print("=" * 60)
    print("TRAINING COMPLETED")
    print(f"Best Validation Accuracy: {best_val_acc * 100:.2f}%")
    print(f"Best model path: {config.BEST_MODEL_PATH}")
    print("=" * 60)

    # Export best model to ONNX for faster inference
    onnx_path = config.MODELS_DIR / "best_model.onnx"
    checkpoint = torch.load(config.BEST_MODEL_PATH, map_location=DEVICE)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()
    dummy = torch.randn(1, config.CHANNELS, config.IMAGE_SIZE, config.IMAGE_SIZE).to(DEVICE)
    torch.onnx.export(
        model, dummy, str(onnx_path),
        input_names=["image"], output_names=["logits"],
        dynamic_axes={"image": {0: "batch"}, "logits": {0: "batch"}},
        opset_version=17,
    )
    print(f"ONNX model exported → {onnx_path}")


if __name__ == "__main__":
    main()

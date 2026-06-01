from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import torch

from src.dataloader import get_dataloaders, get_class_names


def main():
    print("=" * 60)
    print("DATALOADER VERIFICATION")
    print("=" * 60)

    train_loader, val_loader, test_loader, train_dataset, val_dataset, test_dataset = get_dataloaders()

    print(f"Train samples     : {len(train_dataset)}")
    print(f"Validation samples: {len(val_dataset)}")
    print(f"Test samples      : {len(test_dataset)}")

    print("-" * 60)

    class_names = get_class_names()

    print(f"Number of classes : {len(class_names)}")
    print("Class names:")
    print(class_names)

    print("-" * 60)

    images, labels = next(iter(train_loader))

    print(f"Batch image shape : {images.shape}")
    print(f"Batch label shape : {labels.shape}")
    print(f"Image dtype       : {images.dtype}")
    print(f"Label dtype       : {labels.dtype}")

    print("-" * 60)

    print(f"First batch labels:")
    print(labels)

    print("=" * 60)
    print("Dataloader verification completed successfully.")
    print("=" * 60)


if __name__ == "__main__":
    main()
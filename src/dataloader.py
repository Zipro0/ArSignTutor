"""
PyTorch DataLoaders for the processed ArSignTutor dataset.

Paths, batch size and worker count come from the central config.
"""

import sys
from pathlib import Path

from torch.utils.data import DataLoader
from torchvision.datasets import ImageFolder

_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

import config
from src.preprocessing.transforms import train_transform, eval_transform


def get_dataloaders():
    """Create train / val / test DataLoaders and their datasets."""

    train_dataset = ImageFolder(root=config.TRAIN_DIR, transform=train_transform)
    val_dataset = ImageFolder(root=config.VAL_DIR, transform=eval_transform)
    test_dataset = ImageFolder(root=config.TEST_DIR, transform=eval_transform)

    train_loader = DataLoader(
        train_dataset,
        batch_size=config.BATCH_SIZE,
        shuffle=True,
        num_workers=config.NUM_WORKERS,
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=config.BATCH_SIZE,
        shuffle=False,
        num_workers=config.NUM_WORKERS,
    )

    test_loader = DataLoader(
        test_dataset,
        batch_size=config.BATCH_SIZE,
        shuffle=False,
        num_workers=config.NUM_WORKERS,
    )

    return (
        train_loader, val_loader, test_loader,
        train_dataset, val_dataset, test_dataset,
    )


def get_class_names():
    """Return the (alphabetically ordered) class names from the train split."""
    train_dataset = ImageFolder(root=config.TRAIN_DIR, transform=eval_transform)
    return train_dataset.classes

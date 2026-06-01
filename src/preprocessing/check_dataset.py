"""Inspect the raw dataset: class count and images per class."""

import sys
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[2]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

import config

print("=" * 50)
print("DATASET INSPECTION")
print("=" * 50)

if not config.RAW_DATASET_DIR.exists():
    print(f"Dataset folder does not exist: {config.RAW_DATASET_DIR}")
    raise SystemExit

class_folders = [f for f in config.RAW_DATASET_DIR.iterdir() if f.is_dir()]
print(f"Number of classes: {len(class_folders)}\n")

total_images = 0
for folder in sorted(class_folders):
    image_count = len(list(folder.glob("*")))
    total_images += image_count
    print(f"{folder.name}: {image_count} images")

print(f"\nTotal images: {total_images}")
print("=" * 50)

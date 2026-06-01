"""Report image counts in the processed train / val / test splits."""

import sys
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[2]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

import config


def count_images(folder: Path) -> int:
    if not folder.exists():
        return 0
    return sum(
        len(list(class_folder.glob("*")))
        for class_folder in folder.iterdir()
        if class_folder.is_dir()
    )


print("=" * 60)
print("DATASET SPLIT VERIFICATION")
print("=" * 60)

train_count = count_images(config.TRAIN_DIR)
val_count = count_images(config.VAL_DIR)
test_count = count_images(config.TEST_DIR)

print(f"Train Images     : {train_count}")
print(f"Validation Images: {val_count}")
print(f"Test Images      : {test_count}")
print("-" * 60)
print(f"Total Images     : {train_count + val_count + test_count}")
print("=" * 60)

"""
Split the raw ArASL dataset into train / val / test.

IMPORTANT METHODOLOGICAL NOTE
-----------------------------
The public ArASL_Database_54K_Final dataset does NOT expose a per-signer
identifier in its file names, so this script performs a *image-level* random
split. Because the dataset contains many near-duplicate frames captured from
the same signer/session, an image-level split can leak signer-specific cues
across train and test, which tends to inflate reported test accuracy.

This is documented openly in the README. If a signer-independent split is
required, group images by signer before splitting (e.g. with
sklearn.model_selection.GroupShuffleSplit) once signer labels are available.
"""

import random
import shutil
import sys
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[2]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

import config

# Valid image extensions to copy (ignore stray files).
IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".gif"}


def main():
    config.set_seed(config.RANDOM_SEED)

    print("=" * 60)
    print("ARSIGNTUTOR DATASET SPLITTING")
    print("=" * 60)
    print("NOTE: image-level random split (see README for the leakage caveat).")
    print("-" * 60)

    if not config.RAW_DATASET_DIR.exists():
        print(f"Raw dataset not found: {config.RAW_DATASET_DIR}")
        return

    config.TRAIN_DIR.mkdir(parents=True, exist_ok=True)
    config.VAL_DIR.mkdir(parents=True, exist_ok=True)
    config.TEST_DIR.mkdir(parents=True, exist_ok=True)

    class_folders = sorted(
        f for f in config.RAW_DATASET_DIR.iterdir() if f.is_dir()
    )

    total_train = total_val = total_test = 0

    for class_folder in class_folders:
        class_name = class_folder.name

        image_paths = [
            p for p in class_folder.glob("*")
            if p.suffix.lower() in IMAGE_EXTS
        ]
        random.shuffle(image_paths)

        total_images = len(image_paths)
        train_count = int(total_images * config.TRAIN_RATIO)
        val_count = int(total_images * config.VAL_RATIO)

        train_images = image_paths[:train_count]
        val_images = image_paths[train_count:train_count + val_count]
        test_images = image_paths[train_count + val_count:]

        for split_dir, images in (
            (config.TRAIN_DIR, train_images),
            (config.VAL_DIR, val_images),
            (config.TEST_DIR, test_images),
        ):
            class_dir = split_dir / class_name
            class_dir.mkdir(parents=True, exist_ok=True)
            for image_path in images:
                shutil.copy(image_path, class_dir / image_path.name)

        total_train += len(train_images)
        total_val += len(val_images)
        total_test += len(test_images)

        print(f"{class_name:>8}  train={len(train_images):<5} "
              f"val={len(val_images):<5} test={len(test_images):<5}")

    print("-" * 60)
    print(f"Train Images     : {total_train}")
    print(f"Validation Images: {total_val}")
    print(f"Test Images      : {total_test}")
    print(f"Total Images     : {total_train + total_val + total_test}")
    print("=" * 60)
    print("Dataset splitting completed successfully.")
    print("=" * 60)


if __name__ == "__main__":
    main()

"""Quick sanity check that the training transform produces a valid tensor."""

import sys
from pathlib import Path

from PIL import Image

_ROOT = Path(__file__).resolve().parents[2]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

import config
from src.preprocessing.transforms import train_transform


def main():
    print("=" * 60)
    print("PREPROCESSING VERIFICATION")
    print("=" * 60)

    if not config.TRAIN_DIR.exists():
        print(f"Train directory not found: {config.TRAIN_DIR}")
        return

    class_folders = [f for f in config.TRAIN_DIR.iterdir() if f.is_dir()]
    if not class_folders:
        print("No class folders found.")
        return

    image_path = next(iter(class_folders[0].glob("*")), None)
    if image_path is None:
        print("No images found in the first class folder.")
        return

    image = Image.open(image_path).convert("RGB")
    tensor = train_transform(image)

    print(f"Sample image path     : {image_path}")
    print(f"Original image mode   : {image.mode}")
    print(f"Processed tensor shape: {tensor.shape}")
    print(f"Tensor min value      : {tensor.min():.4f}")
    print(f"Tensor max value      : {tensor.max():.4f}")

    print("=" * 60)
    print("Preprocessing verification completed successfully.")
    print("=" * 60)


if __name__ == "__main__":
    main()

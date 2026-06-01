"""Visualise the training augmentation pipeline on a sample image."""

import sys
from pathlib import Path

import matplotlib.pyplot as plt
from PIL import Image

_ROOT = Path(__file__).resolve().parents[2]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

import config
from src.preprocessing.transforms import train_transform


def unnormalize_tensor(tensor):
    """Reverse normalization so the tensor can be displayed."""
    for channel, m, s in zip(tensor, config.NORMALIZATION_MEAN,
                             config.NORMALIZATION_STD):
        channel.mul_(s).add_(m)
    return tensor.clamp(0, 1)


def main():
    print("=" * 60)
    print("DATA AUGMENTATION VISUALIZATION")
    print("=" * 60)

    if not config.TRAIN_DIR.exists():
        print(f"Dataset directory not found: {config.TRAIN_DIR}")
        return

    class_folders = [f for f in config.TRAIN_DIR.iterdir() if f.is_dir()]
    if not class_folders:
        print("No class folders found in training dataset.")
        return

    first_class = class_folders[0]
    image_path = next(iter(first_class.glob("*")), None)
    if image_path is None:
        print(f"No images found inside class folder: {first_class}")
        return

    print(f"Selected class : {first_class.name}")
    print(f"Sample image   : {image_path}")

    image = Image.open(image_path).convert("RGB")

    config.FIGURES_DIR.mkdir(parents=True, exist_ok=True)

    plt.figure(figsize=(12, 6))
    for index in range(8):
        augmented = unnormalize_tensor(train_transform(image).clone())
        plt.subplot(2, 4, index + 1)
        plt.imshow(augmented.permute(1, 2, 0))
        plt.axis("off")
        plt.title(f"Augmented {index + 1}")
    plt.tight_layout()

    output_path = config.FIGURES_DIR / "augmentation_examples.png"
    plt.savefig(output_path, dpi=300)
    plt.close()

    print(f"Saved augmentation visualization to: {output_path}")
    print("=" * 60)


if __name__ == "__main__":
    main()

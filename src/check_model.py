from pathlib import Path
import sys

import torch


# ============================================================
# Fix Project Path
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


import config
from src.model import ArSignModel


def main():

    print("=" * 60)
    print("MODEL VERIFICATION")
    print("=" * 60)

    # ========================================================
    # Create Model
    # ========================================================

    model = ArSignModel(num_classes=config.NUM_CLASSES)

    # ========================================================
    # Dummy Input
    # ========================================================

    dummy_input = torch.randn(config.BATCH_SIZE, config.CHANNELS, config.IMAGE_SIZE, config.IMAGE_SIZE)

    # ========================================================
    # Forward Pass
    # ========================================================

    outputs = model(dummy_input)

    # ========================================================
    # Print Information
    # ========================================================

    print(model)

    print("-" * 60)

    print(f"Input Shape : {dummy_input.shape}")
    print(f"Output Shape: {outputs.shape}")

    print("-" * 60)

    total_params = sum(
        p.numel() for p in model.parameters()
    )

    trainable_params = sum(
        p.numel()
        for p in model.parameters()
        if p.requires_grad
    )

    print(f"Total Parameters     : {total_params:,}")
    print(f"Trainable Parameters : {trainable_params:,}")

    print("=" * 60)
    print("Model verification completed successfully.")
    print("=" * 60)


if __name__ == "__main__":
    main()
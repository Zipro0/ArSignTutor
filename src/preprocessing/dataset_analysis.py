"""Analyse class distribution of the raw dataset and save a chart + CSV."""

import sys
from pathlib import Path

import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

_ROOT = Path(__file__).resolve().parents[2]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

import config


def main():
    print("=" * 60)
    print("ARSIGNTUTOR DATASET ANALYSIS")
    print("=" * 60)

    if not config.RAW_DATASET_DIR.exists():
        print(f"Dataset path does not exist: {config.RAW_DATASET_DIR}")
        return

    config.FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    config.REPORTS_DIR.mkdir(parents=True, exist_ok=True)

    class_counts = [
        {"class_name": f.name, "image_count": len(list(f.glob("*")))}
        for f in sorted(config.RAW_DATASET_DIR.iterdir()) if f.is_dir()
    ]
    df = pd.DataFrame(class_counts)

    print("\nDataset Summary")
    print("-" * 60)
    print(f"Number of classes: {len(df)}")
    print(f"Total images: {df['image_count'].sum()}")
    print(f"Minimum images in a class: {df['image_count'].min()}")
    print(f"Maximum images in a class: {df['image_count'].max()}")
    print(f"Average images per class: {df['image_count'].mean():.2f}")

    print("\nClass Distribution")
    print("-" * 60)
    print(df)

    csv_path = config.REPORTS_DIR / "dataset_class_distribution.csv"
    df.to_csv(csv_path, index=False)

    plt.figure(figsize=(14, 7))
    sns.barplot(data=df, x="class_name", y="image_count")
    plt.xticks(rotation=45, ha="right")
    plt.title("ArSignTutor Dataset Class Distribution")
    plt.xlabel("Class Name")
    plt.ylabel("Number of Images")
    plt.tight_layout()

    fig_path = config.FIGURES_DIR / "dataset_class_distribution.png"
    plt.savefig(fig_path, dpi=300)
    plt.close()

    print("\nSaved files:")
    print(f"- {csv_path}")
    print(f"- {fig_path}")
    print("=" * 60)


if __name__ == "__main__":
    main()

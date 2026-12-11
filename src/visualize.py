
from pathlib import Path
import random

import matplotlib.pyplot as plt
from PIL import Image


# Dataset and results directories
DATA_DIR = Path("data/raw/seg_train")
RESULTS_DIR = Path("results")

CLASSES = [
    "buildings",
    "forest",
    "glacier",
    "mountain",
    "sea",
    "street",
]

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png"}


# Visualization 1: Display sample images
def show_sample_images():
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    random.seed(42)

    fig, axes = plt.subplots(2, 3, figsize=(12, 8))

    for index, class_name in enumerate(CLASSES):
        class_dir = DATA_DIR / class_name

        images = [
            path for path in class_dir.iterdir()
            if path.suffix.lower() in IMAGE_EXTENSIONS
        ]

        if not images:
            raise ValueError(f"No images found in {class_dir}")

        image_path = random.choice(images)
        image = Image.open(image_path).convert("RGB")

        ax = axes[index // 3, index % 3]
        ax.imshow(image)
        ax.set_title(class_name.capitalize())
        ax.axis("off")

    plt.tight_layout()

    output_path = RESULTS_DIR / "dataset_samples.png"
    plt.savefig(output_path, dpi=150)
    plt.show()
    plt.close(fig)

    print("Sample visualization saved to:", output_path)


# Visualization 2: Display class distribution
def show_class_distribution():
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    class_counts = []

    for class_name in CLASSES:
        class_dir = DATA_DIR / class_name

        if not class_dir.exists():
            raise FileNotFoundError(
                f"Class folder not found: {class_dir}"
            )

        count = sum(
            1 for path in class_dir.iterdir()
            if path.suffix.lower() in IMAGE_EXTENSIONS
        )

        class_counts.append(count)

    fig, ax = plt.subplots(figsize=(10, 6))

    bars = ax.bar(CLASSES, class_counts)

    ax.set_title("Number of Images per Scene Category")
    ax.set_xlabel("Scene Category")
    ax.set_ylabel("Number of Images")

    ax.bar_label(bars, padding=3)
    ax.tick_params(axis="x", rotation=20)

    plt.tight_layout()

    output_path = RESULTS_DIR / "class_distribution.png"
    plt.savefig(output_path, dpi=150)
    plt.show()
    plt.close(fig)

    print("Class distribution saved to:", output_path)


# Run both visualizations
if __name__ == "__main__":
    show_sample_images()
    show_class_distribution()

    print("\nAll visualizations completed successfully!")

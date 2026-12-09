
from pathlib import Path

DATASET_PATH = Path("data/raw/seg_train")

CLASSES = [
    "buildings",
    "forest",
    "glacier",
    "mountain",
    "sea",
    "street"
]


def inspect_dataset():
    print("Dataset Information")
    print("-" * 40)

    total_images = 0

    for class_name in CLASSES:
        class_path = DATASET_PATH / class_name

        if not class_path.exists():
            print(f"{class_name}: Folder not found")
            continue

        images = [
            file for file in class_path.iterdir()
            if file.suffix.lower() in [".jpg", ".jpeg", ".png"]
        ]

        count = len(images)
        total_images += count

        print(f"{class_name}: {count} images")

    print("-" * 40)
    print("Total images:", total_images)


if __name__ == "__main__":
    inspect_dataset()

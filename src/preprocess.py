
from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split


DATA_DIR = Path("data/raw")
TRAIN_DIR = DATA_DIR / "seg_train"
TEST_DIR = DATA_DIR / "seg_test"

CLASSES = [
    "buildings",
    "forest",
    "glacier",
    "mountain",
    "sea",
    "street",
]

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png"}


def collect_images(folder, split_name):
    records = []

    for class_name in CLASSES:
        class_dir = folder / class_name

        if not class_dir.exists():
            raise FileNotFoundError(
                f"Missing class folder: {class_dir}"
            )

        for image_path in sorted(class_dir.iterdir()):
            if image_path.suffix.lower() in IMAGE_EXTENSIONS:
                records.append({
                    "image_path": str(image_path).replace("\\", "/"),
                    "label": class_name,
                    "split": split_name,
                })

    return records


def create_splits():
    train_records = collect_images(TRAIN_DIR, "train")
    test_records = collect_images(TEST_DIR, "test")

    train_df = pd.DataFrame(train_records)

    train_part, val_part = train_test_split(
        train_df,
        test_size=0.20,
        random_state=42,
        stratify=train_df["label"],
    )

    train_part = train_part.copy()
    val_part = val_part.copy()

    train_part["split"] = "train"
    val_part["split"] = "validation"

    final_df = pd.concat(
        [train_part, val_part, pd.DataFrame(test_records)],
        ignore_index=True,
    )

    final_df = final_df.sort_values(
        by=["split", "label", "image_path"]
    )

    output_path = Path("data/dataset_splits.csv")
    final_df.to_csv(output_path, index=False)

    print("Dataset splitting completed!")
    print("-" * 45)

    print(final_df.groupby(["split", "label"]).size())

    print("-" * 45)
    print("Total images:", len(final_df))
    print("CSV saved to:", output_path)


if __name__ == "__main__":
    create_splits()

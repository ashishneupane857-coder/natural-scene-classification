
from pathlib import Path

import pandas as pd
import torch
from PIL import Image
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms


CLASSES = [
    "buildings",
    "forest",
    "glacier",
    "mountain",
    "sea",
    "street",
]

CLASS_TO_IDX = {
    class_name: index
    for index, class_name in enumerate(CLASSES)
}


# Image preprocessing
image_transforms = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    )
])


# Custom dataset
class NaturalSceneDataset(Dataset):

    def __init__(self, csv_file, split, transform=None):
        self.data = pd.read_csv(csv_file)

        self.data = self.data[
            self.data["split"] == split
        ].reset_index(drop=True)

        self.transform = transform

        if self.data.empty:
            raise ValueError(
                f"No images found for split: {split}"
            )

    def __len__(self):
        return len(self.data)

    def __getitem__(self, index):
        image_path = self.data.iloc[index]["image_path"]
        label_name = self.data.iloc[index]["label"]

        image = Image.open(image_path).convert("RGB")

        if self.transform:
            image = self.transform(image)

        label = CLASS_TO_IDX[label_name]

        return image, label


# Create DataLoaders
def create_dataloaders(
    csv_file="data/dataset_splits.csv",
    batch_size=32
):

    train_dataset = NaturalSceneDataset(
        csv_file,
        split="train",
        transform=image_transforms
    )

    val_dataset = NaturalSceneDataset(
        csv_file,
        split="validation",
        transform=image_transforms
    )

    test_dataset = NaturalSceneDataset(
        csv_file,
        split="test",
        transform=image_transforms
    )

    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False
    )

    test_loader = DataLoader(
        test_dataset,
        batch_size=batch_size,
        shuffle=False
    )

    return train_loader, val_loader, test_loader


# Test the DataLoader
if __name__ == "__main__":

    train_loader, val_loader, test_loader = create_dataloaders()

    images, labels = next(iter(train_loader))

    print("Dataset loading successful!")
    print("--------------------------------")
    print("Training images:", len(train_loader.dataset))
    print("Validation images:", len(val_loader.dataset))
    print("Testing images:", len(test_loader.dataset))
    print("--------------------------------")
    print("Image batch shape:", images.shape)
    print("Label batch shape:", labels.shape)
    print("First five labels:", labels[:5].tolist())
    print("Image data type:", images.dtype)

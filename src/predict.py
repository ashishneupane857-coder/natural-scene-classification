
from pathlib import Path
import argparse

import torch
from PIL import Image

from torchvision import transforms

from model_baseline import BaselineCNN
from model_modified import BatchNormCNN, DropoutCNN, CombinedCNN


# Class labels must match the training label order
CLASSES = [
    "buildings",
    "forest",
    "glacier",
    "mountain",
    "sea",
    "street",
]

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

MODELS = {
    "baseline": {
        "class": BaselineCNN,
        "checkpoint": "models/baseline_model.pth",
    },
    "batchnorm": {
        "class": BatchNormCNN,
        "checkpoint": "models/batchnorm_model.pth",
    },
    "dropout": {
        "class": DropoutCNN,
        "checkpoint": "models/dropout_model.pth",
    },
    "combined": {
        "class": CombinedCNN,
        "checkpoint": "models/combined_model.pth",
    },
}


# Use the same preprocessing as training
IMAGE_TRANSFORM = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    )
])


def predict_image(image_path, model_name):

    if model_name not in MODELS:
        raise ValueError(f"Unknown model: {model_name}")

    checkpoint_path = Path(
        MODELS[model_name]["checkpoint"]
    )

    if not checkpoint_path.exists():
        raise FileNotFoundError(
            f"Model checkpoint not found: {checkpoint_path}"
        )

    if not Path(image_path).exists():
        raise FileNotFoundError(
            f"Image not found: {image_path}"
        )

    # Initialize selected architecture
    model_class = MODELS[model_name]["class"]
    model = model_class(num_classes=len(CLASSES)).to(DEVICE)

    # Load trained weights
    state_dict = torch.load(
        checkpoint_path,
        map_location=DEVICE,
        weights_only=True
    )

    model.load_state_dict(state_dict)
    model.eval()

    # Load and preprocess image
    image = Image.open(image_path).convert("RGB")
    image_tensor = IMAGE_TRANSFORM(image).unsqueeze(0).to(DEVICE)

    # Predict
    with torch.no_grad():
        outputs = model(image_tensor)
        probabilities = torch.softmax(outputs, dim=1)

        confidence, predicted_index = torch.max(
            probabilities, dim=1
        )

    predicted_class = CLASSES[predicted_index.item()]
    confidence_value = confidence.item() * 100

    print("\nNatural Scene Classification")
    print("--------------------------------")
    print("Model:", model_name)
    print("Image:", image_path)
    print("Predicted class:", predicted_class)
    print(f"Confidence: {confidence_value:.2f}%")

    print("\nClass probabilities:")

    for index, class_name in enumerate(CLASSES):
        probability = probabilities[0][index].item() * 100
        print(f"{class_name}: {probability:.2f}%")

    return predicted_class, confidence_value



if __name__ == "__main__":

    parser = argparse.ArgumentParser(
        description="Predict the scene category of an image."
    )

    parser.add_argument(
        "--image",
        required=True,
        help="Path to the input image"
    )

    parser.add_argument(
        "--model",
        choices=list(MODELS.keys()),
        default="batchnorm",
        help="CNN architecture to use"
    )

    args = parser.parse_args()

    predict_image(args.image, args.model)

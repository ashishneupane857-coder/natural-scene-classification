
from pathlib import Path
import random

import matplotlib.pyplot as plt
import numpy as np
import torch

from PIL import Image

from dataset import create_dataloaders
from model_modified import BatchNormCNN


# ==========================================================
# Configuration
# ==========================================================

DATA_DIR = Path("data/raw/seg_train")
RESULTS_DIR = Path("results")
MODELS_DIR = Path("models")

CLASSES = [
    "buildings",
    "forest",
    "glacier",
    "mountain",
    "sea",
    "street",
]

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png"}

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

# Same normalization used during dataset preprocessing
MEAN = np.array([0.485, 0.456, 0.406])
STD = np.array([0.229, 0.224, 0.225])


# ==========================================================
# Utility: Convert normalized tensor into an image
# ==========================================================

def denormalize(image_tensor):

    image = (
        image_tensor.detach()
        .cpu()
        .permute(1, 2, 0)
        .numpy()
    )

    image = image * STD + MEAN

    return np.clip(image, 0, 1)


# ==========================================================
# Visualization 1: Sample Images
# ==========================================================

def show_sample_images():

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    random.seed(42)

    fig, axes = plt.subplots(2, 3, figsize=(12, 8))

    for index, class_name in enumerate(CLASSES):

        class_dir = DATA_DIR / class_name

        if not class_dir.exists():
            raise FileNotFoundError(
                f"Class folder not found: {class_dir}"
            )

        images = [
            path for path in class_dir.iterdir()
            if path.suffix.lower() in IMAGE_EXTENSIONS
        ]

        if not images:
            raise ValueError(
                f"No images found in {class_dir}"
            )

        image_path = random.choice(images)

        image = Image.open(image_path).convert("RGB")

        ax = axes[index // 3, index % 3]

        ax.imshow(image)
        ax.set_title(class_name.capitalize())
        ax.axis("off")

    plt.tight_layout()

    output_path = RESULTS_DIR / "dataset_samples.png"

    plt.savefig(output_path, dpi=150)
    plt.close(fig)

    print("Sample visualization saved:", output_path)


# ==========================================================
# Visualization 2: Class Distribution
# ==========================================================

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

    ax.tick_params(
        axis="x",
        rotation=20
    )

    plt.tight_layout()

    output_path = RESULTS_DIR / "class_distribution.png"

    plt.savefig(output_path, dpi=150)
    plt.close(fig)

    print("Class distribution saved:", output_path)


# ==========================================================
# Load Best BatchNorm Model
# ==========================================================

def load_best_model():

    checkpoint_path = (
        MODELS_DIR / "batchnorm_model.pth"
    )

    if not checkpoint_path.exists():
        raise FileNotFoundError(
            f"Model checkpoint not found: {checkpoint_path}"
        )

    model = BatchNormCNN(num_classes=6)

    model.load_state_dict(
        torch.load(
            checkpoint_path,
            map_location=DEVICE,
            weights_only=True
        )
    )

    model = model.to(DEVICE)

    model.eval()

    print("BatchNorm model loaded successfully!")

    return model


# ==========================================================
# Visualization 3: Learned Filters
# ==========================================================

def visualize_learned_filters(model):

    # First convolutional layer
    first_conv = model.features[0]

    weights = first_conv.weight.detach().cpu()

    number_of_filters = min(
        32,
        weights.shape[0]
    )

    fig, axes = plt.subplots(
        4, 8,
        figsize=(12, 7)
    )

    for index in range(number_of_filters):

        filter_image = (
            weights[index]
            .permute(1, 2, 0)
            .numpy()
        )

        minimum = filter_image.min()
        maximum = filter_image.max()

        filter_image = (
            (filter_image - minimum)
            / (maximum - minimum + 1e-8)
        )

        ax = axes[index // 8, index % 8]

        ax.imshow(filter_image)

        ax.set_title(
            f"Filter {index + 1}"
        )

        ax.axis("off")

    plt.suptitle(
        "Learned Filters - First Convolutional Layer"
    )

    plt.tight_layout()

    output_path = (
        RESULTS_DIR / "learned_filters.png"
    )

    plt.savefig(output_path, dpi=150)
    plt.close(fig)

    print("Learned filters saved:", output_path)


# ==========================================================
# Visualization 4: Intermediate Feature Maps
# ==========================================================

def visualize_feature_maps(model):

    _, _, test_loader = create_dataloaders(
        batch_size=32
    )

    images, labels = next(iter(test_loader))

    image = images[0:1].to(DEVICE)

    captured_features = {}

    def hook_function(
        module,
        input_data,
        output_data
    ):

        captured_features["features"] = (
            output_data.detach()
        )

    # Register hook on first convolutional layer
    hook = model.features[0].register_forward_hook(
        hook_function
    )

    with torch.no_grad():
        model(image)

    hook.remove()

    feature_maps = (
        captured_features["features"][0]
        .cpu()
    )

    original_image = denormalize(image[0])

    number_of_maps = min(
        16,
        feature_maps.shape[0]
    )

    fig, axes = plt.subplots(
        3, 6,
        figsize=(14, 8)
    )

    # Flatten axes to avoid indexing errors
    axes = axes.flatten()

    # Display original image
    axes[0].imshow(original_image)

    axes[0].set_title("Original Image")
    axes[0].axis("off")

    # Display feature maps
    for index in range(number_of_maps):

        ax = axes[index + 1]

        ax.imshow(
            feature_maps[index],
            cmap="viridis"
        )

        ax.set_title(
            f"Feature Map {index + 1}"
        )

        ax.axis("off")

    # Hide unused axes
    for index in range(
        number_of_maps + 1,
        len(axes)
    ):

        axes[index].axis("off")

    plt.suptitle(
        "Intermediate Feature Maps - First Convolutional Layer"
    )

    plt.tight_layout()

    output_path = (
        RESULTS_DIR / "feature_maps.png"
    )

    plt.savefig(output_path, dpi=150)
    plt.close(fig)

    print("Feature maps saved:", output_path)
def visualize_feature_maps(model):

    _, _, test_loader = create_dataloaders(batch_size=32)

    images, labels = next(iter(test_loader))
    image = images[0:1].to(DEVICE)

    captured_features = {}

    def hook_function(module, input_data, output_data):
        captured_features["features"] = output_data.detach()

    hook = model.features[0].register_forward_hook(hook_function)

    with torch.no_grad():
        model(image)

    hook.remove()

    feature_maps = captured_features["features"][0].cpu()
    original_image = denormalize(image[0])

    number_of_maps = min(16, feature_maps.shape[0])

    fig, axes = plt.subplots(3, 6, figsize=(14, 8))
    axes = axes.flatten()

    axes[0].imshow(original_image)
    axes[0].set_title("Original Image")
    axes[0].axis("off")

    for index in range(number_of_maps):

        axes[index + 1].imshow(
            feature_maps[index],
            cmap="viridis"
        )

        axes[index + 1].set_title(f"Feature Map {index + 1}")
        axes[index + 1].axis("off")

    for index in range(number_of_maps + 1, len(axes)):
        axes[index].axis("off")

    plt.suptitle("Intermediate Feature Maps - First Convolutional Layer")
    plt.tight_layout()

    output_path = RESULTS_DIR / "feature_maps.png"
    plt.savefig(output_path, dpi=150)
    plt.close(fig)

    print("Feature maps saved:", output_path)



# ==========================================================
# Visualization 5: Misclassified Test Images
# ==========================================================

def visualize_misclassified_examples(model):

    _, _, test_loader = create_dataloaders(
        batch_size=32
    )

    incorrect_images = []
    incorrect_labels = []
    incorrect_predictions = []

    model.eval()

    with torch.no_grad():

        for images, labels in test_loader:

            images = images.to(DEVICE)
            labels = labels.to(DEVICE)

            outputs = model(images)

            predictions = outputs.argmax(dim=1)

            wrong_indices = (
                predictions != labels
            ).nonzero(as_tuple=True)[0]

            for index in wrong_indices:

                incorrect_images.append(
                    images[index].cpu()
                )

                incorrect_labels.append(
                    labels[index].item()
                )

                incorrect_predictions.append(
                    predictions[index].item()
                )

                if len(incorrect_images) >= 12:
                    break

            if len(incorrect_images) >= 12:
                break

    if not incorrect_images:

        print("No incorrect predictions found.")

        return

    count = len(incorrect_images)

    fig, axes = plt.subplots(
        3, 4,
        figsize=(14, 10)
    )

    for index, ax in enumerate(axes.flat):

        if index >= count:

            ax.axis("off")

            continue

        image = denormalize(
            incorrect_images[index]
        )

        true_label = CLASSES[
            incorrect_labels[index]
        ]

        predicted_label = CLASSES[
            incorrect_predictions[index]
        ]

        ax.imshow(image)

        ax.set_title(
            f"True: {true_label}\n"
            f"Predicted: {predicted_label}",
            fontsize=9
        )

        ax.axis("off")

    plt.suptitle(
        "Misclassified Test Images - BatchNorm CNN"
    )

    plt.tight_layout()

    output_path = (
        RESULTS_DIR / "misclassified_examples.png"
    )

    plt.savefig(output_path, dpi=150)
    plt.close(fig)

    print(
        "Misclassified examples saved:",
        output_path
    )

    print(
        "Number of incorrect examples displayed:",
        count
    )


# ==========================================================
# Main Execution
# ==========================================================

if __name__ == "__main__":

    RESULTS_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    print("Generating dataset visualizations...")

    show_sample_images()

    show_class_distribution()

    print("\nLoading trained BatchNorm model...")

    model = load_best_model()

    print("\nGenerating CNN visualizations...")

    visualize_learned_filters(model)

    visualize_feature_maps(model)

    visualize_misclassified_examples(model)

    print("\nAll visualizations completed successfully!")

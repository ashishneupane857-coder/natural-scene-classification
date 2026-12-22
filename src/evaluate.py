
from pathlib import Path

import torch
import torch.nn as nn
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    classification_report
)

from dataset import create_dataloaders
from model_baseline import BaselineCNN
from model_modified import BatchNormCNN, DropoutCNN, CombinedCNN


# Configuration
BATCH_SIZE = 32
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

MODELS_DIR = Path("models")
RESULTS_DIR = Path("results")

RESULTS_DIR.mkdir(parents=True, exist_ok=True)

CLASS_NAMES = [
    "buildings",
    "forest",
    "glacier",
    "mountain",
    "sea",
    "street"
]


def evaluate_model(model, test_loader, model_name):

    model.eval()

    criterion = nn.CrossEntropyLoss()

    all_predictions = []
    all_labels = []

    total_loss = 0.0
    total_images = 0

    with torch.no_grad():

        for images, labels in test_loader:

            images = images.to(DEVICE)
            labels = labels.to(DEVICE)

            outputs = model(images)

            loss = criterion(outputs, labels)

            total_loss += loss.item() * images.size(0)
            total_images += images.size(0)

            predictions = outputs.argmax(dim=1)

            all_predictions.extend(
                predictions.cpu().numpy()
            )

            all_labels.extend(
                labels.cpu().numpy()
            )

    test_loss = total_loss / total_images

    test_accuracy = accuracy_score(
        all_labels,
        all_predictions
    )

    print("\n" + "=" * 50)
    print(model_name)
    print("=" * 50)

    print(f"Test Loss: {test_loss:.4f}")
    print(f"Test Accuracy: {test_accuracy * 100:.2f}%")

    print("\nClassification Report:")

    report = classification_report(
        all_labels,
        all_predictions,
        labels=list(range(len(CLASS_NAMES))),
        target_names=CLASS_NAMES,
        zero_division=0
    )

    print(report)

    cm = confusion_matrix(
        all_labels,
        all_predictions,
        labels=list(range(len(CLASS_NAMES)))
    )

    return {
        "name": model_name,
        "loss": test_loss,
        "accuracy": test_accuracy,
        "predictions": all_predictions,
        "labels": all_labels,
        "confusion_matrix": cm,
        "report": report
    }


def main():

    print("Loading test dataset...")

    _, _, test_loader = create_dataloaders(
        batch_size=BATCH_SIZE
    )

    models = {
        "Baseline CNN": (
            BaselineCNN(num_classes=6),
            MODELS_DIR / "baseline_model.pth"
        ),

        "BatchNorm CNN": (
            BatchNormCNN(num_classes=6),
            MODELS_DIR / "batchnorm_model.pth"
        ),

        "Dropout CNN": (
            DropoutCNN(num_classes=6),
            MODELS_DIR / "dropout_model.pth"
        ),

        "Combined CNN": (
            CombinedCNN(num_classes=6),
            MODELS_DIR / "combined_model.pth"
        )
    }

    results = []

    for model_name, (model, checkpoint_path) in models.items():

        if not checkpoint_path.exists():
            raise FileNotFoundError(
                f"Checkpoint not found: {checkpoint_path}"
            )

        model.load_state_dict(
            torch.load(
                checkpoint_path,
                map_location=DEVICE,
                weights_only=True
            )
        )

        model = model.to(DEVICE)

        result = evaluate_model(
            model,
            test_loader,
            model_name
        )

        results.append(result)

    # Save comparison results
    comparison_path = RESULTS_DIR / "experiments.csv"

    with open(comparison_path, "w", newline="") as file:

        import csv

        writer = csv.writer(file)

        writer.writerow([
            "Model",
            "Test Loss",
            "Test Accuracy"
        ])

        for result in results:

            writer.writerow([
                result["name"],
                result["loss"],
                result["accuracy"]
            ])

    # Save classification reports
    report_path = RESULTS_DIR / "classification_reports.txt"

    with open(report_path, "w") as file:

        for result in results:

            file.write("=" * 50 + "\n")
            file.write(result["name"] + "\n")
            file.write("=" * 50 + "\n")

            file.write(
                f"Test Accuracy: {result['accuracy'] * 100:.2f}%\n\n"
            )

            file.write(result["report"] + "\n\n")

    # Plot confusion matrices
    fig, axes = plt.subplots(2, 2, figsize=(15, 12))

    for index, result in enumerate(results):

        ax = axes[index // 2, index % 2]

        sns.heatmap(
            result["confusion_matrix"],
            annot=True,
            fmt="d",
            cmap="Blues",
            xticklabels=CLASS_NAMES,
            yticklabels=CLASS_NAMES,
            ax=ax
        )

        ax.set_title(result["name"])
        ax.set_xlabel("Predicted Label")
        ax.set_ylabel("True Label")

    plt.tight_layout()

    plt.savefig(
        RESULTS_DIR / "confusion_matrices.png",
        dpi=150
    )

    plt.close(fig)

    # Plot test accuracy comparison
    names = [result["name"] for result in results]

    accuracies = [
        result["accuracy"] * 100
        for result in results
    ]

    plt.figure(figsize=(10, 6))

    bars = plt.bar(names, accuracies)

    plt.title("Test Accuracy Comparison")
    plt.xlabel("CNN Model")
    plt.ylabel("Test Accuracy (%)")
    plt.ylim(0, 100)
    plt.xticks(rotation=15)

    for bar, accuracy in zip(bars, accuracies):

        plt.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + 0.5,
            f"{accuracy:.2f}%",
            ha="center"
        )

    plt.tight_layout()

    plt.savefig(
        RESULTS_DIR / "test_accuracy_comparison.png",
        dpi=150
    )

    plt.close()

    print("\nEvaluation completed successfully!")
    print("Comparison saved to:", comparison_path)
    print("Reports saved to:", report_path)
    print("Confusion matrices saved.")
    print("Test accuracy comparison saved.")


if __name__ == "__main__":
    main()

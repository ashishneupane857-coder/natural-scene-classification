
import torch
import torch.nn as nn


class BaselineCNN(nn.Module):

    def __init__(self, num_classes=6):
        super(BaselineCNN, self).__init__()

        # Convolutional feature extraction
        self.features = nn.Sequential(

            # Block 1
            nn.Conv2d(3, 32, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=2, stride=2),

            # Block 2
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=2, stride=2),

            # Block 3
            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=2, stride=2),

            # Adaptive Average Pooling
nn.AdaptiveAvgPool2d((4, 4)),
        )

        # Classification layers
        self.classifier = nn.Sequential(
           nn.Flatten(),
nn.Linear(128 * 4 * 4, 256),
nn.ReLU(),
nn.Linear(256, num_classes)
        )

    def forward(self, x):
        x = self.features(x)
        x = self.classifier(x)
        return x


# Test the model
if __name__ == "__main__":

    model = BaselineCNN(num_classes=6)

    sample_input = torch.randn(4, 3, 224, 224)

    output = model(sample_input)

    print("Baseline CNN created successfully!")
    print("--------------------------------")
    print("Input shape:", sample_input.shape)
    print("Output shape:", output.shape)

    total_parameters = sum(
        parameter.numel()
        for parameter in model.parameters()
    )

    print("Total parameters:", total_parameters)

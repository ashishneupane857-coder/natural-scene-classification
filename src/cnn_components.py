
import torch.nn as nn


def convolution_block(
    in_channels,
    out_channels,
    use_batchnorm=False
):
    """
    Creates a reusable CNN convolution block.

    Components:
    - Convolution
    - Optional Batch Normalization
    - ReLU activation
    - Max Pooling
    """

    layers = [
        nn.Conv2d(
            in_channels,
            out_channels,
            kernel_size=3,
            padding=1
        )
    ]

    if use_batchnorm:
        layers.append(nn.BatchNorm2d(out_channels))

    layers.extend([
        nn.ReLU(),
        nn.MaxPool2d(kernel_size=2, stride=2)
    ])

    return layers


def classifier_block(
    input_features=128 * 4 * 4,
    hidden_features=256,
    num_classes=6,
    dropout_probability=0.0
):
    """
    Creates the fully connected classification block.

    Components:
    - Flatten
    - Fully connected layer
    - ReLU activation
    - Optional Dropout
    - Output layer
    """

    layers = [
        nn.Flatten(),
        nn.Linear(input_features, hidden_features),
        nn.ReLU()
    ]

    if dropout_probability > 0:
        layers.append(
            nn.Dropout(p=dropout_probability)
        )

    layers.append(
        nn.Linear(hidden_features, num_classes)
    )

    return nn.Sequential(*layers)

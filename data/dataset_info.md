
# Dataset Information

## Dataset
Intel Image Classification Dataset

## Source
https://www.kaggle.com/datasets/puneet6060/intel-image-classification

## Classes and Image Counts

| Class | Number of Images |
|---|---:|
| Buildings | 2191 |
| Forest | 2271 |
| Glacier | 2404 |
| Mountain | 2512 |
| Sea | 2274 |
| Street | 2382 |
| **Total** | **14034** |

## Dataset Organization
- Training images: data/raw/seg_train
- Testing images: data/raw/seg_test
- Six scene categories are included.

## Preprocessing
- Images are organized into six scene categories.
- Training and validation images are split using stratified sampling.
- Random state: 42.
- Validation ratio: 20%.

## Train / Validation / Test Split

| Split | Images |
|---|---:|
| Training | 11227 |
| Validation | 2807 |
| Testing | 3000 |
| **Total** | **17034** |

- Training and validation images are created from seg_train.
- Testing uses the separate seg_test dataset.
- Split information is stored in data/dataset_splits.csv.

## Dataset Visualization

Two visualizations were created to explore the dataset:

1. **Sample Images:** Displays one sample image from each of the six scene categories in a 2 × 3 grid.
2. **Class Distribution:** A bar chart showing the number of images in each category.

### Class Distribution Observations
- Mountain has the highest number of images (2512).
- Buildings has the lowest number of images (2191).
- The six categories have relatively similar image counts.
- No severe class imbalance was observed.

### Visualization Files
- results/dataset_samples.png
- results/class_distribution.png

## Tools and Libraries
- Python
- Matplotlib
- Pillow
- Pandas
- Scikit-learn

## CNN Experiments
To be completed.


## PyTorch Dataset and DataLoader

A custom PyTorch Dataset class was implemented to load natural scene images and their corresponding labels.

### Image Preprocessing
- Resize images to 224 × 224 pixels.
- Convert images to RGB.
- Convert images into PyTorch tensors.
- Normalize using mean [0.485, 0.456, 0.406] and standard deviation [0.229, 0.224, 0.225].

### Class Labels
| Label | Category |
|---:|---|
| 0 | Buildings |
| 1 | Forest |
| 2 | Glacier |
| 3 | Mountain |
| 4 | Sea |
| 5 | Street |

### DataLoader Configuration
- Batch size: 32
- Training DataLoader: Shuffle enabled.
- Validation DataLoader: Shuffle disabled.
- Testing DataLoader: Shuffle disabled.

### Verification
- Training images: 11,227
- Validation images: 2,807
- Testing images: 3,000
- Image batch shape: [32, 3, 224, 224]
- Label batch shape: [32]

The DataLoader was successfully tested.


## Baseline CNN Architecture

A custom Convolutional Neural Network (CNN) was implemented using PyTorch.

### Architecture
1. Convolutional Block 1: 3 input channels, 32 output channels, ReLU and Max Pooling.
2. Convolutional Block 2: 32 input channels, 64 output channels, ReLU and Max Pooling.
3. Convolutional Block 3: 64 input channels, 128 output channels, ReLU and Max Pooling.
4. Flatten layer.
5. Fully connected layer with 256 neurons and ReLU.
6. Output layer with 6 neurons.

### Model Configuration
- Input image size: 224 × 224
- Number of output classes: 6
- Total parameters: 25,785,158
- Framework: PyTorch

### Architecture Verification
- Test input shape: [4, 3, 224, 224]
- Model output shape: [4, 6]
- Model forward pass completed successfully.


## Baseline CNN Training Results

### Training Configuration
- Optimizer: Adam
- Loss function: CrossEntropyLoss
- Learning rate: 0.001
- Batch size: 32
- Epochs: 5
- Device: CPU

### Training Results

| Epoch | Training Accuracy | Validation Accuracy |
|---|---:|---:|
| 1 | 62.14% | 70.15% |
| 2 | 75.16% | 77.88% |
| 3 | 80.26% | 79.73% |
| 4 | 82.83% | 83.08% |
| 5 | 84.76% | 82.04% |

### Best Result
- Best validation accuracy: 83.08%.
- Best epoch: 4.
- Best model checkpoint: models/baseline_model.pth.
- Training curves: results/training_curves.png.

### Observations
- Training accuracy increased throughout the five epochs.
- Validation accuracy reached its highest value in epoch 4.
- A small validation accuracy decrease occurred in epoch 5.
- The best validation checkpoint was saved for later evaluation.


## Batch Normalization Experiment

### Configuration
- Architecture: BatchNormCNN
- Optimizer: Adam
- Learning rate: 0.001
- Batch size: 32
- Epochs: 5
- Random seed: 42
- Device: CPU
- Loss function: CrossEntropyLoss

### Final Training Results
- Training loss: 0.4501
- Training accuracy: 83.63%
- Validation loss: 0.4660
- Validation accuracy: 83.93%
- Best validation accuracy: 83.93%

### Comparison with Baseline
- Baseline validation accuracy: 83.08%
- BatchNorm validation accuracy: 83.93%
- Difference: +0.85 percentage points.

### Output Files
- models/batchnorm_model.pth
- results/batchnorm_training_curves.png
- results/batchnorm_history.csv





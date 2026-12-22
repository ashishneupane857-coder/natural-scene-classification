# Natural Scene Classification Using Custom CNNs

A deep learning project that implements and compares four custom Convolutional Neural Network (CNN) architectures for classifying natural scene images into six categories.

## 1. Project Overview

The objective of this project is to understand how CNN architecture components affect image classification performance.

Four CNN architectures were implemented:

1. Baseline CNN
2. CNN with Batch Normalization
3. CNN with Dropout
4. CNN with Batch Normalization and Dropout

The experiments investigate the individual and combined effects of Batch Normalization and Dropout on classification performance.

## 2. Dataset

**Dataset:** Intel Image Classification  
**Source:** [Kaggle – Intel Image Classification](https://www.kaggle.com/datasets/puneet6060/intel-image-classification)

The dataset contains six natural scene categories:

- Buildings
- Forest
- Glacier
- Mountain
- Sea
- Street

### Dataset Split

The original training dataset was divided into training and validation subsets using an approximately 80:20 split. The separate test dataset was reserved for final evaluation.

| Dataset | Number of images |
|---|---:|
| Training | 11,227 |
| Validation | 2,807 |
| Testing | 3,000 |
| **Total** | **17,034** |

## 3. Image Preprocessing

The following preprocessing operations were applied:

- Resize images to 224 × 224 pixels.
- Convert images to RGB.
- Convert images into PyTorch tensors.
- Normalize using ImageNet mean and standard deviation.

Normalization parameters:

- Mean: [0.485, 0.456, 0.406]
- Standard deviation: [0.229, 0.224, 0.225]

## 4. CNN Architectures

### Baseline CNN

The baseline architecture uses three convolutional blocks. Each block contains a convolutional layer, ReLU activation, and max pooling.

The extracted features are passed to fully connected layers for six-class classification.

### BatchNorm CNN

This model adds Batch Normalization after convolutional layers to normalize intermediate activations and potentially improve training stability.

### Dropout CNN

This model introduces Dropout in the classifier to reduce over-reliance on individual neurons and help control overfitting.

### Combined CNN

This model combines Batch Normalization and Dropout to investigate whether using both techniques improves classification performance.

## 5. Training Configuration

| Parameter | Value |
|---|---|
| Framework | PyTorch |
| Optimizer | Adam |
| Loss function | Cross Entropy Loss |
| Learning rate | 0.001 |
| Batch size | 32 |
| Training epochs | 5 |
| Random seed | 42 |
| Input image size | 224 × 224 |
| Number of classes | 6 |

The four architectures were trained using the same general training configuration.

## 6. Experimental Results

All four models were evaluated using the same held-out test dataset containing 3,000 images.

| Model | Test Loss | Test Accuracy |
|---|---:|---:|
| Baseline CNN | 0.4797 | 83.77% |
| BatchNorm CNN | 0.4478 | **84.50%** |
| Dropout CNN | 0.5033 | 82.50% |
| Combined CNN | 0.5021 | 82.33% |

### Results Analysis

The BatchNorm CNN achieved the highest test accuracy of 84.50% and the lowest test loss of 0.4478.

Compared with the baseline model, Batch Normalization improved test accuracy by approximately 0.73 percentage points.

Dropout alone and the combined BatchNorm and Dropout model achieved lower test accuracy than the baseline.

These results suggest that Batch Normalization was beneficial under the experimental configuration used in this project. However, combining Batch Normalization and Dropout did not produce an additional improvement.

The results are specific to the selected architecture, training duration, and hyperparameters. Further experiments with different configurations could provide additional insights.

## 7. Visualizations and Analysis

The project generates the following visualizations:

| File | Description |
|---|---|
| dataset_samples.png | Sample images from the six categories |
| class_distribution.png | Number of images per category |
| training_curves.png | Baseline training and validation curves |
| batchnorm_training_curves.png | BatchNorm training curves |
| dropout_training_curves.png | Dropout training curves |
| combined_training_curves.png | Combined model training curves |
| test_accuracy_comparison.png | Test accuracy comparison |
| confusion_matrices.png | Model confusion matrices |
| learned_filters.png | Learned filters from the first convolutional layer |
| feature_maps.png | Intermediate CNN feature maps |
| misclassified_examples.png | Incorrectly classified test images |

### Learned Filters

The first convolutional layer learns different combinations of local color and visual patterns from RGB images.

### Intermediate Feature Maps

The feature maps demonstrate how the first convolutional layer responds to different regions and structures in an input image.

### Misclassified Examples

The BatchNorm model's error visualization displays up to 12 incorrectly classified test images.

Some buildings were predicted as street, sea, or mountain. This may happen because certain images contain overlapping visual characteristics.

## 8. Prediction on a New Image

The prediction module supports classifying an individual image using any of the four trained models.

A new image was tested using all four architectures. All models predicted the image as **Forest**.

| Model | Predicted class | Confidence |
|---|---|---:|
| Baseline CNN | Forest | 99.75% |
| BatchNorm CNN | Forest | 99.96% |
| Dropout CNN | Forest | 99.33% |
| Combined CNN | Forest | 99.83% |

These confidence values represent the models' softmax outputs for this particular image. They do not independently establish that the prediction is correct.

## 9. Project Structure

```text
natural-scene-classification/
│
├── README.md
├── requirements.txt
│
├── src/
│   ├── dataset.py
│   ├── preprocess.py
│   ├── cnn_components.py
│   ├── model_baseline.py
│   ├── model_modified.py
│   ├── train.py
│   ├── evaluate.py
│   ├── predict.py
│   └── visualize.py
│
├── notebooks/
│
├── data/
│   ├── dataset_info.md
│   └── dataset_splits.csv
│
├── models/
│
└── results/
    ├── dataset_samples.png
    ├── class_distribution.png
    ├── training_curves.png
    ├── batchnorm_training_curves.png
    ├── dropout_training_curves.png
    ├── combined_training_curves.png
    ├── confusion_matrices.png
    ├── test_accuracy_comparison.png
    ├── learned_filters.png
    ├── feature_maps.png
    └── misclassified_examples.png
```

## 10. Installation and Execution

### Clone the repository

```bash
git clone https://github.com/YOUR_USERNAME/natural-scene-classification.git
cd natural-scene-classification
```

### Create a virtual environment

```bash
python -m venv .venv
```

Activate it on Windows:

```powershell
.\.venv\Scripts\Activate.ps1
```

### Install dependencies

```bash
pip install -r requirements.txt
```

### Prepare the dataset

Download the Intel Image Classification dataset from Kaggle and organize the images according to the paths expected by the dataset-loading code.

### Train a model

```powershell
py src/train.py
```

The training script uses the architecture configured in the training code. Configure the desired model before training.

### Evaluate the trained models

```powershell
py src/evaluate.py
```

### Generate visualizations

```powershell
py src/visualize.py
```

### Predict a new image

Example using the BatchNorm model:

```powershell
py src/predict.py --image "data/new_scene_images/test.jpg.jpg" --model batchnorm
```

Other supported model choices:

- baseline
- dropout
- combined

## 11. Conclusion

This project demonstrates the implementation and comparison of four custom CNN architectures for six-class natural scene classification.

The BatchNorm CNN achieved the best test accuracy of 84.50%, outperforming the baseline model.

The experiments also demonstrate that adding regularization techniques does not automatically improve model performance. Their effectiveness depends on the architecture and training configuration.

Through model implementation, training, evaluation, prediction, and visualization, this project provides practical insight into CNN feature extraction and the effects of Batch Normalization and Dropout.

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

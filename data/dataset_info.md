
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
- Training images are stored in data/raw/seg_train.
- Six scene categories are included.


## Preprocessing
- Images are organized into six scene categories.
- Training and validation images are split using stratified sampling.
- Random state: 42.
- Validation ratio: 20%.

## Train / Validation / Test Split

| Split | Images |
|---|---:|
| Training | 11,227 |
| Validation | 2,807 |
| Testing | 3,000 |
| Total | 17,034 |

- Training and validation are created from seg_train.
- Testing uses the separate seg_test dataset.
- Split information is stored in data/dataset_splits.csv.

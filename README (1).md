# StyleVision - Model A

Fashion-MNIST: CNN and Transfer Learning Comparison

## Student

Youmna Hawaj - 22040301162

## Dataset

Fashion-MNIST loaded using torchvision.

- 54,000 training images
- 6,000 validation images
- 10,000 test images
- 10 classes

## Models

- Majority Class Baseline
- MLP Baseline
- CNN From Scratch

## Experiments

- 25% and 100% training data for CNN
- Seeds: 42, 123, 2026
- Learning rate tuning
- Early stopping
- Checkpoint saving and resuming

The MLP baseline uses original 28x28 grayscale images.
CNN uses 96x96 images with three replicated grayscale channels.

## Environment

Python and Jupyter Notebook

## Evaluation

- Accuracy
- Macro Precision
- Macro Recall
- Macro F1
- Mean and Standard Deviation
- Confusion Matrix
- Error Analysis

## Installation

Install the required libraries from requirements.txt.
Use the PyTorch CPU package source when needed.

## Run

Open StyleVision_Model_A.ipynb using Jupyter Notebook.

The dataset is downloaded automatically through torchvision.

Use dataset_indices.npz to reproduce the shared data split.

The final test set must only be used after all model
configurations are fixed.
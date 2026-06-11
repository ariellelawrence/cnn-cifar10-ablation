# CNN Ablation Study on CIFAR-10: Hyperparameter & Architecture Exploration

Systematic ablation study on a convolutional neural network (CNN) trained on the [CIFAR-10 dataset](https://www.cs.toronto.edu/~kriz/cifar.html), which contains 60,000 32×32 RGB images across 10 classes.

## Overview

Each experiment modifies one hyperparameter or architectural choice at a time relative to a fixed base model, isolating the effect of each change on training and validation accuracy across seven dimensions:

1. Data augmentation strategies
2. CNN filter configurations
3. Pooling layer types
4. Regularization (Dropout, L2)
5. Optimizer and learning rate
6. Training parameters (epochs, batch size)
7. Training curves and sample predictions

## Key Findings

| Experiment | Best Configuration | Val Accuracy |
|---|---|---|
| Training Parameters | 10 epochs | **60.50%** |
| Optimizer | RMSprop | 52.42% |
| Regularization | Dropout 0.4/0.3 | 52.84% |
| Data Augmentation | RandomContrast | 48.52% |
| Pooling | AveragePooling2D | 47.34% |
| Filter Configuration | 128, 128, 128 | 48.68% |
| Base Model | — | 46.28% |

Increasing epochs from 2 to 10 produced the largest single improvement (+14 points). RMSprop outperformed Adam, and lighter dropout (0.4/0.3) beat the base configuration. Removing data augmentation entirely caused a 20-point train/val gap, confirming its role as a key regularizer for image tasks.

## Tech Stack

Python · TensorFlow/Keras · matplotlib · NumPy

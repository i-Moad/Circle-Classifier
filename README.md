# Circle Classifier

A binary classification neural network built from scratch using **Python and NumPy**. The project trains a neural network to classify 2D points as either inside or outside a circle.

The goal of this project is to understand how neural networks work internally by implementing the core algorithms without relying on machine-learning frameworks.

## Table of Contents

- [Overview](#overview)
- [Neural Network Architecture](#neural-network-architecture)
  - [Implemented Components](#implemented-components)
- [Getting Started](#getting-started)
  - [Prerequisites](#prerequisites)
  - [Installation](#installation)
  - [Running the Project](#running-the-project)
- [Dataset](#dataset)
  - [Dataset Configuration](#dataset-configuration)
  - [Dataset Split](#dataset-split)
- [Training Configuration](#training-configuration)
  - [Network Configuration](#network-configuration)
  - [Training Experiments](#training-experiments)
- [Evaluation Results](#evaluation-results)
  - [Training Duration](#training-duration)
  - [Observations](#observations)
- [Model Persistence](#model-persistence)
- [Technologies](#technologies)
- [Learning Objectives](#learning-objectives)

## Overview

The neural network receives two input values (`x` and `y`) representing a point on a 2D plane and predicts whether that point is inside or outside a circle with a configurable radius.

The classification rule is:

\[
x^2 + y^2 > r^2
\]

- `0` — Inside or on the circle.
- `1` — Outside the circle.

## Neural Network Architecture

The network uses a fully connected architecture with one hidden layer.

![Circle Classifier Neural Network Architecture](assets/neural_network_architecture.png)

| Layer | Neurons | Activation |
|---|---:|---|
| Input | 2 | None |
| Hidden | 8 | ReLU |
| Output | 1 | Sigmoid |

**Architecture:** `2 → 8 → 1`

### Implemented Components

- Forward propagation
- Backpropagation
- Gradient descent
- ReLU activation function
- Sigmoid activation function
- Binary cross-entropy loss
- Training and validation
- Model testing and accuracy calculation
- Model saving and loading using NumPy

## Getting Started

Follow these steps to install and run the project locally.

### Prerequisites

- Python
- pip

### Installation

```bash
git clone https://github.com/i-moad/circle-classifier.git
```
```bash
cd circle-classifier
```
```bash
py -m venv .venv
```
```bash
.venv\Scripts\activate
```
```bash
pip install -r requirements.txt
```

### Running the Project

Generate the datasets:

```bash
python src/data_generator/generate.py
```

Run the neural network:

```bash
python main.py
```

## Dataset

The dataset is synthetically generated using NumPy.

Each sample contains:

| Feature | Description |
|---|---|
| `x` | X-coordinate |
| `y` | Y-coordinate |
| `is_outside` | Binary classification label |

### Dataset Configuration

- Total samples: 10,000
- Coordinate range: `[-1, 1]`
- Circle radius: `0.5`
- Random seed: `96`

### Dataset Split

| Dataset | Percentage | Samples |
|---|---:|---:|
| Training | 70% | 7,000 |
| Validation | 15% | 1,500 |
| Testing | 15% | 1,500 |

The datasets are shuffled and split into three separate CSV files.

## Training Configuration

### Network Configuration

| Parameter | Value |
|---|---:|
| Input neurons | 2 |
| Hidden neurons | 8 |
| Output neurons | 1 |
| Hidden activation | ReLU |
| Output activation | Sigmoid |
| Loss function | Binary Cross-Entropy |
| Optimization algorithm | Gradient Descent |

### Training Experiments

The network was trained using different epoch counts to evaluate its learning progression.

| Parameter | Value |
|---|---|
| Epochs | 10,000 / 30,000 / 100,000 / 1,000,000 |
| Learning rate | 0.01 |
| Batch strategy | Full-batch gradient descent |
| Random seed | 96 |

## Evaluation Results

The following table shows the results from all four training experiments.

| Epochs | Training Loss | Validation Loss | Testing Loss | Accuracy |
|---:|---:|---:|---:|---:|
| 10,000 | 0.164621 | 0.159244 | 0.164103 | 94.67% |
| 30,000 | 0.077446 | 0.075815 | 0.080139 | 98.33% |
| 100,000 | 0.038185 | 0.040295 | 0.043265 | 98.80% |
| 1,000,000 | 0.013219 | 0.016887 | 0.018557 | **99.07%** |

### Training Duration

| Epochs | Duration |
|---:|---:|
| 10,000 | 33 seconds |
| 30,000 | 1 minute, 34 seconds |
| 100,000 | 4 minutes, 35 seconds |
| 1,000,000 | 40 minutes, 13 seconds |

### Observations

- Testing accuracy improved from **94.67% to 99.07%** across the experiments.
- Training, validation, and testing losses decreased as training progressed.
- Validation and testing losses remained relatively close to training loss.
- Increasing the number of epochs produced progressively smaller accuracy improvements.

These experiments demonstrate the learning progression of the neural network as the number of training epochs increases.

*All experiments used the same reported dataset configuration and network architecture.*

## Model Persistence

After training, the network's learned parameters are saved using NumPy's `.npz` format.

The saved file contains:

- First-layer weights
- First-layer biases
- Second-layer weights
- Second-layer biases

This allows the trained model to be loaded later and used for predictions without repeating the training process.

## Technologies

- **Python** — Programming language
- **NumPy** — Numerical computations and matrix operations
- **Pandas** — Dataset generation and CSV management

## Learning Objectives

This project explores the fundamentals of neural networks:

1. Understanding forward propagation and activation functions.
2. Deriving and implementing backpropagation.
3. Understanding gradients and gradient descent.
4. Implementing binary cross-entropy.
5. Training and evaluating a neural network.
6. Saving trained model parameters.

---

**Built from scratch with Python and NumPy.**

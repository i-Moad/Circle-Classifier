import numpy as np


def relu(
    scores: np.ndarray
  ) -> np.ndarray:
  return np.maximum(0, scores)


def relu_derivative(
    scores: np.ndarray
) -> np.ndarray:
  return (scores > 0).astype(float)


def sigmoid(
    scores: np.ndarray
  ) -> np.ndarray:
  return 1 / (1 + np.exp(-scores))



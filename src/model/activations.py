import numpy as np


def relu(
    scores: np.ndarray
  ) -> np.ndarray:
  return np.maximum(0, scores)


def sigmoid(
    scores: np.ndarray
  ) -> np.ndarray:
  return 1 / (1 + np.exp(-scores))



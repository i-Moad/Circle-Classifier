import numpy as np


def binary_cross_entropy(
    output_activations: np.ndarray,
    correct_answers: np.ndarray
) -> float:
  epsilon = 1e-7

  output_activations = np.clip(
    output_activations,
    epsilon,
    1 - epsilon
  )

  loss: np.ndarray = -(
    correct_answers * np.log(output_activations)
    + (1 - correct_answers) * np.log(1 - output_activations)
  )
  return np.mean(loss)
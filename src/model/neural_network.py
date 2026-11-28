import numpy as np

from src.model.activations import relu, sigmoid

SEED = 96

class NeuralNetwork:
  def __init__(
      self,
      input_size: int,
      hidden_size: int,
      output_size: int
  ) -> None:
    rng = np.random.default_rng(seed=SEED)
    
    self.weights_1: np.ndarray = rng.standard_normal(size=(hidden_size, input_size)) * np.sqrt(2 / input_size)
    self.biases_1: np.ndarray = np.zeros(shape=(1, hidden_size))

    self.weights_2: np.ndarray = rng.standard_normal(size=(output_size, hidden_size))
    self.biases_2: np.ndarray = np.zeros(shape=(1, output_size))


  def forward_propagation(
      self,
      inputs: np.ndarray
  ) -> np.ndarray:
    hidden_scores: np.ndarray = inputs @ self.weights_1.T + self.biases_1
    hidden_activations = relu(scores=hidden_scores)

    output_scores: np.ndarray = hidden_activations @ self.weights_2.T + self.biases_2
    output_activations: np.ndarray = sigmoid(scores=output_scores)

    return output_activations
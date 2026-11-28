import numpy as np

from src.model.activations import relu, relu_derivative, sigmoid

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


  def forwardpropagation(
      self,
      inputs: np.ndarray
  ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    hidden_scores: np.ndarray = inputs @ self.weights_1.T + self.biases_1
    hidden_activations = relu(scores=hidden_scores)

    output_scores: np.ndarray = hidden_activations @ self.weights_2.T + self.biases_2
    output_activations: np.ndarray = sigmoid(scores=output_scores)

    return hidden_scores, hidden_activations, output_activations


  def backpropagation(
      self,
      inputs: np.ndarray,
      hidden_scores: np.ndarray,
      hidden_activations: np.ndarray,
      output_activations: np.ndarray,
      correct_answers: np.ndarray
  ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    batch_size = len(correct_answers)
    
    batch_biases_gradients_1: np.ndarray = output_activations - correct_answers
    batch_weights_gradients_1: np.ndarray = batch_biases_gradients_1.T @ hidden_activations

    biases_gradient_1 = np.mean(batch_biases_gradients_1, axis=0, keepdims=True)
    weights_gradient_1 = batch_weights_gradients_1 / batch_size

    batch_biases_gradients_2: np.ndarray = (
      (output_activations - correct_answers)
      * self.weights_2
      * relu_derivative(scores=hidden_scores)
    )
    batch_weights_gradients_2: np.ndarray = batch_biases_gradients_2.T @ inputs

    biases_gradient_2 = np.mean(batch_biases_gradients_2, axis=0, keepdims=True)
    weights_gradient_2 = batch_weights_gradients_2 / batch_size

    return weights_gradient_1, biases_gradient_1, weights_gradient_2, biases_gradient_2


  def gradient_descent(
      self,
      weights_gradient_1: np.ndarray,
      biases_gradient_1: np.ndarray,
      weights_gradient_2: np.ndarray,
      biases_gradient_2: np.ndarray,
      learning_rate: float = 0.01
  ) -> None:
    self.weights_1 -= learning_rate * weights_gradient_1
    self.biases_1 -= learning_rate * biases_gradient_1

    self.weights_2 -= learning_rate * weights_gradient_2
    self.biases_2 -= learning_rate * biases_gradient_2
import numpy as np
import time

from datetime import timedelta
from pathlib import Path

from src.model.activations import relu, relu_derivative, sigmoid
from src.model.losses import binary_cross_entropy

SEED = 96

class NeuralNetwork:
  def __init__(
      self,
      input_size: int,
      hidden_size: int,
      output_size: int
  ) -> None:
    rng = np.random.default_rng(seed=SEED)
    
    self._weights_1: np.ndarray = rng.standard_normal(size=(hidden_size, input_size)) * np.sqrt(2 / input_size)
    self._biases_1: np.ndarray = np.zeros(shape=(1, hidden_size))

    self._weights_2: np.ndarray = rng.standard_normal(size=(output_size, hidden_size))
    self._biases_2: np.ndarray = np.zeros(shape=(1, output_size))


  def _forwardpropagation(
      self,
      inputs: np.ndarray
  ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    hidden_scores: np.ndarray = inputs @ self._weights_1.T + self._biases_1
    hidden_activations = relu(scores=hidden_scores)

    output_scores: np.ndarray = hidden_activations @ self._weights_2.T + self._biases_2
    output_activations: np.ndarray = sigmoid(scores=output_scores)

    return hidden_scores, hidden_activations, output_activations


  def _backpropagation(
      self,
      inputs: np.ndarray,
      hidden_scores: np.ndarray,
      hidden_activations: np.ndarray,
      output_activations: np.ndarray,
      correct_answers: np.ndarray
  ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    batch_size = len(correct_answers)
    
    batch_biases_gradients_2: np.ndarray = output_activations - correct_answers
    batch_weights_gradients_2: np.ndarray = batch_biases_gradients_2.T @ hidden_activations

    biases_gradient_2 = np.mean(batch_biases_gradients_2, axis=0, keepdims=True)
    weights_gradient_2 = batch_weights_gradients_2 / batch_size

    batch_biases_gradients_1: np.ndarray = (
      (output_activations - correct_answers)
      @ self._weights_2
      * relu_derivative(scores=hidden_scores)
    )
    batch_weights_gradients_1: np.ndarray = batch_biases_gradients_1.T @ inputs

    biases_gradient_1 = np.mean(batch_biases_gradients_1, axis=0, keepdims=True)
    weights_gradient_1 = batch_weights_gradients_1 / batch_size

    return weights_gradient_1, biases_gradient_1, weights_gradient_2, biases_gradient_2


  def _gradient_descent(
      self,
      weights_gradient_1: np.ndarray,
      biases_gradient_1: np.ndarray,
      weights_gradient_2: np.ndarray,
      biases_gradient_2: np.ndarray,
      learning_rate: float
  ) -> None:
    self._weights_1 -= learning_rate * weights_gradient_1
    self._biases_1 -= learning_rate * biases_gradient_1

    self._weights_2 -= learning_rate * weights_gradient_2
    self._biases_2 -= learning_rate * biases_gradient_2


  def _validate(
      self,
      inputs: np.ndarray,
      correct_answers: np.ndarray
  ) -> float:
    activations = self._forwardpropagation(
      inputs=inputs
    )

    bce_loss = binary_cross_entropy(
      output_activations=activations[2],
      correct_answers=correct_answers
    )

    return bce_loss


  def test(
      self,
      inputs: np.ndarray,
      correct_answers: np.ndarray
  ) -> None:
    activations = self._forwardpropagation(
      inputs=inputs
    )

    bce_loss = binary_cross_entropy(
      output_activations=activations[2],
      correct_answers=correct_answers
    )

    predicted_classes = (activations[2] >= 0.5).astype(int)
    accuracy: float = np.mean(predicted_classes == correct_answers) * 100

    print(
      f"[TESTING] Testing Loss: {bce_loss:.6f} "
      f"| Accuracy: {accuracy:.2f}%"
    )


  def train(
      self,
      training_inputs: np.ndarray,
      validation_inputs: np.ndarray,
      training_correct_answers: np.ndarray,
      validations_correct_answers: np.ndarray,
      learning_rate: float = 0.01,
      epochs: int = 1000,
  ) -> None:
    start_time = time.perf_counter()

    for epoch in range(epochs):
      hidden_scores, hidden_activations, output_activations = self._forwardpropagation(
        inputs=training_inputs
      )

      bce_loss = binary_cross_entropy(
        output_activations=output_activations,
        correct_answers=training_correct_answers
      )

      validation_bce_loss = self._validate(
        inputs=validation_inputs,
        correct_answers=validations_correct_answers
      )

      weights_gradient_1, biases_gradient_1, weights_gradient_2, biases_gradient_2 = self._backpropagation(
        inputs=training_inputs,
        hidden_scores=hidden_scores,
        hidden_activations=hidden_activations,
        output_activations=output_activations,
        correct_answers=training_correct_answers
      )

      self._gradient_descent(
        weights_gradient_1=weights_gradient_1,
        biases_gradient_1=biases_gradient_1,
        weights_gradient_2=weights_gradient_2,
        biases_gradient_2=biases_gradient_2,
        learning_rate=learning_rate
      )

      print(
        f"\r[TRAINING] Epoch {epoch + 1:04d}/{epochs} "
        f"| Train Loss: {bce_loss:.6f} "
        f"| Validation Loss: {validation_bce_loss:.6f}",
        end="",
        flush=True
      )

    elapsed_time = time.perf_counter() - start_time
    print(f"\n[TRAINING COMPLETE] Duration: {timedelta(seconds=int(elapsed_time))}")


  def save(
      self,
      filepath: Path
  ) -> None:
    np.savez(
      filepath,
      weights_1=self._weights_1,
      biases_1=self._biases_1,
      weights_2=self._weights_2,
      biases_2=self._biases_2
    )

    print(f"[INFO] Model saved to {filepath}")


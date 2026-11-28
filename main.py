import pandas as pd
import numpy as np

from pathlib import Path

from src.model.neural_network import NeuralNetwork
from src.model.losses import binary_cross_entropy


DATA_DIR = Path("data")


def main() -> None:
  training_data: pd.DataFrame = pd.read_csv(DATA_DIR / "training_data.csv")

  points: np.ndarray = training_data[["x", "y"]].to_numpy()
  is_outside: np.ndarray = training_data["is_outside"].to_numpy().reshape(-1, 1)

  neural_network = NeuralNetwork(
    input_size=2,
    hidden_size=8,
    output_size=1
  )

  hidden_scores, hidden_activations, output_activations = neural_network.forwardpropagation(inputs=points)

  print(binary_cross_entropy(
    output_activations=output_activations,
    correct_answers=is_outside
  ))

  weights_gradient_1, biases_gradient_1, weights_gradient_2, biases_gradient_2 = neural_network.backpropagation(
    inputs=points,
    hidden_scores=hidden_scores,
    hidden_activations=hidden_activations,
    output_activations=output_activations,
    correct_answers=is_outside
  )

  print("\n========== BACKPROPAGATION GRADIENTS ==========")

  print("\n[OUTPUT LAYER]")
  print(f"Weights gradient (W1):\n{weights_gradient_1}")
  print(f"Weights gradient shape: {weights_gradient_1.shape}")
  print(f"Biases gradient (b1):\n{biases_gradient_1}")
  print(f"Biases gradient shape: {biases_gradient_1.shape}")

  print("\n[HIDDEN LAYER]")
  print(f"Weights gradient (W2):\n{weights_gradient_2}")
  print(f"Weights gradient shape: {weights_gradient_2.shape}")
  print(f"Biases gradient (b2):\n{biases_gradient_2}")
  print(f"Biases gradient shape: {biases_gradient_2.shape}")

  print("\n===============================================")


  print("Points:", points.shape)
  print("Labels:", is_outside.shape)
  print("Hidden:", hidden_activations.shape)
  print("Output:", output_activations.shape)
  print("Output weights gradients:", weights_gradient_1.shape)
  print("Output biases gradients:", biases_gradient_1.shape)
  print("Hidden weights gradients:", weights_gradient_2.shape)
  print("Hidden biases gradients:", biases_gradient_2.shape)

if __name__ == "__main__":
  main()
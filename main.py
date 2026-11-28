import pandas as pd
import numpy as np

from pathlib import Path

from src.model.neural_network import NeuralNetwork
from src.model.losses import binary_cross_entropy


DATA_DIR = Path("data")


def main() -> None:
  training_data: pd.DataFrame = pd.read_csv(DATA_DIR / "training_data.csv")

  points: np.ndarray = training_data[["x", "y"]].to_numpy()
  is_outside: np.ndarray = training_data["is_outside"].to_numpy()

  neural_network = NeuralNetwork(
    input_size=2,
    hidden_size=8,
    output_size=1
  )

  output_activations = neural_network.forward_propagation(inputs=points)

  print(binary_cross_entropy(
    output_activations=output_activations,
    correct_answers=is_outside
  ))


if __name__ == "__main__":
  main()
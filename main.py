import pandas as pd
import numpy as np

from pathlib import Path

from src.model.neural_network import NeuralNetwork

# Configurations
DATA_DIR = Path("data")

EPOCHS = 100000
LEARNING_RATE = 0.01

INPUT_SIZE = 2
HIDDEN_SIZE = 8
OUTPUT_SIZE = 1


def main() -> None:
  training_data: pd.DataFrame = pd.read_csv(DATA_DIR / "training_data.csv")
  validation_data: pd.DataFrame = pd.read_csv(DATA_DIR / "validation_data.csv")
  tresting_data: pd.DataFrame = pd.read_csv(DATA_DIR / "testing_data.csv")

  points_for_training: np.ndarray = training_data[["x", "y"]].to_numpy()
  is_outside_for_training: np.ndarray = training_data["is_outside"].to_numpy().reshape(-1, 1)

  points_for_validation: np.ndarray = validation_data[["x", "y"]].to_numpy()
  is_outside_for_validation: np.ndarray = validation_data["is_outside"].to_numpy().reshape(-1, 1)

  points_for_testing: np.ndarray = tresting_data[["x", "y"]].to_numpy()
  is_outside_for_testing: np.ndarray = tresting_data["is_outside"].to_numpy().reshape(-1, 1)

  neural_network = NeuralNetwork(
    input_size=INPUT_SIZE,
    hidden_size=HIDDEN_SIZE,
    output_size=OUTPUT_SIZE
  )

  neural_network.train(
    training_inputs=points_for_training,
    training_correct_answers=is_outside_for_training,
    validation_inputs=points_for_validation,
    validations_correct_answers=is_outside_for_validation,
    learning_rate=LEARNING_RATE,
    epochs=EPOCHS
  )

  neural_network.test(
    inputs=points_for_testing,
    correct_answers=is_outside_for_testing,
  )

if __name__ == "__main__":
  main()
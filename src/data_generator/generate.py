import numpy as np
import pandas as pd

from pathlib import Path


# Configurations
DATA_DIR = Path("data")

SEED = 95

NUM_OF_DATA_TO_GENERATE = 10000
RADIUS = 0.5

TRAINING_DATA_PERCENTAGE = 0.70             # 70% - 70%
VALIDATION_DATA_PERCENTAGE = 0.15           # 15% - 85%
TESTING_DATA_PERCENTAGE = 0.15              # 15% - 100%


def generate(
    radius: float,
    samples: int = 1000
) -> pd.DataFrame:
  rng = np.random.default_rng(seed=SEED)

  points = rng.uniform(low=-1, high=1, size=(samples, 2))

  distances = np.sum(points ** 2, axis=1)
  is_outside = (distances > (radius ** 2)).astype(int)

  dataset = pd.DataFrame({
    "x": points[:, 0],
    "y": points[:, 1],
    "is_outside": is_outside
  })

  return dataset


def split_dataset(
    dataset: pd.DataFrame
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
  # Shuffling the dataset
  dataset = dataset.sample(
    frac=1,
    random_state=SEED
  ).reset_index(drop=True)

  # Calculate the split
  total = len(dataset)

  training_data_end = int(total * TRAINING_DATA_PERCENTAGE)
  validation_data_end = int(total * (TRAINING_DATA_PERCENTAGE + VALIDATION_DATA_PERCENTAGE))

  # Spliting the dataset
  training_data = dataset.iloc[:training_data_end]
  validation_data = dataset.iloc[training_data_end:validation_data_end]
  testing_data = dataset.iloc[validation_data_end:]

  return training_data, validation_data, testing_data


def save_data_as_csv(
    training_data: pd.DataFrame,
    validation_data: pd.DataFrame,
    testing_data: pd.DataFrame
) -> None:
  DATA_DIR.mkdir(exist_ok=True)

  training_data.to_csv(DATA_DIR / "training_data.csv", index=False)
  validation_data.to_csv(DATA_DIR / "validation_data.csv", index=False)
  testing_data.to_csv(DATA_DIR / "testing_data.csv", index=False)

  print("[INFO] Datasets saved successfully!")


def main() -> None:
  dataset = generate(
    samples=NUM_OF_DATA_TO_GENERATE,
    radius=RADIUS
  )

  training_data, validation_data, testing_data = split_dataset(dataset=dataset)

  save_data_as_csv(
    training_data=training_data,
    validation_data=validation_data,
    testing_data=testing_data
  )

  print("\nData sizes:")
  print(f"Training data: {len(training_data)}")
  print(f"Validation data: {len(validation_data)}")
  print(f"Testing data: {len(testing_data)}")

if __name__ == "__main__":
  main()
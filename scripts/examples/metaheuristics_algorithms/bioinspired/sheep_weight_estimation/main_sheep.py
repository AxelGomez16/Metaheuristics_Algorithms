from pathlib import Path

import numpy as np
import pandas as pd

from metaheuristics_algorithms.bioinspired import GreyWolfOptimizer
from visualization.plot_convergence_results import (
  calculate_algorithm_convergence_statistics,
  plot_algorithm_convergence_statistics,
)



KINECT_FEATURES = {
  "HWK" : "height_at_withers_kinect_HWK",
  "RHK" : "rump_height_kinect_RHK",
  "BLK" : "body_length_kinect_BLK",
  "BDLK" : "body_diagonal_length_kinect_BDLK",
  "BTLK" : "body_total_length_kinect_BTLK",
  "GSCK" : "thoracic_girth_semi_circumference_kinect_GSCK",
  "ASCK" : "abdominal_semi_circumference_kinect_ASCK",
}


class SheepWeightEstimator:
  def __init__(self):
    self.data = self.read_dataset()

  def read_dataset(self) -> pd.DataFrame:
    dataset_path = Path(__file__).resolve().parent / "dataset" / "data_sheep_body_weight.csv"
    return pd.read_csv(dataset_path)

  def fitness_function(
      self,
      parameters: list[float]
    ) -> float:
    biometric_values = self.data[list(KINECT_FEATURES.values())]
    real_weights = self.data["body_weight"]
    
    estimated_weights = self.calculate_bwe(
      parameters,
      biometric_values
    )
    return self.calculate_rmse(estimated_weights, real_weights)


  @staticmethod
  def is_columns_exist(data: pd.DataFrame, columns: list[str]) -> bool:
    return all(column in data.columns for column in columns)


  @staticmethod
  def calculate_rmse(
      estimated_weights: pd.Series,
      real_weights: pd.Series
    ) -> float:
    """Calculate RMSE between estimated and measured body weights."""
    
    if len(estimated_weights) != len(real_weights) or len(estimated_weights) == 0:
      raise ValueError("estimated_weights and actual_weights must be nonempty arrays of equal shape")

    sum_bwe = 0
    for bwe, bw in zip(estimated_weights, real_weights):
      sum_bwe += (bwe - bw) ** 2
    rmse_value = np.sqrt(sum_bwe / len(real_weights))

    return rmse_value

  def calculate_bwe(
      self,
      parameters: list[float],
      biometric_values: pd.DataFrame
    ) -> pd.Series:
    """Estimate body weight using seven coefficients and seven exponents."""

    if len(parameters) != 7:
      raise ValueError("parameters must contain 7 coefficients")
    if not self.is_columns_exist(biometric_values, list(KINECT_FEATURES.values())):
      raise ValueError("biometric_values must have shape (number_of_sheep, 7)")

    HWK = biometric_values[KINECT_FEATURES["HWK"]]
    RHK = biometric_values[KINECT_FEATURES["RHK"]]
    BLK = biometric_values[KINECT_FEATURES["BLK"]]
    BDLK = biometric_values[KINECT_FEATURES["BDLK"]]
    BTLK = biometric_values[KINECT_FEATURES["BTLK"]]
    GSCK = biometric_values[KINECT_FEATURES["GSCK"]]
    ASCK = biometric_values[KINECT_FEATURES["ASCK"]]

    bwe_values_ = (
      parameters[0] * HWK + # np.power(HWK, parameters[7]) +
      parameters[1] * RHK + # np.power(RHK, parameters[8]) +
      parameters[2] * BLK + # np.power(BLK, parameters[9]) +
      parameters[3] * BDLK + # np.power(BDLK, parameters[10]) +
      parameters[4] * BTLK + # np.power(BTLK, parameters[11]) +
      parameters[5] * GSCK + # np.power(GSCK, parameters[12]) +
      parameters[6] * ASCK # np.power(ASCK, parameters[13])
    )

    return pd.Series(bwe_values_)



  def run_sheep_gwo(self) -> GreyWolfOptimizer:
    # coefficients a1-a7 in [0, 1], exponents a8-a14 in [0, 5].
    space_search = [[0.0, 1.0] for _ in range(7)] # + [[0.0, 5.0] for _ in range(7)]

    gwo = GreyWolfOptimizer(
      fitness_function=self.fitness_function,
      space_search=space_search,
      max_iterations=100,
      agents_number=20,
    ).start()

    if gwo.best_position is None:
      raise RuntimeError("GWO did not produce a best position")
    best_parameters = np.asarray(gwo.best_position, dtype=float)
    # print(f"Measurements used: {len(self.data)}")
    print("Best coefficients (a1-a7):", best_parameters[:7].tolist())
    # print("Best exponents (a8-a14):", best_parameters[7:].tolist())
    print("Best fitness value:", gwo.best_fitness)

    return gwo




def gwo_mean_convergence_runs() -> pd.DataFrame:
  """Run GWO on the sheep dataset and plot convergence across runs."""
  estimator = SheepWeightEstimator()

  results_best_fitness: list[float] = []
  results_best_position: list[list[float]] = []
  all_fitness_histories: list[list[float]] = []

  for _ in range(5):
    result = estimator.run_sheep_gwo()
    if result.best_position is None:
      raise RuntimeError("GWO did not produce a best position")
    results_best_fitness.append(result.best_fitness)
    results_best_position.append(result.best_position)
    all_fitness_histories.append(result.fitness_history)



  convergence_statistics = calculate_algorithm_convergence_statistics(
    fitness_histories_by_algorithm={"GWO": all_fitness_histories},
    optimization_mode="minimize",
  )
  convergence_statistics["problem"] = "Sheep weight estimation"

  plot_algorithm_convergence_statistics(
    convergence_statistics=convergence_statistics,
    title="GWO Convergence on Sheep Weight Estimation (5 runs)",
    x_axis_label="Iteration",
    y_axis_label="Mean best-so-far RMSE",
  )
  return convergence_statistics


if __name__ == "__main__":
  gwo_mean_convergence_runs()


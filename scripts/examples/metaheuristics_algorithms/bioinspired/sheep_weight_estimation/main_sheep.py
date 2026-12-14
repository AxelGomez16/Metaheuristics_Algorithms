from pathlib import Path

import numpy as np
import pandas as pd
import random

from metaheuristics_algorithms.bioinspired import (
  ArtificialBeeColony,
  CrowSearchAlgorithm,
  GreyWolfOptimizer,
  ParticleSwarmOptimization,
)
from visualization.plot_convergence_results import (
  build_algorithm_results_table,
  calculate_algorithm_convergence_statistics,
  plot_algorithm_convergence_statistics,
)

from visualization.plot_run_analysis import (
  plot_coefficients,
  plot_exploration_exploitation,
  plot_final_boxplot,
  plot_median_iqr,
  print_statistical_tests,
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
    print("Best fitness value:", gwo.best_fitness)

    return gwo

  def run_sheep_pso(self, seed: int | None = None) -> ParticleSwarmOptimization:
    space_search = [[0.0, 1.0] for _ in range(7)]

    pso = ParticleSwarmOptimization(
      fitness_function=self.fitness_function,
      space_search=space_search,
      max_iterations=100,
      agents_number=20,
      mode="minimize",
      w_max=0.9,
      w_min=0.4,
      c1=2.0,
      c2=2.0,
      seed=seed,
    ).start()

    if pso.best_position is None:
      raise RuntimeError("PSO did not produce a best position")
    best_parameters = np.asarray(pso.best_position, dtype=float)
    print("[PSO] Best coefficients (a1-a7):", best_parameters[:7].tolist())
    print("[PSO] Best fitness value (RMSE):", pso.best_fitness)

    return pso

  def run_sheep_csa(self, seed: int | None = None) -> CrowSearchAlgorithm:
    space_search = [[0.0, 1.0] for _ in range(7)]

    csa = CrowSearchAlgorithm(
      fitness_function=self.fitness_function,
      space_search=space_search,
      max_iterations=100,
      agents_number=20,
      mode="minimize",
      awareness_probability=0.1,
      flight_length=2.0,
      seed=seed,
    ).start()

    if csa.best_position is None:
      raise RuntimeError("CSA did not produce a best position")
    best_parameters = np.asarray(csa.best_position, dtype=float)
    print("[CSA] Best coefficients (a1-a7):", best_parameters[:7].tolist())
    print("[CSA] Best fitness value (RMSE):", csa.best_fitness)

    return csa

  def run_sheep_abc(self, seed: int | None = None) -> ArtificialBeeColony:
    space_search = [[0.0, 1.0] for _ in range(7)]

    abc = ArtificialBeeColony(
      fitness_function=self.fitness_function,
      space_search=space_search,
      max_iterations=100,
      agents_number=20,
      mode="minimize",
      limit=100,
      seed=seed,
    ).start()

    if abc.best_position is None:
      raise RuntimeError("ABC did not produce a best position")
    best_parameters = np.asarray(abc.best_position, dtype=float)
    print("[ABC] Best coefficients (a1-a7):", best_parameters[:7].tolist())
    print("[ABC] Best fitness value (RMSE):", abc.best_fitness)

    return abc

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

def compare_gwo_pso_csa_abc_convergence_runs(
  n_runs: int = 5,
  save_plot: bool = False,
  output_dir: str | Path | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
  """Run GWO, PSO, CSA, and ABC on the sheep dataset and plot their convergence together."""
  estimator = SheepWeightEstimator()

  gwo_histories: list[list[float]] = []
  pso_histories: list[list[float]] = []
  csa_histories: list[list[float]] = []
  abc_histories: list[list[float]] = []

  for run in range(n_runs):
    print(f"\n--- Run {run + 1}/{n_runs} ---")
    gwo_result = estimator.run_sheep_gwo()
    pso_result = estimator.run_sheep_pso(seed=42 + run)
    csa_result = estimator.run_sheep_csa(seed=42 + run)
    abc_result = estimator.run_sheep_abc(seed=42 + run)

    gwo_histories.append(gwo_result.fitness_history)
    pso_histories.append(pso_result.fitness_history)
    csa_histories.append(csa_result.fitness_history)
    abc_histories.append(abc_result.fitness_history)

  convergence_statistics = calculate_algorithm_convergence_statistics(
    fitness_histories_by_algorithm={
      "GWO": gwo_histories,
      "PSO": pso_histories,
      "CSA": csa_histories,
      "ABC": abc_histories,
    },
    optimization_mode="minimize",
  )
  convergence_statistics["problem"] = "Sheep weight estimation"

  results_table = build_algorithm_results_table(convergence_statistics)
  print("\n=== Final Comparison Table (RMSE) ===")
  print(results_table.to_string(index=False))

  plot_algorithm_convergence_statistics(
    convergence_statistics=convergence_statistics,
    title=f"GWO vs. PSO vs. CSA vs. ABC Convergence on Sheep Weight Estimation ({n_runs} runs)",
    x_axis_label="Iteration",
    y_axis_label="Mean best-so-far RMSE (kg)",
    output_dir=output_dir,
    filename="gwo_pso_csa_abc_convergence",
    save_latex_plot=save_plot,
  )
  return convergence_statistics, results_table



def analyze_gwo_pso_csa_runs(n_runs: int = 30) -> None:
  """Run GWO, PSO and CSA several times, save the data and plot the analysis."""
  output_dir = Path(__file__).resolve().parent / "results"
  output_dir.mkdir(exist_ok=True)
  estimator = SheepWeightEstimator()
  history, final = [], []

  for run in range(n_runs):
    seed = 42 + run
    random.seed(seed)  # GWO uses the global random generator
    results = {
      "GWO": estimator.run_sheep_gwo(),
      "PSO": estimator.run_sheep_pso(seed=seed),
      "CSA": estimator.run_sheep_csa(seed=seed),
      "ABC": estimator.run_sheep_abc(seed=seed),
    }
    for name, result in results.items():
      is_abc = name == "ABC"
      populations = result.population_history if is_abc else result.population_history[1:]
      for iteration, (best, population) in enumerate(zip(result.fitness_history, populations), 1):
        positions = np.array(population)
        diversity = np.abs(np.median(positions, axis=0) - positions).mean()
        history.append([name, run, iteration, 20 + 40 * iteration if is_abc else 20 * (iteration + 1), best, diversity])
      final.append([name, run, result.best_fitness, *result.best_position])
    print(f"=== Run {run + 1}/{n_runs} done ===")

  history = pd.DataFrame(history, columns=["algorithm", "run", "iteration", "evaluations", "rmse", "diversity"])
  final = pd.DataFrame(final, columns=["algorithm", "run", "rmse"] + [f"a{i}" for i in range(1, 8)])
  history.to_csv(output_dir / "history.csv", index=False)
  final.to_csv(output_dir / "final.csv", index=False)

  plot_median_iqr(history, output_dir)
  plot_final_boxplot(final, output_dir)
  plot_exploration_exploitation(history, output_dir)
  plot_coefficients(final, list(KINECT_FEATURES), output_dir)
  print_statistical_tests(final)


if __name__ == "__main__":
  analyze_gwo_pso_csa_runs(n_runs=30)

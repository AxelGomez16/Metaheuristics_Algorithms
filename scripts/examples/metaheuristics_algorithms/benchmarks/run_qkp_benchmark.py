"""Benchmark GA, SA, and GA+SA on a quadratic knapsack problem."""

import random
from pathlib import Path

from metaheuristics_algorithms.bioinspired import GeneticAlgorithm
from scripts.examples.metaheuristics_algorithms.benchmarks.QKP_data.load_qkp_data import (
  load_qkp_data,
)
from visualization.plot_convergence_results import (
  build_algorithm_results_table,
  calculate_algorithm_convergence_statistics,
  plot_algorithm_convergence_statistics,
)

SEED = 42
NUMBER_OF_RUNS = 100

# Items weights.
# QKP_WEIGHTS = [2, 3, 4, 5]
# QKP_CAPACITY = 7
# Diagonal entries are individual profits
# [1][2] = 3 means choosing items 1 and 2 together adds 3
# QKP_PROFITS = [  
#   [4, 2, 1, 0],
#   [0, 5, 3, 2],
#   [0, 0, 6, 1],
#   [0, 0, 0, 7],
# ]

QKP_INSTANCE = "jeu_100_25_1.txt"
qkp_data = load_qkp_data(Path(__file__).parent / "QKP_data" / QKP_INSTANCE)
if qkp_data.constraint_type != 0:
  raise ValueError(f"{QKP_INSTANCE} requires an equality constraint, which the benchmark does not enforce")

QKP_WEIGHTS = qkp_data.weights
QKP_CAPACITY = qkp_data.capacity
QKP_PROFITS = qkp_data.profits


def decode_qkp(keys: list[float]) -> list[int]:
  """Decode selected items, removing low-key items until capacity is met."""
  selected = [i for i, key in enumerate(keys) if key >= 0.5]
  while sum(QKP_WEIGHTS[i] for i in selected) > QKP_CAPACITY:
    selected.remove(min(selected, key=lambda i: keys[i]))
  return selected


def qkp_fitness(keys: list[float]) -> float:
  selected = decode_qkp(keys)
  individual_profit = sum(QKP_PROFITS[i][i] for i in selected)
  pair_profit = sum(
    QKP_PROFITS[i][j] for i in selected for j in selected if i < j
  )
  return float(individual_profit + pair_profit)


def run_ga(run: int) -> list[float]:
  """Run GA on QKP and return its best-so-far fitness history."""
  algorithm = GeneticAlgorithm(
    fitness_function=qkp_fitness,
    space_search=[[0.0, 1.0] for _ in QKP_WEIGHTS],
    population_size=200,
    max_iterations=200,
    mode="maximize",
    seed=random.randint(1, 100000000),
  ).start()
  if algorithm.best_position is None:
    raise RuntimeError("Genetic Algorithm did not produce a best position")
  print(
    f"QKP run {run + 1}: fitness={algorithm.best_fitness}, "
    f"solution={decode_qkp(algorithm.best_position)}"
  )
  return algorithm.fitness_history


def run_sa(run: int) -> list[float]:
  """Run SA on QKP and return its best-so-far fitness history."""
  raise NotImplementedError("SA on QKP is not implemented yet")


def run_ga_sa(run: int) -> list[float]:
  """Run GA+SA on QKP and return its best-so-far fitness history."""
  raise NotImplementedError("GA+SA on QKP is not implemented yet")


def main() -> None:
  runs_fitness_histories_ga: list[list[float]] = []
  # runs_fitness_histories_sa: list[list[float]] = []
  # runs_fitness_histories_ga_sa: list[list[float]] = []

  for run_id in range(NUMBER_OF_RUNS):
    runs_fitness_histories_ga.append(run_ga(run_id))
    # runs_fitness_histories_sa.append(run_sa(run_id))
    # runs_fitness_histories_ga_sa.append(run_ga_sa(run_id))

  convergence_statistics = calculate_algorithm_convergence_statistics(
    fitness_histories_by_algorithm={
      "GA": runs_fitness_histories_ga,
      # "SA": runs_fitness_histories_sa,
      # "GA+SA": runs_fitness_histories_ga_sa,
    },
    optimization_mode="maximize",
  )
  convergence_statistics["problem"] = qkp_data.name

  convergence_results = build_algorithm_results_table(convergence_statistics=convergence_statistics)
  print("\n=== Final Comparison Table ===")
  print(convergence_results.to_string(index=False))

  plot_algorithm_convergence_statistics(
    convergence_statistics=convergence_statistics,
    title=f"Convergencia del QKP ({qkp_data.name})",
    x_axis_label="Iteraciones",
    y_axis_label="Valor medio de la función objetivo",
    output_dir=r"E:\GitHub\MSC\Tesis\mcs_cryptography\scripts\Metaheuristics_Algorithms\scripts\examples\metaheuristics_algorithms\benchmarks\runs\qkp",
    filename="qkp_benchmark",
    save_latex_plot=True
  )


if __name__ == "__main__":
  main()

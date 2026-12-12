"""Benchmark GA, SA, and GA+SA on Rastrigin."""

import random
from metaheuristics_algorithms.bioinspired import GeneticAlgorithm

from scripts.examples.classical_optimization_problems.continuous import rastrigin

from visualization.plot_convergence_results import (
  build_algorithm_results_table,
  calculate_algorithm_convergence_statistics,
  plot_algorithm_convergence_statistics,
)

SEED = 42
NUMBER_OF_RUNS = 100
NUMBER_OF_DIMENSIONS = 30

#         problem algorithm      mean      worst      best       std
# Rastrigin (30D)        GA 78.497996 101.834259 53.245306 10.481775

def run_ga(run: int) -> list[float | int]:
  """Run GA on Rastrigin per iteration."""

  algorithm = GeneticAlgorithm(
    fitness_function=rastrigin,
    space_search=[[-5.12, 5.12] for _ in range(NUMBER_OF_DIMENSIONS)],
    population_size=1000,  #random.randint(1000, 2000),
    max_iterations=1000,
    mode="minimize",
    seed=random.randint(1, 100000000),
  ).start()

  if algorithm.best_position is None:
    raise RuntimeError("Genetic Algorithm did not produce a best position")
  print(
    f"Rastrigin run {run + 1}: fitness={algorithm.best_fitness}, "
    f"solution={algorithm.best_position}"
  )

  return algorithm.fitness_history


def run_sa(run: int) -> list[float | int]:
  """Run SA on Rastrigin per iteration."""

  # TODO: Implement the SA algorithm here
  return []

def run_ga_sa(run: int) -> list[float | int]:
  """Run GA + SA on Rastrigin per iteration."""

  # TODO: Implement the GA+SA algorithm here
  return []


def main() -> None:
  runs_fitness_histories_ga: list[list[float | int]] = []
  runs_fitness_histories_sa: list[list[float | int]] = []
  runs_fitness_histories_ga_sa: list[list[float | int]] = []

  for run_id in range(NUMBER_OF_RUNS):
    runs_fitness_histories_ga.append(run_ga(run_id))
    # runs_fitness_histories_sa.append(run_sa(run_id))
    # runs_fitness_histories_ga_sa.append(run_ga_sa(run_id))


  convergence_statistics = calculate_algorithm_convergence_statistics(
    fitness_histories_by_algorithm={
      "GA": runs_fitness_histories_ga,
      # "SA": runs_fitness_histories_sa,
      # "GA+SA": runs_fitness_histories_ga_sa
    },
    optimization_mode="minimize",
  )
  convergence_statistics["problem"] = (
    f"Rastrigin ({NUMBER_OF_DIMENSIONS}D)"
  )

  convergence_results = build_algorithm_results_table(convergence_statistics=convergence_statistics)
  print("\n=== Final Comparison Table ===")
  print(convergence_results.to_string(index=False))

  plot_algorithm_convergence_statistics(
    convergence_statistics=convergence_statistics,
    title=f"Convergencia en la función Rastrigin de {NUMBER_OF_DIMENSIONS}D",
    x_axis_label="Iteraciones",
    y_axis_label="Valor medio de la función objetivo",
    output_dir=r"E:\GitHub\MSC\Tesis\mcs_cryptography\scripts\Metaheuristics_Algorithms\scripts\examples\metaheuristics_algorithms\benchmarks\runs\rastrigin",
    filename="rastrigin_benchmark",
    save_latex_plot=True
  )


if __name__ == "__main__":
  main()

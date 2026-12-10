"""Benchmark GA, SA, and GA+SA on Rastrigin."""

from metaheuristics_algorithms.bioinspired import GeneticAlgorithm

from scripts.examples.classical_optimization_problems.continuous import rastrigin

from visualization.plot_convergence_results import (
  build_algorithm_results_table,
  calculate_algorithm_convergence_statistics,
  plot_algorithm_convergence_statistics,
)

SEED = 42
NUMBER_OF_RUNS = 5
NUMBER_OF_DIMENSIONS = 10


def run_ga(run: int) -> list[float | int]:
  """Run GA on Rastrigin per iteration."""

  algorithm = GeneticAlgorithm(
    fitness_function=rastrigin,
    space_search=[[-5.12, 5.12] for _ in range(NUMBER_OF_DIMENSIONS)],
    population_size=20,
    max_iterations=150,
    mode="minimize",
    seed=SEED + run,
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

  # convergence_statistics.to_csv(r".\convergence_statistics.csv", index=False)
  # convergence_results = build_algorithm_results_table(convergence_statistics=convergence_statistics)
  # convergence_results.to_csv(r".\convergence_results.csv", index=False)

  plot_algorithm_convergence_statistics(
    convergence_statistics=convergence_statistics,
    title=f"Convergence Comparison on the {NUMBER_OF_DIMENSIONS}D Rastrigin Function",
    x_axis_label="Iteration",
    y_axis_label="Mean best-so-far objective value",
    output_dir=r"E:\GitHub\MSC\Tesis\mcs_cryptography\latex\Article-Comparative_Study_of_GA_SA_GA-SA\figures",
    filename="rastrigin_benchmark",
    save_latex_plot=False
  )


if __name__ == "__main__":
  main()

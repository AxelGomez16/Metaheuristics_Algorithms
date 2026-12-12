"""Run a small Genetic Algorithm experiment."""

import random
import pandas as pd

from metaheuristics_algorithms.bioinspired import GeneticAlgorithm
from scripts.examples.classical_optimization_problems.continuous import rastrigin
from visualization.animate_population import AnimatePopulation
from visualization.plot_convergence_results import (
  plot_single_convergence_by_iteration,
  plot_multiple_convergence_by_iteration,
  calculate_algorithm_convergence_statistics,
  plot_algorithm_convergence_statistics, build_algorithm_results_table,
)


def ga_single_convergence_run() -> None:
  space_search:list[list[float]] = [[-5.12, 5.12], [-5.12, 5.12]]

  genetic_algorithm = GeneticAlgorithm(
    fitness_function=rastrigin,
    space_search=space_search,
    population_size=20,
    max_iterations=100,
    mode="minimize",
    seed=42,
  ).start()

  print(f"Best position: {genetic_algorithm.best_position}")
  print(f"Best fitness: {genetic_algorithm.best_fitness}")

  plot_single_convergence_by_iteration(
    fitness_history=genetic_algorithm.fitness_history,
    title="Genetic Algorithm Convergence",
    logarithmic_scale=True
  )


def ga_multiple_convergence_runs() -> None:
  space_search: list[list[float]] = [[-5.12, 5.12], [-5.12, 5.12]]
  all_fitness_histories: list[list[float]] = []

  for run in range(5):
    genetic_algorithm = GeneticAlgorithm(
      fitness_function=rastrigin,
      space_search=space_search,
      population_size=20,
      max_iterations=100,
      mode="minimize",
      seed=42 + run,
    ).start()

    all_fitness_histories.append(genetic_algorithm.fitness_history)

  plot_multiple_convergence_by_iteration(
    fitness_histories=all_fitness_histories,
    labels=[f"Run {i + 1}" for i in range(5)],
    title="Genetic Algorithm Convergence",
    logarithmic_scale=True
  )


def ga_mean_convergence_runs() -> pd.DataFrame:
  """Run GA and plot mean convergence with its variability."""
  number_of_dimensions = 10
  space_search: list[list[float]] = [[-5.12, 5.12]] * number_of_dimensions
  all_fitness_histories: list[list[float]] = []

  for run in range(5):
    genetic_algorithm = GeneticAlgorithm(
      fitness_function=rastrigin,
      space_search=space_search,
      population_size=20,
      max_iterations=150,
      mode="minimize",
      seed=42 + run + random.randint(0, 1000),
    ).start()

    all_fitness_histories.append(genetic_algorithm.fitness_history)

  convergence_statistics = calculate_algorithm_convergence_statistics(
    fitness_histories_by_algorithm={
      "GA": all_fitness_histories
    },
    optimization_mode="minimize",
  )
  convergence_statistics["problem"] = (
    f"Rastrigin ({number_of_dimensions}D)"
  )

  convergence_results = build_algorithm_results_table(convergence_statistics=convergence_statistics)
  print("\n=== Final Comparison Table ===")
  print(convergence_results.to_string(index=False))

  # convergence_statistics.to_csv(r".\convergence_statistics.csv", index=False)
  # convergence_results = build_algorithm_results_table(convergence_statistics=convergence_statistics)
  # convergence_results.to_csv(r".\convergence_results.csv", index=False)

  plot_algorithm_convergence_statistics(
    convergence_statistics=convergence_statistics,
    title="GA Convergence on Rastrigin (5 runs)",
    x_axis_label="Generation",
    y_axis_label="Mean best-so-far objective value",
  )
  return convergence_statistics 


def ga_animate_population() -> None:
  space_search:list[list[float]] = [[-5.12, 5.12], [-5.12, 5.12]]

  genetic_algorithm = GeneticAlgorithm(
    fitness_function=rastrigin,
    space_search=space_search,
    population_size=20,
    max_iterations=100,
    mode="minimize",
    seed=42,
  ).start()

  animator = AnimatePopulation(
    objective_function=rastrigin,
    space_search=space_search,
  )
  animator.start_population_animation(
    population_history=genetic_algorithm.population_history,
    fitness_history=genetic_algorithm.population_fitness_history,
    title="Genetic Algorithm",
  )


if __name__ == "__main__":
  # ga_single_convergence_run()
  # ga_multiple_convergence_runs()
  ga_mean_convergence_runs()
  # ga_animate_population() # Only works for 2-dimensional problems
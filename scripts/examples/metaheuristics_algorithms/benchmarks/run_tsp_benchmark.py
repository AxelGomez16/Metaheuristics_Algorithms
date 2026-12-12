"""Benchmark GA, SA, and GA+SA on a traveling salesman problem."""

from pathlib import Path
import random
from metaheuristics_algorithms.bioinspired import GeneticAlgorithm
from scripts.examples.metaheuristics_algorithms.benchmarks.TSP_data.load_tsp_data import (
  load_tsp_matrix,
)
from visualization.plot_convergence_results import (
  build_algorithm_results_table,
  calculate_algorithm_convergence_statistics,
  plot_algorithm_convergence_statistics,
)

SEED = 42
NUMBER_OF_RUNS = 100

# EXAMPLE_DISTANCES = [
#   [0, 2, 9, 10],
#   [2, 0, 6, 4],
#   [9, 6, 0, 8],
#   [10, 4, 8, 0],
# ]

TSP_INSTANCE = "berlin52.tsp"
# TSP_INSTANCE = "pla85900.tsp"
TSP_DISTANCES = load_tsp_matrix(Path(__file__).parent / "TSP_data" / TSP_INSTANCE)
if TSP_DISTANCES.fixed_edges:
  raise ValueError(f"{TSP_INSTANCE} requires fixed edges, which GA does not enforce")


def decode_tsp(keys: list[float]) -> list[int]:
  """Decode random keys into a city permutation."""
  return sorted(range(len(keys)), key=lambda i: (keys[i], i))


def tsp_fitness(keys: list[float]) -> float:
  route = decode_tsp(keys)
  return float(sum(
    TSP_DISTANCES[route[i]][route[(i + 1) % len(route)]]
    for i in range(len(route))
  ))


def run_ga(run: int) -> list[float]:
  """Run GA on TSP and return its best-so-far fitness history."""
  algorithm = GeneticAlgorithm(
    fitness_function=tsp_fitness,
    space_search=[[0.0, 1.0] for _ in TSP_DISTANCES],
    population_size=1000,
    max_iterations=1000,
    mode="minimize",
    seed=random.randint(1, 100000000),
  ).start()
  if algorithm.best_position is None:
    raise RuntimeError("Genetic Algorithm did not produce a best position")
  print(
    f"{TSP_DISTANCES.name} run {run + 1}: fitness={algorithm.best_fitness}, "
    f"solution (TSPLIB city IDs)="
    f"{[city + 1 for city in decode_tsp(algorithm.best_position)]}"
  )
  return algorithm.fitness_history


def run_sa(run: int) -> list[float]:
  """Run SA on TSP and return its best-so-far fitness history."""
  raise NotImplementedError("SA on TSP is not implemented yet")


def run_ga_sa(run: int) -> list[float]:
  """Run GA+SA on TSP and return its best-so-far fitness history."""
  raise NotImplementedError("GA+SA on TSP is not implemented yet")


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
    optimization_mode="minimize",
  )
  convergence_statistics["problem"] = TSP_DISTANCES.name

  convergence_results = build_algorithm_results_table(convergence_statistics=convergence_statistics)
  print("\n=== Final Comparison Table ===")
  print(convergence_results.to_string(index=False))

  plot_algorithm_convergence_statistics(
    convergence_statistics=convergence_statistics,
    title=f"Convergencia del TSP en {TSP_DISTANCES.name}",
    x_axis_label="Iteraciones",
    y_axis_label="Valor medio de la función objetivo",
    output_dir=r"E:\GitHub\MSC\Tesis\mcs_cryptography\scripts\Metaheuristics_Algorithms\scripts\examples\metaheuristics_algorithms\benchmarks\runs\tsp",
    filename="tsp_benchmark",
    save_latex_plot=True
  )


if __name__ == "__main__":
  main()

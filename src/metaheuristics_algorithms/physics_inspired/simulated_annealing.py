"""Simulated Annealing (SA)"""

import math
import random
from typing import Callable, TypeAlias

Position: TypeAlias = list[float]
ObjectiveFunction: TypeAlias = Callable[[Position], float]


class SimulatedAnnealing:

  def __init__(
    self,
    fitness_function: ObjectiveFunction,
    space_search: list[list[float]],
    mode: str = "minimize",
    max_iterations: int = 100,
    initial_temperature: float = 1.0,
    final_temperature: float = 1e-10,
    cooling_rate: float = 0.95,
    perturbation_scale: float = 2.5,
    seed: int | None = None,
  ) -> None:
    """Initialize simulated annealing for a bounded continuous search space.

    The temperature and perturbation defaults follow Cuevas and Rodriguez
    (2020), Section 1.7, Table 1.3.

    Yang (2010), Section 12.2, reports geometric cooling factors of 0.7-0.95
    and final temperatures of 1e-10-1e-5, depending on the problem.
    Sedoud and Hassam (2025), Section II-D, used a cooling factor of 0.95,
    a final temperature of 0.001, and 100 proposals per temperature level for
    flow-shop scheduling; their initial temperatures varied from 10 to 1000.
    These settings require tuning and are not assumed suitable for every problem.

    Args:
      - fitness_function: Objective function evaluated for each position.
      - space_search: Inclusive [lower, upper] bounds for each dimension.
      - mode: Whether to minimize or maximize the objective function.
      - max_iterations: Number of fitness evaluations, including the initial point.
      - initial_temperature: Initial temperature for acceptance and perturbation.
      - final_temperature: Minimum temperature during geometric cooling.
      - cooling_rate: Factor applied to the temperature after each new candidate.
      - perturbation_scale: Gaussian standard deviation multiplier.
      - seed: Optional seed for reproducible random results.
    """
    if not space_search:
      raise ValueError("space_search must contain at least one dimension")
    if any(
      len(bounds) != 2 or not all(math.isfinite(value) for value in bounds)
      or bounds[0] > bounds[1]
      for bounds in space_search
    ):
      raise ValueError("each search-space bound must be a finite [lower, upper] pair")
    if mode not in {"minimize", "maximize"}:
      raise ValueError("mode must be either 'minimize' or 'maximize'")
    if max_iterations < 1:
      raise ValueError("max_iterations must be at least 1")
    if not math.isfinite(initial_temperature) or initial_temperature <= 0:
      raise ValueError("initial_temperature must be finite and positive")
    if (
      not math.isfinite(final_temperature)
      or not 0 < final_temperature <= initial_temperature
    ):
      raise ValueError("final_temperature must be positive and at most initial_temperature")
    if not math.isfinite(cooling_rate) or not 0 < cooling_rate < 1:
      raise ValueError("cooling_rate must be between 0 and 1, exclusive")
    if not math.isfinite(perturbation_scale) or perturbation_scale <= 0:
      raise ValueError("perturbation_scale must be finite and positive")
    if not math.isfinite(perturbation_scale * initial_temperature):
      raise ValueError("initial perturbation standard deviation must be finite")

    self.fitness_function = fitness_function
    self.space_search = [list(bounds) for bounds in space_search]
    self.dimension = len(space_search)
    self.mode = mode
    self.max_iterations = max_iterations
    self.initial_temperature = initial_temperature
    self.final_temperature = final_temperature
    self.cooling_rate = cooling_rate
    self.perturbation_scale = perturbation_scale
    self._random = random.Random(seed)

    self.best_position: Position | None = None
    self.best_fitness = self._initial_best_fitness()
    self.fitness_history: list[float] = []
    self.population_history: list[list[Position]] = []
    self.population_fitness_history: list[list[float]] = []
    self.temperature_history: list[float] = []
    self.iterations = 0

  @property
  def is_maximizing(self) -> bool:
    return self.mode == "maximize"

  def _initial_best_fitness(self) -> float:
    return float("-inf") if self.is_maximizing else float("inf")

  def _is_better(self, candidate: float, current: float) -> bool:
    return candidate > current if self.is_maximizing else candidate < current

  def _random_position(self) -> Position:
    return [
      self._random.uniform(lower, upper)
      for lower, upper in self.space_search
    ]

  def _evaluate(self, position: Position) -> float:
    fitness = self.fitness_function(position)
    if not math.isfinite(fitness):
      raise ValueError("fitness_function must return a finite value")
    return fitness

  def _new_position(self, position: Position, temperature: float) -> Position:
    candidate = []
    standard_deviation = self.perturbation_scale * temperature
    for value, (lower, upper) in zip(position, self.space_search):
      if lower == upper:
        candidate.append(lower)
        continue
      for _ in range(10000):
        new_value = self._random.gauss(value, standard_deviation)
        if lower <= new_value <= upper:
          break
      else:
        raise RuntimeError(
          "Unable to generate a position inside the search space; "
          "reduce the initial temperature or perturbation scale"
        )
      candidate.append(new_value)
    return candidate

  def start(self) -> "SimulatedAnnealing":
    """Run simulated annealing and return this instance with its results."""
    self.best_position = None
    self.best_fitness = self._initial_best_fitness()
    self.fitness_history = []
    self.population_history = []
    self.population_fitness_history = []
    self.temperature_history = []
    self.iterations = 0

    position = self._random_position()
    fitness = self._evaluate(position)
    self.best_position = position.copy()
    self.best_fitness = fitness
    temperature = self.initial_temperature

    for iteration in range(self.max_iterations):
      if iteration > 0:
        candidate = self._new_position(position, temperature)
        candidate_fitness = self._evaluate(candidate)
        improvement = (
          candidate_fitness - fitness if self.is_maximizing
          else fitness - candidate_fitness
        )
        if improvement >= 0 or self._random.random() < math.exp(improvement / temperature):
          position = candidate
          fitness = candidate_fitness
        if self._is_better(fitness, self.best_fitness):
          self.best_position = position.copy()
          self.best_fitness = fitness

      self.fitness_history.append(self.best_fitness)
      self.population_history.append([position.copy()])
      self.population_fitness_history.append([fitness])
      self.temperature_history.append(temperature)
      self.iterations = iteration + 1
      if iteration > 0:
        temperature = max(self.final_temperature, temperature * self.cooling_rate)

    return self

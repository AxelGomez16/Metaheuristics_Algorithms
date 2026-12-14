"""Artificial Bee Colony algorithm (ABC)."""

import random
from typing import Callable, TypeAlias

Position: TypeAlias = list[float]
ObjectiveFunction: TypeAlias = Callable[[Position], float]


class ArtificialBeeColony:
  """Continuous Artificial Bee Colony optimizer.

  ABC models a colony searching for food sources. Each food source is a
  candidate solution, employed bees improve the sources they are assigned to,
  onlooker bees probabilistically choose promising sources, and scout bees
  replace sources that have not improved for ``limit`` trials.
  """

  def __init__(
    self,
    fitness_function: ObjectiveFunction,
    space_search: list[list[float]],
    mode: str = "minimize",
    agents_number: int = 20,
    max_iterations: int = 100,
    limit: int = 100,
    seed: int | None = None,
  ) -> None:
    """Initialize an ABC optimizer.

    Args:
      fitness_function: Objective function evaluated for each position.
      space_search: Inclusive [lower, upper] bounds for each dimension.
      mode: Whether to minimize or maximize the objective function.
      agents_number: Number of food sources (equal to employed bees and onlookers).
      max_iterations: Number of ABC cycles to execute.
      limit: Maximum unsuccessful trials before a source becomes a scout.
      seed: Optional seed for reproducible random results.
    """
    if not space_search:
      raise ValueError("space_search must contain at least one dimension")

    if any(len(bounds) != 2 or bounds[0] > bounds[1] for bounds in space_search):
      raise ValueError("each search-space bound must be [lower, upper]")

    if mode not in {"minimize", "maximize"}:
      raise ValueError("mode must be either 'minimize' or 'maximize'")

    if agents_number < 2:
      raise ValueError("agents_number must be at least 2")

    if max_iterations < 1:
      raise ValueError("max_iterations must be at least 1")

    if limit < 1:
      raise ValueError("limit must be at least 1")

    self.fitness_function = fitness_function
    self.space_search = [list(bounds) for bounds in space_search]
    self.dimension = len(space_search)
    self.mode = mode
    self.agents_number = agents_number
    self.max_iterations = max_iterations
    self.limit = limit
    self._random = random.Random(seed)

    self.best_position: Position | None = None
    self.best_fitness = self._initial_best_fitness()
    self.fitness_history: list[float] = []
    self.population_history: list[list[Position]] = []
    self.population_fitness_history: list[list[float]] = []
    self.iterations = 0

  @property
  def is_maximizing(self) -> bool:
    """Return whether this optimizer is configured for maximization."""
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

  def _clip_position(self, position: Position) -> Position:
    """Keep every coordinate inside its configured search-space bound."""
    return [
      min(max(value, lower), upper)
      for value, (lower, upper) in zip(position, self.space_search)
    ]

  def _create_neighbor(
    self,
    source: Position,
    population: list[Position],
    source_id: int,
  ) -> Position:
    """Create an ABC neighbor using a different food source.

    For each coordinate, ABC uses:
    ``neighbor = source + phi * (source - other_source)``, where ``phi`` is
    uniformly sampled from [-1, 1]. This creates both exploratory and
    exploitative moves around the selected source.
    """
    other_ids = [index for index in range(len(population)) if index != source_id]
    other_id = self._random.choice(other_ids)
    other_source = population[other_id]

    neighbor = [
      source_value + self._random.uniform(-1.0, 1.0)
      * (source_value - other_value)
      for source_value, other_value in zip(source, other_source)
    ]
    return self._clip_position(neighbor)

  def _selection_probabilities(self, fitness: list[float]) -> list[float]:
    """Convert objective values into roulette-wheel probabilities.

    Shifting the values first makes this work for negative objectives as well
    as positive ones. The best source receives the largest quality value.
    """
    if self.is_maximizing:
      worst_fitness = min(fitness)
      qualities = [value - worst_fitness for value in fitness]
    else:
      worst_fitness = max(fitness)
      qualities = [worst_fitness - value for value in fitness]

    qualities = [quality + 1e-12 for quality in qualities]
    total_quality = sum(qualities)
    return [quality / total_quality for quality in qualities]

  def _select_source_id(self, probabilities: list[float]) -> int:
    """Pick a food source index with roulette-wheel selection."""
    threshold = self._random.random()
    cumulative = 0.0
    for source_id, probability in enumerate(probabilities):
      cumulative += probability
      if threshold <= cumulative:
        return source_id
    return len(probabilities) - 1

  def _update_best(self, population: list[Position], fitness: list[float]) -> None:
    """Memorize the best food source found so far."""
    best_id = (
      max(range(self.agents_number), key=fitness.__getitem__)
      if self.is_maximizing
      else min(range(self.agents_number), key=fitness.__getitem__)
    )
    if self._is_better(fitness[best_id], self.best_fitness):
      self.best_fitness = fitness[best_id]
      self.best_position = population[best_id].copy()

  def _try_neighbor(
    self,
    source_id: int,
    population: list[Position],
    fitness: list[float],
    trials: list[int],
  ) -> None:
    """Evaluate one neighbor and apply ABC's greedy selection rule."""
    neighbor = self._create_neighbor(population[source_id], population, source_id)
    neighbor_fitness = self.fitness_function(neighbor)

    if self._is_better(neighbor_fitness, fitness[source_id]):
      population[source_id] = neighbor
      fitness[source_id] = neighbor_fitness
      trials[source_id] = 0
    else:
      trials[source_id] += 1

  def _send_scouts(
    self,
    population: list[Position],
    fitness: list[float],
    trials: list[int],
  ) -> None:
    """Replace exhausted food sources with newly random scout positions."""
    for source_id, trial_count in enumerate(trials):
      if trial_count >= self.limit:
        population[source_id] = self._random_position()
        fitness[source_id] = self.fitness_function(population[source_id])
        trials[source_id] = 0

  def start(self) -> "ArtificialBeeColony":
    """Run ABC and return this optimizer with its results populated."""
    self.best_position = None
    self.best_fitness = self._initial_best_fitness()
    self.fitness_history = []
    self.population_history = []
    self.population_fitness_history = []
    self.iterations = 0

    population = [
      self._random_position() for _ in range(self.agents_number)
    ]
    fitness = [self.fitness_function(position) for position in population]
    trials = [0] * self.agents_number

    for iteration in range(self.max_iterations):
      # Step 1: Employed bees improve the food source assigned to each bee.
      for source_id in range(self.agents_number):
        self._try_neighbor(source_id, population, fitness, trials)

      # Step 2: Onlooker bees choose sources according to their quality.
      probabilities = self._selection_probabilities(fitness)

      for _ in range(self.agents_number):
        source_id = self._select_source_id(probabilities)
        self._try_neighbor(source_id, population, fitness, trials)

      # Step 3: Memorize the best source before scouts can discard it.
      self._update_best(population, fitness)

      # Step 4: Scouts restart sources that have exceeded the trial limit.
      self._send_scouts(population, fitness, trials)
      self._update_best(population, fitness)

      # Scouts restart exhausted sources (best is already saved)
      self._send_scouts(population, fitness, trials)

      self.fitness_history.append(self.best_fitness)
      self.population_history.append(
        [position.copy() for position in population]
      )
      self.population_fitness_history.append(fitness.copy())
      self.iterations = iteration + 1

    if self.best_position is None:
      raise RuntimeError("Artificial Bee Colony did not produce a best position")
    return self
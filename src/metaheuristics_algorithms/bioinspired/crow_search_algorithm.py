"""Crow Search Algorithm (CSA)"""

import random
from typing import Callable, Optional, TypeAlias

Position: TypeAlias = list[float]


class CrowSearchAlgorithm:
  def __init__(
    self,
    fitness_function: Callable[[Position], float],
    space_search: list[list[float]],
    max_iterations: int = 100,
    agents_number: int = 20,
    mode: str = "minimize",
    awareness_probability: float = 0.1,
    flight_length: float = 2.0,
    seed: int | None = None,
  ) -> None:
    """
    Initializes the Crow Search Algorithm (CSA).

    Parameters:
    - fitness_function: Objective function receiving a position list and returning a float.
    - space_search: List of [lower, upper] bounds for each dimension.
    - max_iterations: Maximum number of iterations (Default: 100).
    - agents_number: Flock size / number of crows (Default: 20).
    - mode: Optimization mode, either "minimize" or "maximize" (Default: "minimize").
    - awareness_probability: Probability (AP) that a crow notices it is being followed (Default: 0.1).
    - flight_length: Flight length parameter (fl) controlling step size toward another crow's memory (Default: 2.0).
    - seed: Optional seed for reproducible random results.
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
    if not 0.0 <= awareness_probability <= 1.0:
      raise ValueError("awareness_probability must be between 0 and 1")
    if flight_length <= 0.0:
      raise ValueError("flight_length must be positive")

    self.fitness_function = fitness_function
    self.space_search = [list(bounds) for bounds in space_search]
    self.dimension = len(space_search)
    self.max_iterations = max_iterations
    self.agents_number = agents_number
    self.mode = mode
    self.is_maximizing = mode == "maximize"
    self.awareness_probability = awareness_probability
    self.flight_length = flight_length
    self._random = random.Random(seed)

    self.best_position: Optional[Position] = None
    self.best_fitness: float = self._initial_best_fitness()
    self.fitness_history: list[float] = []
    self.population_history: list[list[Position]] = []
    self.population_fitness_history: list[list[float]] = []

  def _initial_best_fitness(self) -> float:
    return float("-inf") if self.is_maximizing else float("inf")

  def _is_better(self, candidate: float, current: float) -> bool:
    return candidate > current if self.is_maximizing else candidate < current

  def _random_position(self) -> Position:
    return [
      self._random.uniform(lower, upper)
      for lower, upper in self.space_search
    ]

  def _is_feasible(self, position: Position) -> bool:
    """Checks whether all coordinates lie within the search-space bounds."""
    return all(
      self.space_search[d][0] <= position[d] <= self.space_search[d][1]
      for d in range(self.dimension)
    )

  def _choose_followed_crow(self, current_index: int) -> int:
    """Randomly selects another crow j != i to follow."""
    candidate = self._random.randrange(self.agents_number - 1)
    return candidate if candidate < current_index else candidate + 1

  def start(self) -> "CrowSearchAlgorithm":
    """Runs the Crow Search Algorithm (CSA) and returns this instance."""
    self.best_position = None
    self.best_fitness = self._initial_best_fitness()
    self.fitness_history = []
    self.population_history = []
    self.population_fitness_history = []

    # Step 1: Initialization (flock positions, initial evaluation, and memories)
    positions: list[Position] = [
      self._random_position() for _ in range(self.agents_number)
    ]
    fitness: list[float] = [
      self.fitness_function(pos) for pos in positions
    ]

    # Initially, each crow's hiding place (memory) is its starting position
    memory_positions: list[Position] = [pos.copy() for pos in positions]
    memory_fitness: list[float] = fitness.copy()

    best_idx = (
      max(range(self.agents_number), key=lambda i: memory_fitness[i])
      if self.is_maximizing
      else min(range(self.agents_number), key=lambda i: memory_fitness[i])
    )
    self.best_position = memory_positions[best_idx].copy()
    self.best_fitness = memory_fitness[best_idx]

    self.population_history.append([pos.copy() for pos in positions])
    self.population_fitness_history.append(fitness.copy())

    # Main optimization loop
    for _ in range(self.max_iterations):
      new_positions: list[Position] = []

      for i in range(self.agents_number):
        # Randomly choose another crow j to follow
        j = self._choose_followed_crow(i)
        r_j = self._random.random()

        # Step 2: Decide between Pursuit behavior and Evasion behavior
        if r_j >= self.awareness_probability:
          # Pursuit behavior: crow j is unaware; crow i approaches j's hiding place
          r_i = self._random.random()
          candidate = [
            positions[i][d]
            + r_i * self.flight_length * (memory_positions[j][d] - positions[i][d])
            for d in range(self.dimension)
          ]
        else:
          # Evasion behavior: crow j notices crow i and fools it to a random position
          candidate = self._random_position()

        # Feasibility check: only move if the new position lies inside the search space
        if self._is_feasible(candidate):
          new_positions.append(candidate)
        else:
          new_positions.append(positions[i].copy())

      # Step 3: Evaluate new positions and update crow memories
      positions = new_positions
      fitness = [self.fitness_function(pos) for pos in positions]

      for i in range(self.agents_number):
        if self._is_better(fitness[i], memory_fitness[i]):
          memory_fitness[i] = fitness[i]
          memory_positions[i] = positions[i].copy()

          if self._is_better(fitness[i], self.best_fitness):
            self.best_fitness = fitness[i]
            self.best_position = positions[i].copy()

      # Record iteration history
      self.fitness_history.append(self.best_fitness)
      self.population_history.append([pos.copy() for pos in positions])
      self.population_fitness_history.append(fitness.copy())

    if self.best_position is None:
      raise RuntimeError("CSA did not produce a best position")
    return self
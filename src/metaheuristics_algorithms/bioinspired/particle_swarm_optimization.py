"""Particle Swarm Optimization (PSO)"""

import random
from typing import Callable, Optional, TypeAlias

Position: TypeAlias = list[float]
Velocity: TypeAlias = list[float]


class ParticleSwarmOptimization:
  def __init__(
    self,
    fitness_function: Callable[[Position], float],
    space_search: list[list[float]],
    max_iterations: int = 100,
    agents_number: int = 20,
    mode: str = "minimize",
    w_max: float = 0.9,
    w_min: float = 0.4,
    c1: float = 2.0,
    c2: float = 2.0,
    velocity_clamp_ratio: float = 0.2,
    seed: int | None = None,
  ) -> None:
    """
    Initializes Particle Swarm Optimization (PSO) with linearly decreasing inertia weight.

    Parameters:
    - fitness_function: Objective function receiving a position list and returning a float.
    - space_search: List of [lower, upper] bounds for each dimension.
    - max_iterations: Maximum number of iterations (Default: 100).
    - agents_number: Number of particles in the swarm (Default: 20).
    - mode: Optimization mode, either "minimize" or "maximize" (Default: "minimize").
    - w_max: Initial (maximum) inertia weight (Default: 0.9).
    - w_min: Final (minimum) inertia weight (Default: 0.4).
    - c1: Cognitive acceleration coefficient (Default: 2.0).
    - c2: Social acceleration coefficient (Default: 2.0).
    - velocity_clamp_ratio: Max velocity as a fraction of each dimension's range (Default: 0.2).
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
    if w_min < 0 or w_max < w_min:
      raise ValueError("inertia weights must satisfy 0 <= w_min <= w_max")
    if c1 < 0 or c2 < 0:
      raise ValueError("c1 and c2 must be non-negative")
    if not 0 < velocity_clamp_ratio <= 1:
      raise ValueError("velocity_clamp_ratio must be in (0, 1]")

    self.fitness_function = fitness_function
    self.space_search = [list(bounds) for bounds in space_search]
    self.dimension = len(space_search)
    self.max_iterations = max_iterations
    self.agents_number = agents_number
    self.mode = mode
    self.is_maximizing = mode == "maximize"
    self.w_max = w_max
    self.w_min = w_min
    self.c1 = c1
    self.c2 = c2
    self.velocity_clamp_ratio = velocity_clamp_ratio
    self._random = random.Random(seed)

    # Maximum allowed velocity per dimension: v_max_d = ratio * (upper_d - lower_d)
    self._v_max: list[float] = [
      (upper - lower) * self.velocity_clamp_ratio
      for lower, upper in self.space_search
    ]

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

  def _random_velocity(self) -> Velocity:
    return [
      self._random.uniform(-v_max, v_max)
      for v_max in self._v_max
    ]

  def _clip_position(self, position: Position) -> Position:
    return [
      min(max(position[d], self.space_search[d][0]), self.space_search[d][1])
      for d in range(self.dimension)
    ]

  def _clip_velocity(self, velocity: Velocity) -> Velocity:
    return [
      min(max(velocity[d], -self._v_max[d]), self._v_max[d])
      for d in range(self.dimension)
    ]

  def start(self) -> "ParticleSwarmOptimization":
    """Runs Particle Swarm Optimization (PSO) and returns this instance."""
    self.best_position = None
    self.best_fitness = self._initial_best_fitness()
    self.fitness_history = []
    self.population_history = []
    self.population_fitness_history = []

    # Step 1: Initialize particle positions and velocities
    positions: list[Position] = [
      self._random_position() for _ in range(self.agents_number)
    ]
    velocities: list[Velocity] = [
      self._random_velocity() for _ in range(self.agents_number)
    ]

    # Step 2: Evaluate the objective function for the initial particles
    fitness: list[float] = [
      self.fitness_function(pos) for pos in positions
    ]

    # Step 3: Record each particle's personal best (pbest) and global best (gbest)
    pbest_positions: list[Position] = [pos.copy() for pos in positions]
    pbest_fitness: list[float] = fitness.copy()

    best_idx = (
      max(range(self.agents_number), key=lambda i: pbest_fitness[i])
      if self.is_maximizing
      else min(range(self.agents_number), key=lambda i: pbest_fitness[i])
    )
    self.best_position = pbest_positions[best_idx].copy()
    self.best_fitness = pbest_fitness[best_idx]

    self.population_history.append([pos.copy() for pos in positions])
    self.population_fitness_history.append(fitness.copy())

    # Main optimization loop
    for iteration in range(self.max_iterations):
      # Linearly decreasing inertia weight w(t) from w_max to w_min
      if self.max_iterations > 1:
        w = self.w_max - ((self.w_max - self.w_min) * iteration) / (self.max_iterations - 1)
      else:
        w = self.w_max

      for i in range(self.agents_number):
        new_velocity: Velocity = [0.0] * self.dimension
        new_position: Position = [0.0] * self.dimension

        # Step 4: Calculate the new velocity and position of each particle
        for d in range(self.dimension):
          r1 = self._random.random()
          r2 = self._random.random()

          inertia_term = w * velocities[i][d]
          cognitive_term = self.c1 * r1 * (pbest_positions[i][d] - positions[i][d])
          social_term = self.c2 * r2 * (self.best_position[d] - positions[i][d])

          new_velocity[d] = inertia_term + cognitive_term + social_term
          new_position[d] = positions[i][d] + new_velocity[d]

        # Clamp velocity and position within valid bounds
        velocities[i] = self._clip_velocity(new_velocity)
        positions[i] = self._clip_position(new_position)

        # Step 5: Evaluate the objective function for the updated particle
        current_fitness = self.fitness_function(positions[i])
        fitness[i] = current_fitness

        # Step 6: Update personal best (pbest) and global best (gbest)
        if self._is_better(current_fitness, pbest_fitness[i]):
          pbest_fitness[i] = current_fitness
          pbest_positions[i] = positions[i].copy()

          if self._is_better(current_fitness, self.best_fitness):
            self.best_fitness = current_fitness
            self.best_position = positions[i].copy()

      # Record iteration history
      self.fitness_history.append(self.best_fitness)
      self.population_history.append([pos.copy() for pos in positions])
      self.population_fitness_history.append(fitness.copy())

    if self.best_position is None:
      raise RuntimeError("PSO did not produce a best position")
    return self
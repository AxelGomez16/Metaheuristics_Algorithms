"""Rastrigin function."""

import math


def rastrigin(position: list[float]) -> float:
  """Evaluate Rastrigin for a real-valued position."""
  amplitude = 10
  dimension = len(position)
  
  return amplitude * dimension + sum(
    value**2 - amplitude * math.cos(2 * math.pi * value)
    for value in position
  )


__all__ = ["rastrigin"]

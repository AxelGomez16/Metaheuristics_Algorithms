"""Load a Billionnet-Soutif QKP instance with an on-demand profit matrix."""

import argparse
import operator
from dataclasses import dataclass
from pathlib import Path
from typing import TextIO


class _ProfitRow:
  def __init__(self, matrix: "QKPProfitMatrix", row: int) -> None:
    self._matrix = matrix
    self._row = row

  def __len__(self) -> int:
    return len(self._matrix)

  def __getitem__(self, column: int) -> int:
    column = range(len(self))[operator.index(column)]
    if column < self._row:
      return 0
    if column == self._row:
      return self._matrix._individual_profits[self._row]
    return self._matrix._pair_profits[self._row][column - self._row - 1]


class QKPProfitMatrix:
  """Provide matrix[row][column] access without expanding the triangle."""

  def __init__(
    self, individual_profits: list[int], pair_profits: list[list[int]]
  ) -> None:
    self._individual_profits = individual_profits
    self._pair_profits = pair_profits

  def __len__(self) -> int:
    return len(self._individual_profits)

  def __getitem__(self, row: int) -> _ProfitRow:
    return _ProfitRow(self, range(len(self))[operator.index(row)])


@dataclass
class QKPInstance:
  name: str
  weights: list[int]
  capacity: int
  profits: QKPProfitMatrix
  constraint_type: int
  comments: list[str]

  @property
  def number_of_items(self) -> int:
    return len(self.weights)


def _read_line(stream: TextIO, description: str) -> str:
  for line in stream:
    if line.strip():
      return line.strip()
  raise ValueError(f"Missing {description}")


def _read_integers(stream: TextIO, count: int, description: str) -> list[int]:
  line = _read_line(stream, description)
  fields = line.split()
  if len(fields) != count:
    raise ValueError(f"{description}: expected {count} values, got {len(fields)}")
  try:
    return [int(field) for field in fields]
  except ValueError as error:
    raise ValueError(f"{description}: expected integer values") from error


def load_qkp_data(path: str | Path) -> QKPInstance:
  """Load one QKP instance; Python item indices start at zero."""
  path = Path(path)
  with path.open(encoding="utf-8") as stream:
    name = _read_line(stream, "instance name")
    number_of_items = _read_integers(stream, 1, "number of items")[0]
    if number_of_items < 1:
      raise ValueError("Number of items must be positive")

    individual_profits = _read_integers(
      stream, number_of_items, "individual profits"
    )
    pair_profits = [
      _read_integers(stream, number_of_items - row - 1, f"pair profits row {row + 1}")
      for row in range(number_of_items - 1)
    ]
    constraint_type = _read_integers(stream, 1, "constraint type")[0]
    if constraint_type not in (0, 1):
      raise ValueError(f"Unsupported constraint type: {constraint_type}")
    capacity = _read_integers(stream, 1, "capacity")[0]
    if capacity < 0:
      raise ValueError("Capacity must be non-negative")
    weights = _read_integers(stream, number_of_items, "weights")
    if any(weight < 0 for weight in weights):
      raise ValueError("Weights must be non-negative")
    comments = [line.strip() for line in stream if line.strip()]

  return QKPInstance(
    name=name,
    weights=weights,
    capacity=capacity,
    profits=QKPProfitMatrix(individual_profits, pair_profits),
    constraint_type=constraint_type,
    comments=comments,
  )


def main() -> None:
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("file", type=Path, help="Path to a QKP instance .txt file")
  args = parser.parse_args()
  instance = load_qkp_data(args.file)
  relation = "<=" if instance.constraint_type == 0 else "="
  print(f"{instance.name}: {instance.number_of_items} items")
  print(f"Capacity: {relation} {instance.capacity}")
  preview_size = min(5, instance.number_of_items)
  print(f"First {preview_size} weights: {instance.weights[:preview_size]}")
  print(f"First {preview_size} profit rows and columns:")
  for row in range(preview_size):
    print([instance.profits[row][column] for column in range(preview_size)])


if __name__ == "__main__":
  main()

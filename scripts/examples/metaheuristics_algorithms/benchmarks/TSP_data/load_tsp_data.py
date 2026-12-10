"""Load a TSPLIB instance as an on-demand distance matrix."""

import argparse
import math
import operator
import warnings
from pathlib import Path
from typing import TextIO


def _checked_index(index: int, size: int) -> int:
  index = operator.index(index)
  if index < 0:
    index += size
  if index < 0 or index >= size:
    raise IndexError("distance matrix index out of range")
  return index


class _DistanceRow:
  def __init__(self, matrix: "TSPDistanceMatrix", row: int) -> None:
    self._matrix = matrix
    self._row = row

  def __len__(self) -> int:
    return len(self._matrix)

  def __getitem__(self, column: int) -> int:
    column = _checked_index(column, len(self))
    return self._matrix._distance(self._row, column)


class TSPDistanceMatrix:
  """Provide matrix[row][column] access without constructing all distances."""

  def __init__(
    self,
    name: str,
    dimension: int,
    edge_weight_type: str,
    edge_weight_format: str,
    coordinates: list[tuple[float, float]],
    weights: list[int],
    fixed_edges: list[tuple[int, int]],
  ) -> None:
    self.name = name
    self.dimension = dimension
    self.edge_weight_type = edge_weight_type
    self.fixed_edges = fixed_edges
    self._edge_weight_format = edge_weight_format
    self._coordinates = coordinates
    self._weights = weights

  def __len__(self) -> int:
    return self.dimension

  def __getitem__(self, row: int) -> _DistanceRow:
    return _DistanceRow(self, _checked_index(row, len(self)))

  def _distance(self, row: int, column: int) -> int:
    if self.edge_weight_type == "EXPLICIT":
      return self._explicit_distance(row, column)
    if row == column:
      return 0

    x1, y1 = self._coordinates[row]
    x2, y2 = self._coordinates[column]
    if self.edge_weight_type == "GEO":
      q1 = math.cos(y1 - y2)
      q2 = math.cos(x1 - x2)
      q3 = math.cos(x1 + x2)
      cosine = 0.5 * ((1.0 + q1) * q2 - (1.0 - q1) * q3)
      return int(6378.388 * math.acos(max(-1.0, min(1.0, cosine))) + 1.0)

    distance = math.hypot(x1 - x2, y1 - y2)
    if self.edge_weight_type == "CEIL_2D":
      return math.ceil(distance)
    if self.edge_weight_type == "ATT":
      distance /= math.sqrt(10.0)
      rounded = int(distance + 0.5)
      return rounded + 1 if rounded < distance else rounded
    return int(distance + 0.5)

  def _explicit_distance(self, row: int, column: int) -> int:
    if self._edge_weight_format == "FULL_MATRIX":
      return self._weights[row * self.dimension + column]
    if self._edge_weight_format == "LOWER_DIAG_ROW":
      row, column = max(row, column), min(row, column)
      return self._weights[row * (row + 1) // 2 + column]

    row, column = min(row, column), max(row, column)
    if self._edge_weight_format == "UPPER_ROW":
      if row == column:
        return 0
      index = row * (2 * self.dimension - row - 1) // 2 + column - row - 1
    else:
      index = row * (2 * self.dimension - row + 1) // 2 + column - row
    return self._weights[index]


def _read_header(stream: TextIO) -> tuple[dict[str, str], str]:
  header: dict[str, str] = {}
  for line in stream:
    line = line.strip()
    if line.endswith("_SECTION"):
      return header, line
    if ":" in line:
      key, value = line.split(":", 1)
      header[key.strip().upper()] = value.strip()
  raise ValueError("TSPLIB file has no data section")


def _read_fixed_edges(
  stream: TextIO, dimension: int
) -> tuple[list[tuple[int, int]], str]:
  fixed_edges: list[tuple[int, int]] = []
  for line in stream:
    fields = line.split()
    if not fields:
      continue
    if fields == ["-1"]:
      for next_line in stream:
        section = next_line.strip()
        if section:
          if not section.endswith("_SECTION"):
            raise ValueError("Expected a data section after fixed edges")
          return fixed_edges, section
      raise ValueError("Missing data section after fixed edges")
    if len(fields) != 2:
      raise ValueError(f"Invalid fixed edge: {line.strip()}")
    first, second = int(fields[0]) - 1, int(fields[1]) - 1
    if not (0 <= first < dimension and 0 <= second < dimension):
      raise ValueError(f"Fixed edge contains an invalid city ID: {line.strip()}")
    fixed_edges.append((first, second))
  raise ValueError("Fixed edge section has no -1 terminator")


def _read_coordinates(
  stream: TextIO, dimension: int, edge_weight_type: str
) -> list[tuple[float, float]]:
  coordinates: list[tuple[float, float] | None] = [None] * dimension
  for line in stream:
    line = line.strip()
    if line == "EOF" or line.endswith("_SECTION"):
      break
    if not line:
      continue
    fields = line.split()
    if len(fields) != 3:
      raise ValueError(f"Invalid coordinate row: {line}")
    node = int(fields[0]) - 1
    if node < 0 or node >= dimension or coordinates[node] is not None:
      raise ValueError(f"Invalid or duplicate city ID: {fields[0]}")
    x, y = float(fields[1]), float(fields[2])
    if not math.isfinite(x) or not math.isfinite(y):
      raise ValueError(f"Non-finite coordinates for city {fields[0]}")
    if edge_weight_type == "GEO":
      x = 3.141592 * (int(x) + 5.0 * (x - int(x)) / 3.0) / 180.0
      y = 3.141592 * (int(y) + 5.0 * (y - int(y)) / 3.0) / 180.0
    coordinates[node] = (x, y)

  if any(coordinate is None for coordinate in coordinates):
    raise ValueError("Coordinate section does not contain every city")
  return [coordinate for coordinate in coordinates if coordinate is not None]


def _read_weights(stream: TextIO, dimension: int, weight_format: str) -> list[int]:
  expected_counts = {
    "FULL_MATRIX": dimension * dimension,
    "UPPER_ROW": dimension * (dimension - 1) // 2,
    "UPPER_DIAG_ROW": dimension * (dimension + 1) // 2,
    "LOWER_DIAG_ROW": dimension * (dimension + 1) // 2,
  }
  if weight_format not in expected_counts:
    raise ValueError(f"Unsupported EDGE_WEIGHT_FORMAT: {weight_format}")
  weights: list[int] = []
  for line in stream:
    line = line.strip()
    if line == "EOF" or line.endswith("_SECTION"):
      break
    weights.extend(int(value) for value in line.split())
    if len(weights) > expected_counts[weight_format]:
      raise ValueError("Edge weight section has too many values")
  if len(weights) != expected_counts[weight_format]:
    raise ValueError(
      f"Expected {expected_counts[weight_format]} edge weights; got {len(weights)}"
    )
  return weights


def load_tsp_matrix(path: str | Path) -> TSPDistanceMatrix:
  """Load one symmetric TSPLIB instance; city IDs become zero-based indices."""
  path = Path(path)
  with path.open(encoding="utf-8") as stream:
    header, section = _read_header(stream)
    if header.get("TYPE", "").split()[:1] != ["TSP"]:
      raise ValueError(f"{path}: only symmetric TYPE TSP is supported")
    if "DIMENSION" not in header:
      raise ValueError(f"{path}: missing DIMENSION")
    dimension = int(header["DIMENSION"])
    if dimension < 1:
      raise ValueError(f"{path}: DIMENSION must be positive")

    edge_weight_type = header.get("EDGE_WEIGHT_TYPE", "")
    weight_format = header.get("EDGE_WEIGHT_FORMAT", "")
    fixed_edges: list[tuple[int, int]] = []
    if section == "FIXED_EDGES_SECTION":
      fixed_edges, section = _read_fixed_edges(stream, dimension)
      warnings.warn(
        f"{path}: fixed edges must be enforced by the solver; "
        "the distance matrix alone does not enforce them",
        UserWarning,
        stacklevel=2,
      )
    coordinates: list[tuple[float, float]] = []
    weights: list[int] = []
    if edge_weight_type in {"EUC_2D", "CEIL_2D", "ATT", "GEO"}:
      if section != "NODE_COORD_SECTION":
        raise ValueError(f"{path}: expected NODE_COORD_SECTION")
      coordinates = _read_coordinates(stream, dimension, edge_weight_type)
    elif edge_weight_type == "EXPLICIT":
      if section != "EDGE_WEIGHT_SECTION":
        raise ValueError(f"{path}: expected EDGE_WEIGHT_SECTION")
      weights = _read_weights(stream, dimension, weight_format)
    else:
      raise ValueError(f"{path}: unsupported EDGE_WEIGHT_TYPE: {edge_weight_type}")

  return TSPDistanceMatrix(
    name=header.get("NAME", path.stem),
    dimension=dimension,
    edge_weight_type=edge_weight_type,
    edge_weight_format=weight_format,
    coordinates=coordinates,
    weights=weights,
    fixed_edges=fixed_edges,
  )


def main() -> None:
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("file", type=Path, help="Path to a TSPLIB .tsp file")
  args = parser.parse_args()
  matrix = load_tsp_matrix(args.file)
  print(f"{matrix.name}: {len(matrix)} cities, {matrix.edge_weight_type}")
  preview_size = min(5, len(matrix))
  print(f"First {preview_size} rows and columns:")
  for row in range(preview_size):
    print([matrix[row][column] for column in range(preview_size)])


if __name__ == "__main__":
  main()

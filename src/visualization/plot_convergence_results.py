import statistics
import matplotlib
import pandas as pd

matplotlib.use('TkAgg') # Just for my pycharm
import matplotlib.pyplot as plt

from pathlib import Path
from typing import Literal
from matplotlib.figure import Figure


def _save_latex_figure(
  figure: Figure,
  output_dir: str | Path | None,
  filename: str,
) -> None:
  if output_dir is not None and Path(output_dir).is_dir():
    with plt.rc_context({
      "pgf.texsystem": "pdflatex",
      "font.family": "serif",
      "text.usetex": True,
      "pgf.rcfonts": False,
    }):
      for extension in ("pgf", "pdf", "png"):
        figure.savefig(Path(output_dir) / f"{filename}.{extension}", dpi=300)


def plot_single_convergence_by_iteration(
  fitness_history: list[float],
  title: str = "Optimization Convergence",
  logarithmic_scale: bool = False,
  output_dir: str | Path | None = None,
  save_latex_plot: bool = False,
) -> Figure:
  """Display convergence and export PGF, PDF, and PNG if output_dir exists."""

  if len(fitness_history) == 0:
    raise ValueError("fitness_history cannot be empty.")

  if logarithmic_scale and any(fitness <= 0 for fitness in fitness_history):
    raise ValueError(
      "logarithmic_scale requires all fitness values to be positive."
    )

  iterations = range(1, len(fitness_history) + 1)
  figure, axis = plt.subplots(figsize=(7, 4.5))
  axis.plot(
    iterations,
    fitness_history,
    color="blue",
    linewidth=1.5,
  )
  axis.set_title(title)
  axis.set_xlabel("Iteration")
  axis.set_ylabel("Best fitness")
  if logarithmic_scale:
    axis.set_yscale("log")
  axis.grid(True, which="major", linestyle=":", linewidth=0.7, alpha=0.6)
  figure.tight_layout()
  plt.show()

  if save_latex_plot and output_dir is not None:
    _save_latex_figure(figure, output_dir, "single_convergence")

  return figure



def plot_multiple_convergence_by_iteration(
  fitness_histories: list[list[float]],
  labels: list[str],
  title: str = "Optimization Convergence",
  logarithmic_scale: bool = False,
  output_dir: str | Path | None = None,
  save_latex_plot: bool = False,
) -> Figure:
  """Display run histories and export PGF, PDF, and PNG if output_dir exists."""

  if len(fitness_histories) == 0:
    raise ValueError("fitness_histories cannot be empty.")
  if len(fitness_histories) != len(labels):
    raise ValueError("Each fitness history must have a corresponding label.")

  figure, axis = plt.subplots(figsize=(7, 4.5))
  for fitness_history, label in zip(fitness_histories, labels):
    if len(fitness_history) == 0:
      raise ValueError("Each fitness history cannot be empty.")
    if logarithmic_scale and any(fitness <= 0 for fitness in fitness_history):
      raise ValueError(
        "logarithmic_scale requires all fitness values to be positive."
      )
    iterations = range(1, len(fitness_history) + 1)
    axis.plot(
      iterations,
      fitness_history,
      linewidth=1.5,
      label=label
    )
  axis.set_title(title)
  axis.set_xlabel("Iteration")
  axis.set_ylabel("Best fitness")
  if logarithmic_scale:
    axis.set_yscale("log")
  axis.grid(True, which="major", linestyle=":", linewidth=0.7, alpha=0.6)
  axis.legend()
  figure.tight_layout()
  plt.show()

  if save_latex_plot and output_dir is not None:
    _save_latex_figure(figure, output_dir, "multiple_convergence")

  return figure


def calculate_algorithm_convergence_statistics(
  fitness_histories_by_algorithm: dict[str, list[list[float]]],
  optimization_mode: Literal["minimize", "maximize"] = "minimize",
) -> pd.DataFrame:
  """Summarize each algorithm's run histories at every iteration."""

  if not fitness_histories_by_algorithm:
    raise ValueError("At least one algorithm with run histories is required.")
  if any(not name.strip() for name in fitness_histories_by_algorithm):
    raise ValueError("Algorithm names cannot be empty.")
  if optimization_mode not in ("minimize", "maximize"):
    raise ValueError("optimization_mode must be 'minimize' or 'maximize'.")

  rows: list[dict[str, str | int | float]] = []
  for algorithm, fitness_histories in fitness_histories_by_algorithm.items():
    if len(fitness_histories) < 2:
      raise ValueError(
        f"At least two fitness histories are required for {algorithm}."
      )
    if any(not history for history in fitness_histories):
      raise ValueError(f"Fitness histories cannot be empty for {algorithm}.")

    history_length = len(fitness_histories[0])
    if any(len(history) != history_length for history in fitness_histories):
      raise ValueError(
        f"All fitness histories must have equal length for {algorithm}."
      )

    for iteration_index in range(history_length):
      values = [
        history[iteration_index]
        for history in fitness_histories
      ]
      mean_fitness = statistics.fmean(values)
      standard_deviation = statistics.pstdev(values)
      first_quartile = float(pd.Series(values).quantile(0.25))
      third_quartile = float(pd.Series(values).quantile(0.75))
      best_fitness = (
        min(values)
        if optimization_mode == "minimize"
        else max(values)
      )
      worst_fitness = (
        max(values)
        if optimization_mode == "minimize"
        else min(values)
      )

      rows.append({
        "algorithm": algorithm,
        "iteration": iteration_index + 1,
        "n_runs": len(values),
        "mean": mean_fitness,
        "median": statistics.median(values),
        "best": best_fitness,
        "worst": worst_fitness,
        "std": standard_deviation,
        "q1": first_quartile,
        "q3": third_quartile,
        "iqr": third_quartile - first_quartile,
        "lower_bound": mean_fitness - standard_deviation,
        "upper_bound": mean_fitness + standard_deviation,
      })

  return pd.DataFrame(rows)


def build_algorithm_results_table(
  convergence_statistics: pd.DataFrame,
) -> pd.DataFrame:
  """Return one final-results row per problem and algorithm."""
  required_columns = [
    "problem",
    "algorithm",
    "iteration",
    "mean",
    "worst",
    "best",
    "std",
  ]
  if convergence_statistics.empty:
    raise ValueError("convergence_statistics cannot be empty.")
  if convergence_statistics[required_columns].isna().any().any():
    raise ValueError("Required results columns cannot contain missing values.")
  if convergence_statistics.duplicated(
    ["problem", "algorithm", "iteration"]
  ).any():
    raise ValueError("Problem, algorithm, and iteration rows must be unique.")

  final_rows = (
    convergence_statistics
    .sort_values("iteration")
    .groupby(["problem", "algorithm"], sort=False)
    .tail(1)
  )
  return final_rows[
    ["problem", "algorithm", "mean", "worst", "best", "std"]
  ].reset_index(drop=True)


def plot_algorithm_convergence_statistics(
  convergence_statistics: pd.DataFrame,
  title: str = "Algorithm Convergence Comparison",
  x_axis_label: str = "Iteration",
  y_axis_label: str = "Best-so-far fitness",
  output_dir: str | Path | None = None,
  filename: str = "convergence_comparison",
  save_latex_plot: bool = False,
) -> Figure:
  """Plot mean convergence and standard-deviation bands from a DataFrame."""
  # TODO: Store objective-evaluation counts for fair GA/SA comparisons.
  required_columns = {
    "algorithm",
    "iteration",
    "mean",
    "lower_bound",
    "upper_bound",
  }
  missing_columns = required_columns - set(convergence_statistics.columns)
  if missing_columns:
    raise ValueError(
      f"Missing required statistics columns: {sorted(missing_columns)}"
    )
  if convergence_statistics.empty:
    raise ValueError("convergence_statistics cannot be empty.")
  if convergence_statistics[list(required_columns)].isna().any().any():
    raise ValueError("Required statistics columns cannot contain missing values.")
  if not pd.api.types.is_numeric_dtype(convergence_statistics["iteration"]):
    raise ValueError("The iteration column must contain numeric values.")
  if convergence_statistics.duplicated(["algorithm", "iteration"]).any():
    raise ValueError("Each algorithm and iteration pair must be unique.")

  if output_dir is not None and not Path(output_dir).is_dir():
    raise FileNotFoundError(f"Output directory does not exist: {output_dir}")

  figure, axis = plt.subplots(figsize=(7, 4.5))
  default_colors = plt.rcParams["axes.prop_cycle"].by_key()["color"]
  line_styles = ["-", "--", "-.", ":"]
  for index, (algorithm, algorithm_statistics) in enumerate(
    convergence_statistics.groupby("algorithm", sort=False)
  ):
    algorithm_statistics = algorithm_statistics.sort_values("iteration")
    iterations = algorithm_statistics["iteration"].to_numpy()
    mean_fitness = algorithm_statistics["mean"].to_numpy()
    lower_bound = algorithm_statistics["lower_bound"].to_numpy()
    upper_bound = algorithm_statistics["upper_bound"].to_numpy()

    color = default_colors[index % len(default_colors)]
    line_style = line_styles[index % len(line_styles)]
    line, = axis.plot(
      iterations,
      mean_fitness,
      color=color,
      linestyle=line_style,
      linewidth=1.8,
      label=algorithm,
      zorder=2,
    )
    axis.fill_between(
      iterations,
      lower_bound,
      upper_bound,
      color=line.get_color(),
      alpha=0.15,
      zorder=1,
    )

  axis.set_title(title)
  axis.set_xlabel(x_axis_label)
  axis.set_ylabel(y_axis_label)
  axis.grid(True, which="major", linestyle=":", linewidth=0.7, alpha=0.6)
  axis.legend()
  figure.tight_layout()

  if save_latex_plot and output_dir is not None:
    _save_latex_figure(figure, output_dir, filename)

  plt.show()

  return figure
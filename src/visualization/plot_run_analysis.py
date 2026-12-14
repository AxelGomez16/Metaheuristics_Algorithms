"""Plots to analyze repeated optimization runs."""

from itertools import combinations
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import kruskal, mannwhitneyu


def _save(figure, output_dir: Path, filename: str) -> None:
  figure.tight_layout()
  figure.savefig(output_dir / f"{filename}.pdf")
  plt.close(figure)
  print("Saved", output_dir / f"{filename}.pdf")


def plot_median_iqr(history: pd.DataFrame, output_dir: Path) -> None:
  figure, (full, zoom) = plt.subplots(1, 2, figsize=(10, 4))
  for name, data in history.groupby("algorithm", sort=False):
    grouped = data.groupby("evaluations").rmse
    median, q1, q3 = grouped.median(), grouped.quantile(0.25), grouped.quantile(0.75)
    for axis in (full, zoom):
      axis.plot(median.index, median, label=name)
      axis.fill_between(median.index, q1, q3, alpha=0.2)
  full.set(yscale="log", xlabel="Objective function evaluations", ylabel="Best-so-far RMSE (kg)")
  full.legend()
  zoom.set(xlim=(40, 420), ylim=(5, 10), xlabel="Objective function evaluations")
  zoom.set_title("Zoom: first 420 evaluations (RMSE 5-10 kg)")
  _save(figure, output_dir, "convergence_median_iqr")


def plot_final_boxplot(final: pd.DataFrame, output_dir: Path) -> None:
  data = {name: group.rmse.to_numpy() for name, group in final.groupby("algorithm", sort=False)}
  figure, axis = plt.subplots(figsize=(6, 4))
  axis.boxplot(list(data.values()), showfliers=False)
  rng = np.random.default_rng(0)
  for i, values in enumerate(data.values(), 1):
    axis.scatter(rng.normal(i, 0.05, len(values)), values, s=14, alpha=0.7)
  axis.set_xticks(range(1, len(data) + 1), list(data))
  axis.set(yscale="log", ylabel="Final RMSE (kg)")
  _save(figure, output_dir, "rmse_boxplot")


def print_statistical_tests(final: pd.DataFrame) -> None:
  """Kruskal-Wallis and pairwise Mann-Whitney tests with Holm correction."""
  data = {name: group.rmse.to_numpy() for name, group in final.groupby("algorithm", sort=False)}
  print(final.groupby("algorithm").rmse.describe().round(4))
  print("Kruskal-Wallis p =", kruskal(*data.values()).pvalue)
  pairs = list(combinations(data, 2))
  p_values = [mannwhitneyu(data[a], data[b]).pvalue for a, b in pairs]
  previous = 0.0
  for rank, i in enumerate(np.argsort(p_values)):
    previous = max(previous, min(1.0, (len(p_values) - rank) * p_values[i]))
    print(f"{pairs[i][0]} vs {pairs[i][1]}: Holm-adjusted p = {previous:.3g}")


def plot_exploration_exploitation(history: pd.DataFrame, output_dir: Path) -> None:
  maximum = history.groupby(["algorithm", "run"]).diversity.transform("max")
  data = history.assign(
    exploration=100 * history.diversity / maximum,
    exploitation=100 * (maximum - history.diversity) / maximum,
  )
  names = data.algorithm.unique()
  figure, axes = plt.subplots(1, len(names), figsize=(10, 3.2), sharey=True)
  for axis, name in zip(axes, names):
    median = data[data.algorithm == name].groupby("iteration")[["exploration", "exploitation"]].median()
    axis.plot(median.index, median.exploration, label="Exploration")
    axis.plot(median.index, median.exploitation, "--", label="Exploitation")
    axis.set(title=name, xlabel="Iteration")
  axes[0].set_ylabel("Percentage (%)")
  axes[0].legend()
  _save(figure, output_dir, "exploration_exploitation")


def plot_coefficients(final: pd.DataFrame, labels: list[str], output_dir: Path) -> None:
  columns = [f"a{i}" for i in range(1, len(labels) + 1)]
  names = final.algorithm.unique()
  figure, axes = plt.subplots(len(names), 1, figsize=(7, 6), sharex=True, sharey=True)
  for axis, name in zip(axes, names):
    axis.boxplot(final[final.algorithm == name][columns].to_numpy())
    axis.set(ylabel=name, ylim=(-0.05, 1.05))
  axes[-1].set_xticks(range(1, len(labels) + 1), labels)
  _save(figure, output_dir, "coefficients_boxplot")

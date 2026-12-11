"""Chart the nonlinearity sweep: share of the oracle's D² attained, by model."""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

DIRECTORY = Path(__file__).resolve().parent
MODEL_STYLES = {  # fixed categorical order; markers double-encode identity
    "GLM": ("#257de0", "o"),
    "GLM binned": ("#f47230", "s"),
    "HGB": ("#00b894", "D"),
    "RVFL-GLM": ("#f2a600", "v"),
    "RVFL-GLM sparse": ("#ee7fac", "^"),
}
TEXT_PRIMARY, TEXT_SECONDARY, GRID = "#1f1f1f", "#6b6b6b", "#e6e6e6"

results = pd.read_csv(DIRECTORY / "nonlinearity_sweep_performance.csv")
summary = results.groupby(["task", "nonlinearity", "model"])["share_of_oracle_D2"].mean().reset_index()

figure, axes = plt.subplots(1, 2, figsize=(11, 4.6), sharey=True)
for axis, task in zip(axes, ["frequency", "severity"]):
    task_summary = summary[summary.task == task]
    for model, (color, marker) in MODEL_STYLES.items():
        line = task_summary[task_summary.model == model].sort_values("nonlinearity")
        axis.plot(line.nonlinearity, line.share_of_oracle_D2, color=color, lw=2, marker=marker, ms=8,
                  markeredgecolor="white", markeredgewidth=2, label=model, zorder=3)
    axis.set_title(f"{task.capitalize()} ({'Poisson' if task == 'frequency' else 'Gamma'})",
                   color=TEXT_PRIMARY, loc="left", fontsize=12)
    axis.set_xlabel("nonlinearity  (0 = log-linear tariff, 1 = fully nonlinear)", color=TEXT_SECONDARY)
    axis.set_xticks([0, 0.25, 0.5, 0.75, 1.0])
    axis.axhline(1.0, color=TEXT_SECONDARY, lw=1, ls="--", zorder=1)
    axis.text(0.0, 1.02, "oracle", color=TEXT_SECONDARY, fontsize=9, va="bottom")
    axis.grid(axis="y", color=GRID, lw=1)
    axis.set_ylim(0, 1.12)
    for side in ("top", "right"):
        axis.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        axis.spines[side].set_color(GRID)
    axis.tick_params(colors=TEXT_SECONDARY)
axes[0].set_ylabel("share of oracle D² attained (test set)", color=TEXT_SECONDARY)
axes[1].legend(frameon=False, loc="lower left", labelcolor=TEXT_PRIMARY, fontsize=9)
figure.suptitle("How models degrade as risk departs from a log-linear tariff (mean of 2 simulated portfolios)",
                color=TEXT_PRIMARY, x=0.01, ha="left", fontsize=12)
figure.tight_layout()
figure.savefig(DIRECTORY / "nonlinearity_sweep.png", dpi=130)

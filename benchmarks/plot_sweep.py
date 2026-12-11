"""Chart and tabulate the nonlinearity sweep (mean over seeds, 95% intervals)."""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy import stats  # noqa: E402

DIRECTORY = Path(__file__).resolve().parent
MODEL_STYLES = {  # fixed categorical order; markers double-encode identity
    "GLM": ("#257de0", "o"),
    "GLM binned": ("#f47230", "s"),
    "HGB": ("#00b894", "D"),
    "RVFL-GLM": ("#f2a600", "v"),
    "RVFL-GLM sparse": ("#ee7fac", "^"),
    "spline GLM": ("#008a17", "P"),
}
TEXT_PRIMARY, TEXT_SECONDARY, GRID = "#1f1f1f", "#6b6b6b", "#e6e6e6"


def mean_with_interval(values):
    """Mean and half-width of a 95% t-interval across seeds."""
    values = np.asarray(values, float)
    half_width = stats.t.ppf(0.975, len(values) - 1) * values.std(ddof=1) / np.sqrt(len(values))
    return pd.Series({"mean": values.mean(), "half_width": half_width, "n_seeds": len(values)})


def paired_comparison(results, challenger, incumbent):
    """Per task and nonlinearity: mean paired difference in share of oracle D², CI, win rate."""
    wide = results.pivot_table(index=["task", "nonlinearity", "seed"], columns="model", values="share_of_oracle_D2")
    difference = (wide[challenger] - wide[incumbent]).rename("difference").reset_index()
    table = difference.groupby(["task", "nonlinearity"])["difference"].apply(mean_with_interval).unstack()
    table["win_rate"] = difference.groupby(["task", "nonlinearity"])["difference"].apply(lambda values: (values > 0).mean())
    return table


if __name__ == "__main__":
    results = pd.read_csv(DIRECTORY / "nonlinearity_sweep_performance.csv")
    summary = (results.groupby(["task", "nonlinearity", "model"])["share_of_oracle_D2"]
               .apply(mean_with_interval).unstack().reset_index())
    n_seeds = int(summary["n_seeds"].min())
    levels = sorted(results.nonlinearity.unique())
    dodge = np.linspace(-0.06, 0.06, len(MODEL_STYLES))

    figure, axes = plt.subplots(1, 2, figsize=(12, 4.8))
    for axis, task in zip(axes, ["frequency", "severity"]):
        task_summary = summary[summary.task == task]
        for offset, (model, (color, marker)) in zip(dodge, MODEL_STYLES.items()):
            line = task_summary[task_summary.model == model].sort_values("nonlinearity")
            axis.errorbar(line.nonlinearity + offset * (levels[-1] - levels[0]), line["mean"], yerr=line["half_width"],
                          color=color, lw=2, marker=marker, ms=8, markeredgecolor="white", markeredgewidth=1.5,
                          capsize=0, elinewidth=1.5, label=model, zorder=3)
        axis.set_title(f"{task.capitalize()} ({'Poisson' if task == 'frequency' else 'Gamma'})",
                       color=TEXT_PRIMARY, loc="left", fontsize=12)
        axis.set_xlabel("nonlinearity  (0 = log-linear tariff, 1 = fully nonlinear)", color=TEXT_SECONDARY)
        axis.set_xticks(levels)
        axis.axhline(1.0, color=TEXT_SECONDARY, lw=1, ls="--", zorder=1)
        axis.grid(axis="y", color=GRID, lw=1)
        for side in ("top", "right"):
            axis.spines[side].set_visible(False)
        for side in ("left", "bottom"):
            axis.spines[side].set_color(GRID)
        axis.tick_params(colors=TEXT_SECONDARY)
    axes[0].set_ylabel("share of oracle D² attained (test set)", color=TEXT_SECONDARY)
    axes[0].set_ylim(0.6, 1.04)
    axes[1].set_ylim(min(0, summary[summary.task == "severity"]["mean"].min() - 0.05), 1.04)
    axes[1].legend(frameon=False, loc="lower left", labelcolor=TEXT_PRIMARY, fontsize=9)
    figure.suptitle(f"Share of attainable D² by model: mean and 95% interval over {n_seeds} simulated portfolios "
                    "(dashed line = oracle)", color=TEXT_PRIMARY, x=0.01, ha="left", fontsize=12)
    figure.tight_layout()
    figure.savefig(DIRECTORY / "nonlinearity_sweep.png", dpi=130)

    pd.set_option("display.width", 200)
    print(summary.pivot_table(index=["task", "nonlinearity"], columns="model", values="mean").round(3))
    print(summary.pivot_table(index=["task", "nonlinearity"], columns="model", values="half_width").round(3))
    for incumbent in ("spline GLM", "GLM", "HGB"):
        print(f"\nRVFL-GLM sparse minus {incumbent}:")
        print(paired_comparison(results, "RVFL-GLM sparse", incumbent).round(3))
    heterogeneity_path = DIRECTORY / "nonlinearity_sweep_heterogeneity.csv"
    if heterogeneity_path.exists():
        heterogeneity = pd.read_csv(heterogeneity_path)
        features = [column for column in heterogeneity.columns if column not in ("seed", "nonlinearity", "model")]
        heterogeneity["mean"] = heterogeneity[features].mean(axis=1, skipna=True)
        print("\nHeterogeneity recovery (correlation with true sensitivities, mean over seeds):")
        print(heterogeneity.groupby(["nonlinearity", "model"])[features + ["mean"]].mean().round(2))

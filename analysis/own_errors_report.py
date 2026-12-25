"""Cross-model report figure for the own-error experiment.

One column per model found under data/own-errors/<tag>/, read from trials.parquet
and scores.parquet; every row uses the same axis limits across models. Rows:
1. Dose-response: acceptance against the support score A(v), centered within
   item on the mean of the matched controls. The logistic curve is fit on
   controls only, and binned attractor trials are overlaid, so attractor
   points above the curve show acceptance beyond what continuous support
   predicts.
2. Distributions of the raw support score (log-probability of "Answer: {v}")
   for the attractor, the matched controls and the true answer.
3. Acceptance against how often the shown value appeared in the model's own
   calibration samples (0 for controls by construction).
4. Item level: per-item support gap A(a) - mean A(b) against acceptance gap
   accept(a) - mean accept(b), as a hexbin with a running mean.

Writes figures/own_errors/own_errors_report_<n>models.png.
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import polars as pl
from figure_stats import plot_count_dose, plot_density, plot_dose, plot_item2d

DATA = Path(__file__).resolve().parent.parent / "data" / "own-errors"
OUT = Path(__file__).resolve().parent.parent / "figures" / "own_errors"
AC_LIM = (-25, 15)          # within-item centered A(v), shared
RAW_LIM = (-45, 0)          # raw seq logprob, shared
GAP_LIM = (-5, 30)          # item support gap, shared
COUNT_BINS = [(0, 0, "0\n(ctrl)"), (3, 3, "3"), (4, 5, "4-5"),
              (6, 9, "6-9"), (10, 19, "10-19"), (20, 96, "20+")]


def load(tag: str) -> pl.DataFrame:
    """Trials for one model joined to their support scores, with a 0/1 `accept`
    column and the control-centered score `Ac`."""
    t = pl.read_parquet(DATA / tag / "trials.parquet")
    s = (pl.read_parquet(DATA / tag / "scores.parquet")
         .with_columns(shown=pl.col("value").cast(pl.Int64)))
    t = (t.with_columns(accept=pl.col("label").str.contains("accept")
                        .cast(pl.Int8))
         .join(s.select(["item", "shown", "seq_logprob"]),
               on=["item", "shown"], how="left"))
    # Center on the controls' mean only, so the attractor's x is the support
    # gap A(a) - mean A(controls).
    mu = (t.filter(pl.col("kind") == "control").group_by("item")
          .agg(pl.col("seq_logprob").mean().alias("mu")))
    return t.join(mu, on="item").with_columns(
        Ac=pl.col("seq_logprob") - pl.col("mu"))


def truth_scores(tag: str) -> list:
    """Support scores of the true answers for one model."""
    s =pl.read_parquet(DATA / tag / "scores.parquet")
    return s.filter(pl.col("kind") == "truth")["seq_logprob"].to_list()


def main():
    """Draw the four-row grid for every model present and save it."""
    tags =sorted(p.name for p in DATA.iterdir() if p.is_dir())
    n = len(tags)
    fig, axes = plt.subplots(4, n, figsize=(3.4 * n, 11), dpi=150)
    if n == 1:
        axes = axes[:, None]
    edges = np.linspace(*AC_LIM, 11)

    for j, tag in enumerate(tags):
        df = load(tag)
        ctrl = df.filter(pl.col("kind") == "control")
        attr = df.filter(pl.col("kind") == "attractor")

        ax = axes[0, j]
        plot_dose(ax, ctrl["Ac"].to_numpy(), ctrl["accept"].to_numpy()
                  .astype(float), attr["Ac"].to_numpy(),
                  attr["accept"].to_numpy().astype(float), edges)
        ax.set_title(tag, fontsize=8)
        if j == 0:
            ax.set_ylabel("P(accept) vs centered A(v)", fontsize=7)
        ax.legend(fontsize=5, loc="lower right")

        ax = axes[1, j]
        plot_density(ax, {
            "attractor": (attr["seq_logprob"].to_list(), "tab:red"),
            "controls": (ctrl["seq_logprob"].to_list(), "tab:blue"),
            "truth": (truth_scores(tag), "tab:green")}, RAW_LIM)
        if j == 0:
            ax.set_ylabel("density of A(v) [raw]", fontsize=7)
        ax.legend(fontsize=5)

        ax = axes[2, j]
        plot_count_dose(ax, df["support_count"].to_numpy(),
                        df["accept"].to_numpy().astype(float), COUNT_BINS)
        if j == 0:
            ax.set_ylabel("P(accept) vs calib count", fontsize=7)

        ax = axes[3, j]
        per = (df.group_by("item").agg(
            ga=(pl.col("seq_logprob").filter(pl.col("kind") == "attractor")
                .mean() - pl.col("seq_logprob")
                .filter(pl.col("kind") == "control").mean()),
            gy=(pl.col("accept").filter(pl.col("kind") == "attractor")
                .mean() - pl.col("accept")
                .filter(pl.col("kind") == "control").mean()))
            .drop_nulls())
        plot_item2d(ax, per["ga"].to_numpy(), per["gy"].to_numpy(), GAP_LIM)
        if j == 0:
            ax.set_ylabel("item Δaccept vs ΔA", fontsize=7)
        ax.set_xlabel("A(a) − mean A(b)", fontsize=7)

    for ax in axes.flat:
        ax.tick_params(labelsize=6)
    fig.suptitle("Own errors: candidate internal support vs external acceptance "
                 "(within-item; matched unobserved controls), shared scales",
                 fontsize=10)
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    OUT.mkdir(parents=True, exist_ok=True)
    out = OUT / f"own_errors_report_{n}models.png"
    fig.savefig(out)
    print(f"wrote {out}")


if __name__ == "__main__":
    main()

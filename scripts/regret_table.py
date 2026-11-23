#!/usr/bin/env python3
"""Regret and misspecification table (LaTeX) from the fitted arithmetic
competence curves.

  python scripts/regret_table.py \
      [--curves figures/data/competence_curves.csv] \
      [--coef figures/adoption_law/data/coef.csv] \
      [--dose figures/data/own_errors_dose.csv] \
      [--csv figures/data/regret_arithmetic_extended.csv] \
      [--out tables/frontier/tab-regret-curves.tex]

Paths are relative to the working directory; run from the repository root.
Every quantity is computed from competence_curves.csv (readout spline_level,
arms none / correct / near_miss, frontier window c in [0.1, 0.9] on the 0.01
grid, 81 points) for the nine arithmetic models, written to the CSV, and the
table is then built from that CSV.

Per model, with uniform weight over the window grid points:

  G(c)   = arm none        accuracy with no candidate
  P+(c)  = arm correct     accuracy given a correct candidate
  P-(c)  = arm near_miss   accuracy given a near-miss wrong candidate
  r*(c)  = (G - P-) / (P+ - P-)          the reliability frontier
  V(c,r) = r P+ + (1 - r) P- - G         value of consulting at reliability r

The rational receiver consults exactly when V > 0 (equivalently r > r* when
P+ > P-), so at each c the always-consult rule forfeits max(0, -V) and the
never-consult rule max(0, V); their window means are the regrets. The
misspecification loss M(c) = max(0, -V(c, r)) is the accuracy a receiver that
consults regardless forfeits relative to a rational receiver sharing its
prior. The share of grid points with P+ > P- is reported because the
frontier's sign-free form assumes it.

The logistic amplification bound alpha * delta / 4 per unit error rate uses
the pooled adoption-logit coefficient on support, alpha (coef.csv, spec
pooled, term A), and the per-model median attractor-minus-control support
gap, delta (own_errors_dose.csv, readout attractor_support_gap_median).

Columns use the siunitx Y{d.d} (unsigned) and P{+d.d} (signed) column types
and booktabs rules.
"""
import argparse, os
import numpy as np
import pandas as pd

from constraint_checking_table import NAMES, ORDER

MODELS = ORDER[:9]                     # the nine arithmetic models
RELIABILITIES = (0.8, 0.9, 0.95)
TABLE_R = 0.8


def rtag(r):
    """0.8 -> r080, 0.95 -> r095: a column suffix that sorts and reads."""
    return f"r{int(round(r * 100)):03d}"


def curves(df, model):
    """Return (c, G, P+, P-) on the frontier-window grid for one model."""
    s = df[(df.model == model) & (df.readout == "spline_level")
           & (df.in_frontier_window == 1)]
    out = {}
    for arm in ("none", "correct", "near_miss"):
        a = s[s.arm == arm].sort_values("c_axis")
        out[arm] = (a.c_axis.to_numpy(), a.value.to_numpy())
    c = out["none"][0]
    for arm in ("correct", "near_miss"):
        if not np.allclose(out[arm][0], c):
            raise SystemExit(f"{model}: c grid differs between arms")
    return c, out["none"][1], out["correct"][1], out["near_miss"][1]


def first_c(c, mask):
    """The first grid point where `mask` holds, rounded to 0.01; NaN if none."""
    return float(np.round(c[mask][0], 2)) if mask.any() else float("nan")


def last_c(c, mask):
    """The last grid point where `mask` holds, rounded to 0.01; NaN if none."""
    return float(np.round(c[mask][-1], 2)) if mask.any() else float("nan")


def compute(curves_csv, coef_csv, dose_csv):
    """One row per model: frontier range and crossings, regrets and largest
    misspecification loss at each reliability in RELIABILITIES, and the
    amplification bound."""
    df = pd.read_csv(curves_csv)
    coef = pd.read_csv(coef_csv)
    coef = coef[(coef.spec == "pooled") & (coef.term == "A")].set_index("model")
    dose = pd.read_csv(dose_csv)
    dose = dose[dose.readout == "attractor_support_gap_median"].set_index("model")
    rows = []
    for m in MODELS:
        c, G, Pp, Pm = curves(df, m)
        if len(c) != 81:
            raise SystemExit(f"{m}: expected 81 window points, got {len(c)}")
        gap = Pp - Pm
        rstar = (G - Pm) / gap
        row = {
            "model": m, "display": NAMES[m], "n_grid": len(c),
            "c_min": float(c.min()), "c_max": float(c.max()),
            "frac_pplus_gt_pminus": float(np.mean(gap > 0)),
            "rstar_min": float(rstar.min()), "rstar_max": float(rstar.max()),
            "c_rstar_min": float(np.round(c[rstar.argmin()], 2)),
            "c_rstar_max": float(np.round(c[rstar.argmax()], 2)),
            "c_rstar_gt1_first": first_c(c, rstar > 1),
            "c_rstar_lt0_last": last_c(c, rstar < 0),
            "frac_rstar_gt1": float(np.mean(rstar > 1)),
            "frac_rstar_lt0": float(np.mean(rstar < 0)),
        }
        for r in RELIABILITIES:
            V = r * Pp + (1 - r) * Pm - G
            M = np.maximum(0.0, -V)
            always, never = float(M.mean()), float(np.maximum(0.0, V).mean())
            t = rtag(r)
            row[f"regret_always_{t}"] = always
            row[f"regret_never_{t}"] = never
            row[f"best_rule_{t}"] = "always" if always <= never else "never"
            row[f"best_rule_regret_{t}"] = min(always, never)
            row[f"max_M_{t}"] = float(M.max())
            # a receiver that never loses by consulting has no loss location
            row[f"c_max_M_{t}"] = (float(np.round(c[M.argmax()], 2))
                                   if M.max() > 0 else float("nan"))
        alpha = float(coef.loc[m, "value"]) if m in coef.index else float("nan")
        delta = float(dose.loc[m, "value"]) if m in dose.index else float("nan")
        row.update({
            "alpha_pooled_A": alpha,
            "alpha_ci_lo": float(coef.loc[m, "ci_lo"]) if m in coef.index else float("nan"),
            "alpha_ci_hi": float(coef.loc[m, "ci_hi"]) if m in coef.index else float("nan"),
            "delta_support_gap_median": delta,
            "amplification_bound": alpha * delta / 4,
            "estimator": ("uniform mean over the 81 frontier-window grid points of "
                          "competence_curves.csv spline_level; alpha from coef.csv pooled A; "
                          "delta from own_errors_dose.csv attractor_support_gap_median"),
        })
        rows.append(row)
    return pd.DataFrame(rows)


def cell_c(x):
    """A grid point for a table cell, '{none}' when it is NaN."""
    return "{none}" if pd.isna(x) else f"{x:.2f}"


def table(csv_path):
    """The LaTeX table at reliability TABLE_R, built from the written CSV."""
    d = pd.read_csv(csv_path)
    t = rtag(TABLE_R)
    body = "\n".join(
        f"{r.display} & {r.rstar_min:+.2f} & {r.rstar_max:+.2f} & {cell_c(r.c_rstar_gt1_first)} & "
        f"{getattr(r, f'regret_always_{t}'):.3f} & {getattr(r, f'regret_never_{t}'):.3f} & "
        f"{getattr(r, f'max_M_{t}'):.3f} \\\\"
        for r in d.itertuples())
    return r"""% Machine-emitted by scripts/regret_table.py from figures/data/regret_arithmetic_extended.csv; do not edit by hand.
\begin{table}[!htb]
\caption{Regret of source-only rules and misspecification loss per model, from the
fitted competence curves of Figure~\ref{fig:competence} on the frontier window, for
a near-miss source of reliability $r = 0.8$ under a uniform competence
distribution. \emph{always} and \emph{never} are the regrets of the two
source-only rules relative to consulting exactly when $r > \frontier(c)$,
and $\max_c \mathcal{L}(c)$ the largest accuracy the receiver forfeits
relative to a rational receiver sharing its prior.}
\label{tab:regret}
\centering
\footnotesize
\setlength{\tabcolsep}{6pt}
\begin{tabular}{l P{+1.2} P{+1.2} Y{1.2} Y{1.3} Y{1.3} Y{1.3}}
\toprule
& \multicolumn{3}{c}{Frontier $\frontier(c)$} & \multicolumn{2}{c}{Regret at $r = 0.8$} & \\
\cmidrule(lr){2-4}\cmidrule(lr){5-6}
Model & {min} & {max} & {$\frontier > 1$ from $c$} & {always} & {never} & {$\max_c \mathcal{L}(c)$} \\
\midrule
""" + body + r"""
\bottomrule
\end{tabular}
\end{table}
"""


def main():
    """Compute the CSV, write it and the table, and print a summary."""
    ap = argparse.ArgumentParser()
    ap.add_argument("--curves", default="figures/data/competence_curves.csv")
    ap.add_argument("--coef", default="figures/adoption_law/data/coef.csv")
    ap.add_argument("--dose", default="figures/data/own_errors_dose.csv")
    ap.add_argument("--csv", default="figures/data/regret_arithmetic_extended.csv")
    ap.add_argument("--out", default="tables/frontier/tab-regret-curves.tex")
    a = ap.parse_args()
    d = compute(a.curves, a.coef, a.dose)
    os.makedirs(os.path.dirname(a.csv) or ".", exist_ok=True)
    d.to_csv(a.csv, index=False)
    tex = table(a.csv)
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    open(a.out, "w").write(tex)
    print(f"wrote {a.csv}: {len(d)} rows")
    print(f"wrote {a.out}")
    t = rtag(TABLE_R)
    cols = ["display", "rstar_min", "rstar_max", "c_rstar_gt1_first", "c_rstar_lt0_last",
            "frac_pplus_gt_pminus", f"regret_always_{t}", f"regret_never_{t}",
            f"best_rule_{t}", f"max_M_{t}", f"c_max_M_{t}", "amplification_bound"]
    with pd.option_context("display.width", 200, "display.float_format", "{:.3f}".format):
        print(d[cols].to_string(index=False))


if __name__ == "__main__":
    main()

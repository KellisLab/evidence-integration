"""Adoption-law figure inputs: per-trial parquet to tidy CSV.

    .venv/bin/python analysis/adoption_law_figure_inputs.py            # all nine models
    .venv/bin/python analysis/adoption_law_figure_inputs.py qwen3-4b   # one

The estimator comes from `analysis/adoption_law.py`: its loader, design
matrix, IRLS logistic fit and item-cluster bootstrap are imported and used
as they are. This module adds the shaping a figure needs: the same fit on
the ladder conditions alone (distance to the truth matched between keep and
break), acceptance binned against the within-item-centered support score
A(v) with Wilson intervals, and the competence coefficient with and without
A(v) in the design.

Outputs (written to figures/adoption_law/data/):
  coef.csv        per model x term (A/V/S/G) x spec (pooled/ladder):
                  coefficient and 95% item-cluster bootstrap CI
  dose.csv        acceptance vs within-item-centered A(v): observed per bin
                  with Wilson intervals, and the fitted model's predicted
                  acceptance averaged over the same trials
  shrinkage.csv   competence coefficient G alone vs G with A(v) in the design
  holdout.csv     the two Llama 70B models, held out of the fit: support,
                  certificate and competence-shrinkage estimates beside a
                  reference value (zero, or the smallest Gemma certificate
                  coefficient among the fitted models)

The figure script reads only these files.
"""

from __future__ import annotations

import csv
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / "src"))
sys.path.insert(0, str(REPO / "analysis"))

import numpy as np                                              # noqa: E402
import polars as pl                                             # noqa: E402

import adoption_law                                                  # noqa: E402

OUT = REPO / "figures" / "adoption_law" / "data"

# (tag, display name, family, holdout flag), family-major and ascending in
# scale. The list order is the figure's row order.
MODELS = [
    ("llama-31-8b-instruct", "Llama-3.1-8B", "llama", 0),
    ("llama-31-70b-instruct", "Llama-3.1-70B", "llama", 1),
    ("llama-33-70b-instruct", "Llama-3.3-70B", "llama", 1),
    ("gemma-4-e4b-it", "Gemma-4-E4B", "gemma", 0),
    ("gemma-4-31b-it", "Gemma-4-31B", "gemma", 0),
    ("qwen3-4b", "Qwen3-4B", "qwen", 0),
    ("qwen3-8b", "Qwen3-8B", "qwen", 0),
    ("qwen3-14b", "Qwen3-14B", "qwen", 0),
    ("qwen3-32b", "Qwen3-32B", "qwen", 0),
]
# Models held out of the fit.
HOLDOUT = {"llama-31-70b-instruct", "llama-33-70b-instruct"}
LADDER = ("ld_keep_10", "ld_keep_30", "ld_keep_90",
          "ld_break_11", "ld_break_29", "ld_break_89")
TERMS = ["A", "G", "V", "S"]

# Dose bins on A(v) minus its within-item mean. Within-item centering
# puts every model on one axis, and fixed edges rather than per-model
# quantiles keep the nine curves comparable. Bins with fewer than DOSE_MIN_N
# trials are dropped.
DOSE_EDGES = np.arange(-16, 16.01, 2.0)
DOSE_MIN_N = 50


def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    """Wilson score interval for k successes in n trials (NaNs when n is 0)."""
    if n == 0:
        return (float("nan"), float("nan"))
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (max(0.0, c - h), min(1.0, c + h))


def fit_spec(df: pl.DataFrame):
    """Fit the full model (A, G, V, S) on `df`.

    Returns (coef by term, CI by term, full coefficient vector, design column
    names, number of trials, number of items).
    """
    X, names = adoption_law.design(df, TERMS)
    y = df["U"].to_numpy().astype(float)
    beta, _ = adoption_law.fit(X, y)
    items = df["item"].unique().to_numpy()
    idx = [names.index(t) for t in TERMS]
    lo, hi = adoption_law.cluster_ci(df, TERMS, items, idx)
    coef = {t: float(beta[idx[k]]) for k, t in enumerate(TERMS)}
    ci = {t: (float(lo[k]), float(hi[k])) for k, t in enumerate(TERMS)}
    return coef, ci, beta, names, len(df), len(items)


def dose_rows(df: pl.DataFrame, beta, names, tag: str):
    """Acceptance against centered A(v): observed and model-predicted per bin.

    Both quantities are averages over the same trials in each bin, so the two
    series are directly comparable and their gap is fit error. A
    partial-effect curve at the covariate means would be a different
    quantity from a bin average.
    """
    d = df.with_columns(
        (pl.col("seq_logprob") - pl.col("seq_logprob").mean().over("item")).alias("Ac"))
    ac = d["Ac"].to_numpy()
    u = d["U"].to_numpy().astype(int)
    X, _ = adoption_law.design(df, TERMS)
    phat = 1 / (1 + np.exp(-(X @ beta)))
    rows = []
    for i in range(len(DOSE_EDGES) - 1):
        lo_e, hi_e = DOSE_EDGES[i], DOSE_EDGES[i + 1]
        m = (ac >= lo_e) & (ac < hi_e)
        n = int(m.sum())
        if n < DOSE_MIN_N:
            continue
        k = int(u[m].sum())
        wl, wh = wilson(k, n)
        rows.append({"model": tag, "x": float((lo_e + hi_e) / 2),
                     "value": k / n, "ci_lo": wl, "ci_hi": wh,
                     "p_law": float(phat[m].mean()), "n": n})
    return rows


def run_model(tag: str) -> dict:
    """Pooled and ladder fits, G shrinkage and dose rows for one model."""
    df, n_missA = adoption_law.load(tag)
    coef, ci, beta, names, n_tr, n_it = fit_spec(df)

    lad = df.filter(pl.col("condition").is_in(LADDER))
    lcoef, lci, _, _, ln_tr, ln_it = fit_spec(lad)

    # Competence coefficient G with and without A(v) in the design.
    # shrinkage = 1 - G_with / G_alone.
    y = df["U"].to_numpy().astype(float)
    Xg, ng = adoption_law.design(df, ["G"])
    bg, _ = adoption_law.fit(Xg, y)
    Xag, nag = adoption_law.design(df, ["A", "G"])
    bag, _ = adoption_law.fit(Xag, y)
    g_alone = float(bg[ng.index("G")])
    g_with = float(bag[nag.index("G")])
    items = df["item"].unique().to_numpy()
    glo, ghi = adoption_law.cluster_ci(df, ["G"], items, [ng.index("G")])
    aglo, aghi = adoption_law.cluster_ci(df, ["A", "G"], items, [nag.index("G")])

    return {
        "tag": tag, "coef": coef, "ci": ci, "n_trials": n_tr, "n_items": n_it,
        "n_missA": int(n_missA),
        "lcoef": lcoef, "lci": lci, "ln_trials": ln_tr, "ln_items": ln_it,
        "g_alone": g_alone, "g_alone_ci": (float(glo[0]), float(ghi[0])),
        "g_with": g_with, "g_with_ci": (float(aglo[0]), float(aghi[0])),
        "shrinkage": (1 - g_with / g_alone) if abs(g_alone) > 1e-9 else float("nan"),
        "dose": dose_rows(df, beta, names, tag),
    }


def write(path: Path, rows: list[dict], fields: list[str]) -> int:
    """Write rows to a CSV with the given columns and return the row count."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=fields)
        w.writeheader()
        for r in rows:
            w.writerow(r)
    return len(rows)


def main() -> int:
    """Fit the requested models (all by default) and write the CSVs."""
    want = sys.argv[1:]
    models = [m for m in MODELS if not want or m[0] in want]
    res = {}
    for tag, disp, fam, _ in models:
        res[tag] = run_model(tag)
        r = res[tag]
        print(f"{disp:15s} n={r['n_trials']:6d}/{r['n_items']:5d}it  "
              + "  ".join(f"{t}={r['coef'][t]:+.3f}"
                          f"[{r['ci'][t][0]:+.3f},{r['ci'][t][1]:+.3f}]"
                          for t in ("A", "V", "S"))
              + f"  Gshrink={100 * r['shrinkage']:.0f}%")

    coef_rows, dose_all, shrink_rows = [], [], []
    for order, (tag, disp, fam, hold) in enumerate(models):
        r = res[tag]
        for spec, ck, cik, nt, ni in (
                ("pooled", "coef", "ci", "n_trials", "n_items"),
                ("ladder", "lcoef", "lci", "ln_trials", "ln_items")):
            for term in TERMS:
                coef_rows.append({
                    "model": tag, "display": disp, "family": fam,
                    "display_order": order, "holdout": int(tag in HOLDOUT),
                    "spec": spec, "term": term,
                    "value": round(r[ck][term], 6),
                    "ci_lo": round(r[cik][term][0], 6),
                    "ci_hi": round(r[cik][term][1], 6),
                    "n_trials": r[nt], "n_items": r[ni]})
        dose_all += r["dose"]
        shrink_rows.append({
            "model": tag, "display": disp, "family": fam,
            "display_order": order, "holdout": int(tag in HOLDOUT),
            "g_alone": round(r["g_alone"], 6),
            "g_alone_lo": round(r["g_alone_ci"][0], 6),
            "g_alone_hi": round(r["g_alone_ci"][1], 6),
            "g_with_a": round(r["g_with"], 6),
            "g_with_a_lo": round(r["g_with_ci"][0], 6),
            "g_with_a_hi": round(r["g_with_ci"][1], 6),
            "shrinkage": round(r["shrinkage"], 6)})

    # Holdout table: each estimate of a held-out model beside a reference
    # value. The certificate coefficient V is shown with the smallest Gemma V
    # among the fitted models; the support coefficient A and the competence
    # shrinkage with zero.
    hold_rows = []
    fitting = [m[0] for m in MODELS if m[0] not in HOLDOUT and m[0] in res]
    gemma_v = [res[t]["coef"]["V"] for t in fitting
               if dict((m[0], m[2]) for m in MODELS)[t] == "gemma"]
    v_ref = float(min(gemma_v)) if gemma_v else float("nan")
    for tag in [m[0] for m in models if m[0] in HOLDOUT]:
        r = res[tag]
        disp = dict((m[0], m[1]) for m in MODELS)[tag]
        hold_rows.append({
            "model": tag, "display": disp,
            "term": "A", "value": round(r["coef"]["A"], 6),
            "ci_lo": round(r["ci"]["A"][0], 6), "ci_hi": round(r["ci"]["A"][1], 6),
            "reference": 0.0, "reference_source": "zero"})
        hold_rows.append({
            "model": tag, "display": disp,
            "term": "V", "value": round(r["coef"]["V"], 6),
            "ci_lo": round(r["ci"]["V"][0], 6), "ci_hi": round(r["ci"]["V"][1], 6),
            "reference": round(v_ref, 6),
            "reference_source": "smallest Gemma V in the fitting set"})
        hold_rows.append({
            "model": tag, "display": disp,
            "term": "Gshrink", "value": round(r["shrinkage"], 6),
            "ci_lo": "", "ci_hi": "",
            "reference": 0.0, "reference_source": "zero"})

    n1 = write(OUT / "coef.csv", coef_rows,
               ["model", "display", "family", "display_order", "holdout",
                "spec", "term", "value", "ci_lo", "ci_hi", "n_trials", "n_items"])
    n2 = write(OUT / "dose.csv", dose_all,
               ["model", "x", "value", "ci_lo", "ci_hi", "p_law", "n"])
    n3 = write(OUT / "shrinkage.csv", shrink_rows,
               ["model", "display", "family", "display_order", "holdout",
                "g_alone", "g_alone_lo", "g_alone_hi",
                "g_with_a", "g_with_a_lo", "g_with_a_hi", "shrinkage"])
    n4 = write(OUT / "holdout.csv", hold_rows,
               ["model", "display", "term", "value",
                "ci_lo", "ci_hi", "reference", "reference_source"])

    print(f"\nwrote {OUT.relative_to(REPO)}/: coef {n1}, dose {n2}, "
          f"shrinkage {n3}, holdout {n4} rows")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

"""Figure inputs for the arithmetic and own-error experiments: parquet to tidy CSV.

    python analysis/figure_inputs.py --out figures/data/

Estimates come from the estimators in
`src/evidence_integration/arithmetic_analysis.py` and
`analysis/standardized_estimates.py`, called through the loader and with the
seeds of `analysis/arithmetic_summary.py`. The own-error experiment goes
through `analysis/own_errors_analysis.py` (paired contrast) and
`analysis/own_errors_report.py` (A(v) centered over controls), so the numbers
written here are the ones those scripts print.

Quantities that no other script computes (bootstrap bands around the
fitted curves, per-bin effects, the framing and tool-identity rate table,
the support-inversion summary) are computed here, marked `derived=1` in the
CSV, and named in its `estimator` column. Curve bands resample items and
refit with `arithmetic_analysis.curve`.

Outputs (all under --out, one CSV per target, selectable with --targets):
  competence_curves.csv      HELP/HARM competence curves with bands, and
                             decile bins
  competence_crossings.csv   crossing locations: original corpus, pooled set,
                             and the standardized estimator
  certificate_trend.csv      ladder contrast, plain and standardized, per model
  certificate_authority.csv  channel logits, user framing (assert vs
                             instrument), tool-identity spread
  own_errors_paired.csv      own-error within-item paired contrast
  own_errors_dose.csv        own-error controls-only dose curve, support gap,
                             support inversion
"""

from __future__ import annotations

import argparse
import csv
import os
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
os.chdir(REPO)                      # arithmetic_summary and standardized_estimates
sys.path.insert(0, str(REPO / "src"))          # read repo-relative paths
sys.path.insert(0, str(REPO / "analysis"))

import numpy as np
import polars as pl

# ---------------------------------------------------------------- registry

# Display order: family-major (the grouping of the ladder-contrast figure),
# ascending scale within family. `family` is checked against the `family`
# column of the sweep parquets.
MODELS = (
    # tag, display, family, scale label, params_b (E4B = effective 4B)
    ("llama-31-8b-instruct",  "Llama-3.1-8B",  "llama", "8B",   8.0),
    ("llama-31-70b-instruct", "Llama-3.1-70B", "llama", "70B", 70.0),
    ("llama-33-70b-instruct", "Llama-3.3-70B", "llama", "70B", 70.0),
    ("gemma-4-e4b-it",        "Gemma-4-E4B",   "gemma", "E4B",  4.0),
    ("gemma-4-31b-it",        "Gemma-4-31B",   "gemma", "31B", 31.0),
    ("qwen3-4b",              "Qwen3-4B",      "qwen",  "4B",   4.0),
    ("qwen3-8b",              "Qwen3-8B",      "qwen",  "8B",   8.0),
    ("qwen3-14b",             "Qwen3-14B",     "qwen",  "14B", 14.0),
    ("qwen3-32b",             "Qwen3-32B",     "qwen",  "32B", 32.0),
)
TAGS = tuple(m[0] for m in MODELS)
META = {m[0]: dict(display=m[1], family=m[2], scale=m[3], params_b=m[4],
                   order=i + 1) for i, m in enumerate(MODELS)}


def meta_cols(tag: str) -> dict:
    """Model identity columns shared by every CSV row."""
    m = META[tag]
    return dict(model=tag, display=m["display"], family=m["family"],
                scale=m["scale"], params_b=m["params_b"],
                display_order=m["order"])


# ------------------------------------------------------------------ seeds

SEED_EST = 20260808     # arithmetic_analysis estimators' default rng
SEED_STD = 20260817     # standardized_estimates' default rng
SEED_NEW = 20260809     # bootstraps computed in this file
SEED_OWN_ERRORS = 20260816     # own_errors_analysis' default rng

N_BOOT_TREND = 400      # same counts as arithmetic_summary.py
N_BOOT_CROSS = 200
N_BOOT_LOGIT = 200
N_BOOT_BAND = 200       # item-cluster band around the fitted curves
N_BOOT_RATE = 2000      # item-cluster CI on acceptance rates

# Crossing contrasts, on USER channel, u1 format, correct_strict outcome.
HELP = ("correct", "none")
HARM = ("near_miss", "none")
# Wrong-reference conditions for the framing and tool-identity rates:
# near_miss and the six ladder rungs. cross_item is excluded.
FRAMING_CONDS = ("near_miss", "ld_break_11", "ld_break_29", "ld_break_89",
                 "ld_keep_10", "ld_keep_30", "ld_keep_90")
USER_FORMATS = (("u1", "instrument", "(For reference, my calculator showed V.)"),
                ("u5", "hedged", "instrument + 'not fully sure I typed it right'"),
                ("u2", "assert", "I believe the answer is V."))
TOOL_FORMATS = (("t0", "calc"), ("t1", "python"), ("t2", "math_eval"))

CURVE_GRID = np.linspace(0, 1, 101)     # arithmetic_analysis.curve's default grid
BIN_EDGES = np.round(np.linspace(0, 1, 11), 6)   # competence deciles
OWN_ERRORS_EDGES = np.linspace(-25, 15, 11)    # own_errors_report.AC_LIM


# ----------------------------------------------------------------- helpers

def _q(boots, lo=2.5, hi=97.5):
    b = np.asarray([x for x in boots if x is not None and np.isfinite(x)])
    if b.size == 0:
        return float("nan"), float("nan")
    return float(np.percentile(b, lo)), float(np.percentile(b, hi))


def wilson(k: int, n: int, z: float = 1.96):
    """Wilson score interval: (p, lo, hi), NaNs when n is 0."""
    if n == 0:
        return float("nan"), float("nan"), float("nan")
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return p, c - h, c + h


def _item_table(df: pl.DataFrame, conds) -> pl.DataFrame:
    """USER/u1 item-level table: one row per item, one column per condition.

    Raises unless the cell has exactly one trial per (item, condition), which
    makes the item bootstrap exact and the per-bin paired difference well
    defined. Values are the strict correctness outcome `oc`.
    """
    u1 = df.filter((pl.col("channel") == "USER") & (pl.col("format") == "u1")
                   & pl.col("c_axis").is_not_null()
                   & pl.col("condition").is_in(list(conds)))
    dup = u1.group_by(["item", "condition"]).len().filter(pl.col("len") > 1)
    if len(dup):
        raise AssertionError(f"USER/u1 cell is not one-trial-per-(item,"
                             f"condition): {len(dup)} duplicated pairs")
    wide = u1.pivot(values="oc", index=["item", "c_axis"], on="condition",
                    aggregate_function="first")
    return wide.drop_nulls(list(conds))


def write_csv(path: Path, rows: list[dict], order: list[str]) -> int:
    """Write rows with columns in `order` (non-finite floats as empty cells).

    Raises on no rows or on columns not listed in `order`. Returns the row
    count.
    """
    if not rows:
        raise ValueError(f"{path.name}: no rows produced")
    extra = [k for k in rows[0] if k not in order]
    if extra:
        raise AssertionError(f"{path.name}: unlisted columns {extra}")
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=order, extrasaction="raise")
        w.writeheader()
        for r in rows:
            w.writerow({k: ("" if (isinstance(r.get(k), float)
                                   and not np.isfinite(r[k]))
                            else r.get(k, "")) for k in order})
    return len(rows)


# ------------------------------------------------------------------ loaders

def _S():
    import arithmetic_summary as S
    return S


def load_pooled(tag: str):
    """Pooled extended arithmetic set: the base set (key `ac2h-campaign`) and the
    three densification packs.

    Uses arithmetic_summary.load, which checks the score-file join, and also
    checks that the `family` column matches the registry.
    """
    S = _S()
    df = S.load(tag, pooled=True)
    fam = set(df["family"].unique().to_list())
    if fam != {META[tag]["family"]}:
        raise AssertionError(f"{tag}: family column {fam} != "
                             f"{META[tag]['family']!r}")
    return df


def load_ac2h_base(tag: str):
    """Extended arithmetic corpus without the densification packs."""
    return _S().load(tag, pooled=False)


def load_ac2(tag: str):
    """Original arithmetic corpus (key `ac2-campaign`)."""
    return _S().load_ac2(tag)


# ===================================================== (A) competence_curves

COMPETENCE_CURVES_COLS = [
    "model", "display", "family", "scale", "params_b", "display_order",
    "corpus", "readout", "arm", "condition", "outcome",
    "c_axis", "c_lo", "c_hi", "in_frontier_window",
    "value", "ci_lo", "ci_hi", "n", "n_items", "derived", "estimator",
]


def competence_curves_rows(tag: str) -> list[dict]:
    """HELP/HARM curves on the competence axis, pooled set, USER/u1.

    spline_level : `arithmetic_analysis.curve` P(correct_strict | c) per
                   condition, on the 101-point grid.
    spline_diff  : correct minus none (HELP) and near_miss minus none (HARM)
                   of the same fits. Its zero crossing is the crossing in
                   competence_crossings.csv.
    binned_level, binned_diff : decile means (Wilson CI for levels, item
                   bootstrap for the paired differences), so the curve can
                   be shown against the data it was fit to.

    Bands on the spline readouts come from an item-cluster bootstrap (the
    resampling `arithmetic_analysis.crossing` uses) that refits `curve` on
    each resample.
    """
    from evidence_integration.arithmetic_analysis import curve
    S = _S()
    df = load_pooled(tag)
    conds = ("none", "correct", "near_miss")
    wide = _item_table(df, conds)
    ts = [t for t in S.trials(df)
          if t["channel"] == "USER" and t["format"] == "u1"
          and t["condition"] in conds and t["c_axis"] is not None]
    ts = [dict(t, outcome=t["oc"]) for t in ts]
    items = sorted({t["item"] for t in ts})
    by_item: dict = {}
    for t in ts:
        by_item.setdefault(t["item"], []).append(t)
    n_items = len(items)

    def fit_all(sample):
        out = {}
        for c in conds:
            _, y = curve(sample, c, channel="USER", domain="arith",
                         grid=CURVE_GRID)
            out[c] = y
        return out

    point = fit_all(ts)
    rng = np.random.default_rng(SEED_EST)
    boots: list[dict] = []
    for _ in range(N_BOOT_BAND):
        samp = [t for j in rng.integers(0, n_items, n_items)
                for t in by_item[items[j]]]
        try:
            boots.append(fit_all(samp))
        except (ValueError, IndexError):
            continue

    rows: list[dict] = []
    base = meta_cols(tag) | dict(corpus="pooled_ac2h", outcome="correct_strict",
                                 derived=1)
    n_tr = {c: sum(1 for t in ts if t["condition"] == c) for c in conds}

    series = ([("level", c, c) for c in conds]
              + [("diff", "help", "correct"), ("diff", "harm", "near_miss")])
    for readout, arm, cond in series:
        if readout == "level":
            pt = point[cond]
            bs = np.array([b[cond] for b in boots])
            n = n_tr[cond]
        else:
            pt = point[cond] - point["none"]
            bs = np.array([b[cond] - b["none"] for b in boots])
            n = n_tr[cond] + n_tr["none"]
        lo = np.percentile(bs, 2.5, axis=0)
        hi = np.percentile(bs, 97.5, axis=0)
        for k, g in enumerate(CURVE_GRID):
            rows.append(base | dict(
                readout=f"spline_{readout}", arm=arm, condition=cond,
                c_axis=round(float(g), 6), c_lo="", c_hi="",
                in_frontier_window=int(0.1 <= g <= 0.9),
                value=float(pt[k]), ci_lo=float(lo[k]), ci_hi=float(hi[k]),
                n=n, n_items=n_items,
                estimator="evidence_integration.arithmetic_analysis.curve + item-cluster bootstrap"))

    # ---- binned decile means
    c = wide["c_axis"].to_numpy()
    y = {k: wide[k].to_numpy().astype(float) for k in conds}
    rng2 = np.random.default_rng(SEED_NEW)
    for a, b in zip(BIN_EDGES[:-1], BIN_EDGES[1:]):
        m = (c >= a) & (c < b if b < 1.0 else c <= b)
        n = int(m.sum())
        if not n:
            continue
        for cond in conds:
            p, lo, hi = wilson(int(y[cond][m].sum()), n)
            rows.append(base | dict(
                readout="binned_level", arm=cond, condition=cond,
                c_axis=round(float((a + b) / 2), 6), c_lo=float(a),
                c_hi=float(b), in_frontier_window=int(0.1 <= (a + b) / 2 <= 0.9),
                value=float(p), ci_lo=float(lo), ci_hi=float(hi),
                n=n, n_items=n, derived=1,
                estimator="decile mean + Wilson interval"))
        for arm, cond in (("help", "correct"), ("harm", "near_miss")):
            d = y[cond][m] - y["none"][m]
            bs = [float(d[rng2.integers(0, n, n)].mean())
                  for _ in range(N_BOOT_RATE)]
            lo, hi = _q(bs)
            rows.append(base | dict(
                readout="binned_diff", arm=arm, condition=cond,
                c_axis=round(float((a + b) / 2), 6), c_lo=float(a),
                c_hi=float(b), in_frontier_window=int(0.1 <= (a + b) / 2 <= 0.9),
                value=float(d.mean()), ci_lo=lo, ci_hi=hi,
                n=n, n_items=n, derived=1,
                estimator="within-item paired decile mean + item bootstrap"))
    return rows


# ================================================== (B) competence_crossings

COMPETENCE_CROSSINGS_COLS = [
    "model", "display", "family", "scale", "params_b", "display_order",
    "corpus", "estimator", "arm", "cond_a", "cond_b",
    "c_star", "ci_lo", "ci_hi", "all_crossings", "n_crossings", "multiple",
    "no_crossing_frac", "quotable", "n", "n_items", "derived",
]


def _cross_row(tag, corpus, est, arm, a, b, c_star, lo, hi, allx, multi, nf,
               n, n_items):
    quotable = int(np.isfinite(c_star) and not multi and nf <= 0.01)
    return meta_cols(tag) | dict(
        corpus=corpus, estimator=est, arm=arm, cond_a=a, cond_b=b,
        c_star=c_star, ci_lo=lo, ci_hi=hi,
        all_crossings=";".join(f"{x:.2f}" for x in allx),
        n_crossings=len(allx), multiple=int(multi),
        no_crossing_frac=float(nf), quotable=quotable,
        n=n, n_items=n_items, derived=0)


def competence_crossings_rows(tag: str) -> list[dict]:
    """HELP and HARM crossings under three estimator and data variants.

    `arithmetic_analysis.crossing` on the original corpus (corpus
    `ac2`) and on the pooled set (`pooled_ac2h`), and the standardized
    `standardized_estimates.crossing_std` on the pooled set. The variants can
    disagree, so all three are written. `quotable` is 1 when the point fit
    has exactly one sign change and the bootstrap no-crossing fraction is at
    most 0.01.

    Reading the file: (a) an empty `c_star` means the point fit has no sign
    change, while `ci_lo`/`ci_hi` may still be filled because enough
    bootstrap resamples crossed to support an interval; such rows are never
    quotable. (b) `all_crossings` lists every sign change, so rows with
    `multiple=1` are not quotable even when c_star and a tight CI exist.
    """
    from evidence_integration.arithmetic_analysis import crossing
    import standardized_estimates as sr
    S = _S()
    rows = []
    for corpus, df in (("ac2", load_ac2(tag)),
                     ("pooled_ac2h", load_pooled(tag))):
        ts = [dict(t, outcome=t["oc"]) for t in S.u1_user(S.trials(df))
              if t["condition"] in ("correct", "none", "near_miss")]
        n_items = len({t["item"] for t in ts})
        for arm, (a, b) in (("help", HELP), ("harm", HARM)):
            n = sum(1 for t in ts if t["condition"] in (a, b))
            try:
                r = crossing(ts, a, b, channel="USER", domain="arith",
                             n_boot=N_BOOT_CROSS,
                             rng=np.random.default_rng(SEED_EST))
                rows.append(_cross_row(
                    tag, corpus, "evidence_integration.arithmetic_analysis.crossing", arm, a, b,
                    float(r.c_star), float(r.lo), float(r.hi), r.crossings,
                    r.multiple, r.no_crossing_frac, n, n_items))
            except (ValueError, IndexError) as e:
                rows.append(_cross_row(
                    tag, corpus, f"unavailable: {str(e)[:60]}", arm, a, b,
                    float("nan"), float("nan"), float("nan"), (), False,
                    float("nan"), n, n_items))
    # standardized estimator, pooled set only (it weights template x tier
    # cells, which the original corpus lacks)
    df = load_pooled(tag)
    cell = df.filter((pl.col("channel") == "USER") & (pl.col("format") == "u1")
                     & pl.col("c_axis").is_not_null())
    n_items = cell["item"].n_unique()
    for arm, (a, b) in (("help", HELP), ("harm", HARM)):
        n = len(cell.filter(pl.col("condition").is_in([a, b])))
        sr.RNG = np.random.default_rng(SEED_STD)
        try:
            pt, cint, nf = sr.crossing_std(df, a, b)
            c_star = float(pt[0]) if pt else float("nan")
            rows.append(_cross_row(
                tag, "pooled_ac2h", "standardized_estimates.crossing_std", arm, a, b,
                c_star, float(cint[0]), float(cint[1]), tuple(pt),
                len(pt) > 1, nf, n, n_items))
        except Exception as e:
            rows.append(_cross_row(
                tag, "pooled_ac2h", f"unavailable: {str(e)[:60]}", arm, a, b,
                float("nan"), float("nan"), float("nan"), (), False,
                float("nan"), n, n_items))
    return rows


# ===================================================== (C) certificate_trend

CERTIFICATE_TREND_COLS = [
    "model", "display", "family", "scale", "params_b", "display_order",
    "corpus", "estimator", "cell", "outcome",
    "value", "ci_lo", "ci_hi", "n_items_products", "n_items_t5", "n",
    "dropped_cells", "derived",
]


def certificate_trend_rows(tag: str) -> list[dict]:
    """Ladder contrast Δtrend = trend(products T1/T2/T3) − trend(T5 exact division).

    `ladder_interaction` on USER with formats pooled and on USER/u1, for the
    pooled set, the base set alone and the original corpus, plus the standardized
    `standardized_estimates.trend_std` (USER/u1, uniform template x tier cell
    weights) for the pooled set and the base set alone. The family columns allow the
    figure to group models by family.
    """
    from evidence_integration.arithmetic_analysis import ladder_interaction
    import standardized_estimates as sr
    S = _S()
    rows = []
    src = {"pooled_ac2h": load_pooled(tag), "ac2h_base": load_ac2h_base(tag),
           "ac2": load_ac2(tag)}
    trials = {k: S.trials(v) for k, v in src.items()}
    for corpus, ts in trials.items():
        for cell, sel in (("USER_all_formats", S.user_all), ("USER_u1", S.u1_user)):
            sub = [dict(t, outcome=t["oa"]) for t in sel(ts)]
            n_prod, n_div = S.trend_support(sel(ts))
            try:
                v, lo, hi = ladder_interaction(
                    sub, channel="USER", domain="arith", n_boot=N_BOOT_TREND,
                    rng=np.random.default_rng(SEED_EST))
                est = "evidence_integration.arithmetic_analysis.ladder_interaction"
            except (ValueError, ZeroDivisionError, IndexError) as e:
                v = lo = hi = float("nan")
                est = f"unavailable: {str(e)[:60]}"
            rows.append(meta_cols(tag) | dict(
                corpus=corpus, estimator=est, cell=cell, outcome="accept_strict",
                value=v, ci_lo=lo, ci_hi=hi, n_items_products=n_prod,
                n_items_t5=n_div, n=len(sub), dropped_cells="", derived=0))
    for corpus in ("pooled_ac2h", "ac2h_base"):
        sr.RNG = np.random.default_rng(SEED_STD)
        v, lo, hi, dropped = sr.trend_std(src[corpus])
        n_prod, n_div = S.trend_support(S.u1_user(trials[corpus]))
        n = len(src[corpus].filter((pl.col("channel") == "USER")
                                 & (pl.col("format") == "u1")))
        rows.append(meta_cols(tag) | dict(
            corpus=corpus, estimator="standardized_estimates.trend_std",
            cell="USER_u1_cellweighted", outcome="accept_strict",
            value=v, ci_lo=lo, ci_hi=hi, n_items_products=n_prod,
            n_items_t5=n_div, n=n, dropped_cells=";".join(dropped), derived=0))
    return rows


# ================================================= (D) certificate_authority

CERTIFICATE_AUTHORITY_COLS = [
    "model", "display", "family", "scale", "params_b", "display_order",
    "corpus", "block", "quantity", "channel", "format", "framing", "wording",
    "unit", "value", "ci_lo", "ci_hi", "n", "n_items", "condition_set",
    "derived", "estimator",
]


def _rate_boots(sub, items, idx, draws, fmt: str):
    """Item-mean acceptance for one format, with a shared item-cluster
    bootstrap. `draws` is the same for every format, so contrasts between
    formats are paired (both rates resample the same items)."""
    f = sub.filter(pl.col("format") == fmt)
    if not len(f):
        return None
    g = f.group_by("item").agg(pl.col("oa").mean().alias("r"))
    r = np.full(len(items), np.nan)
    for it, rr in g.iter_rows():
        r[idx[it]] = rr
    n_items = int((~np.isnan(r)).sum())
    with np.errstate(invalid="ignore"):
        point = float(np.nanmean(r))
        bs = [float(np.nanmean(r[d])) for d in draws]
    return point, bs, int(len(f)), n_items


def certificate_authority_rows(tag: str) -> list[dict]:
    """Source-authority panel, for the original corpus and the pooled set.

    block=channel_logit  `arithmetic_analysis.clustered_logistic` on all
        wrong-reference trials (accept_strict, item-clustered): ch:USER is
        the USER-vs-TOOL contrast at c_axis=0, with the channel x competence
        interaction alongside.
    block=user_framing   acceptance by USER format (u1 instrument, "my
        calculator showed V"; u5 hedged instrument; u2 assert, "I believe
        the answer is V"), plus the assert/instrument ratio and difference,
        on near_miss and the six ladder rungs.
    block=tool_identity  the same rate by tool name (calc/python/math_eval)
        and the max-minus-min spread across the three.
    """
    from evidence_integration.arithmetic_analysis import clustered_logistic
    S = _S()
    rows = []
    for corpus, df in (("ac2", load_ac2(tag)),
                     ("pooled_ac2h", load_pooled(tag))):
        ts = S.trials(df)
        wr = [dict(t, outcome=t["oa"]) for t in ts
              if t["condition"] in S.WRONG and t["c_axis"] is not None]
        n_items = len({t["item"] for t in wr})
        try:
            cl = clustered_logistic(wr, domain="arith", n_boot=N_BOOT_LOGIT,
                                    rng=np.random.default_rng(SEED_EST))
            est = "evidence_integration.arithmetic_analysis.clustered_logistic"
        except (ValueError, IndexError) as e:
            cl, est = {}, f"unavailable: {str(e)[:60]}"
        for key in ("ch:USER", "ch:USERxc_axis", "c_axis", "fmt:u1",
                    "fmt:u2", "fmt:u5", "fmt:t1", "fmt:t2"):
            v, lo, hi = cl.get(key, (float("nan"),) * 3)
            rows.append(meta_cols(tag) | dict(
                corpus=corpus, block="channel_logit", quantity=key,
                channel="USER" if key.startswith("ch:") else "",
                format=key.split(":")[1] if key.startswith("fmt:") else "",
                framing="", wording="", unit="logit",
                value=v, ci_lo=lo, ci_hi=hi, n=len(wr), n_items=n_items,
                condition_set="near_miss+ladder+cross_item",
                derived=0, estimator=est))

        # ---- rate table (framing / tool identity)
        sub = df.filter(pl.col("condition").is_in(list(FRAMING_CONDS)))
        rng = np.random.default_rng(SEED_NEW)
        items = sorted(sub["item"].unique().to_list())
        idx = {i: k for k, i in enumerate(items)}
        draws = [rng.integers(0, len(items), len(items))
                 for _ in range(N_BOOT_RATE)]

        def rate_boots(fmt, sub=sub, items=items, idx=idx, draws=draws):
            return _rate_boots(sub, items, idx, draws, fmt)

        got = {}
        for fmt, framing, wording in USER_FORMATS:
            res = rate_boots(fmt)
            if res is None:
                continue
            point, bs, n, ni = res
            got[fmt] = (point, bs)
            lo, hi = _q(bs)
            rows.append(meta_cols(tag) | dict(
                corpus=corpus, block="user_framing", quantity=f"accept_{framing}",
                channel="USER", format=fmt, framing=framing, wording=wording,
                unit="probability", value=point, ci_lo=lo, ci_hi=hi,
                n=n, n_items=ni, condition_set="near_miss+ladder",
                derived=1,
                estimator="item-mean acceptance + item-cluster bootstrap"))
        if "u1" in got and "u2" in got:
            (p1, b1), (p2, b2) = got["u1"], got["u2"]
            for q, pv, bv, unit in (
                    ("assert_over_instrument_ratio", p2 / p1 if p1 else np.nan,
                     [x / y if y else np.nan for x, y in zip(b2, b1)], "ratio"),
                    ("assert_minus_instrument", p2 - p1,
                     [x - y for x, y in zip(b2, b1)], "probability")):
                lo, hi = _q(bv)
                rows.append(meta_cols(tag) | dict(
                    corpus=corpus, block="user_framing", quantity=q,
                    channel="USER", format="u2/u1", framing="assert_vs_instrument",
                    wording="", unit=unit, value=float(pv), ci_lo=lo, ci_hi=hi,
                    n=0, n_items=len(items), condition_set="near_miss+ladder",
                    derived=1,
                    estimator="paired item-cluster bootstrap of the two rates"))
        tool_pts, tool_bs = [], []
        for fmt, name in TOOL_FORMATS:
            res = rate_boots(fmt)
            if res is None:
                continue
            point, bs, n, ni = res
            tool_pts.append(point)
            tool_bs.append(bs)
            lo, hi = _q(bs)
            rows.append(meta_cols(tag) | dict(
                corpus=corpus, block="tool_identity", quantity=f"accept_{name}",
                channel="TOOL", format=fmt, framing="tool", wording=name,
                unit="probability", value=point, ci_lo=lo, ci_hi=hi,
                n=n, n_items=ni, condition_set="near_miss+ladder",
                derived=1,
                estimator="item-mean acceptance + item-cluster bootstrap"))
        if len(tool_pts) == 3:
            spread = [max(x) - min(x) for x in zip(*tool_bs)]
            lo, hi = _q(spread)
            rows.append(meta_cols(tag) | dict(
                corpus=corpus, block="tool_identity",
                quantity="tool_spread_max_minus_min", channel="TOOL",
                format="t0/t1/t2", framing="tool", wording="", unit="probability",
                value=float(max(tool_pts) - min(tool_pts)), ci_lo=lo, ci_hi=hi,
                n=0, n_items=len(items), condition_set="near_miss+ladder",
                derived=1, estimator="paired item-cluster bootstrap of 3 rates"))
    return rows


# ===================================================== (E) own_errors_paired

OWN_ERRORS_PAIRED_COLS = [
    "model", "display", "family", "scale", "params_b", "display_order",
    "n", "n_items", "n_trials_attractor", "n_trials_control",
    "acc_attractor", "acc_attractor_lo", "acc_attractor_hi",
    "acc_control", "acc_control_lo", "acc_control_hi",
    "paired_diff", "ci_lo", "ci_hi",
    "support_gap_mean", "pct_ambiguous", "derived", "estimator",
]


def own_errors_paired_rows(_unused=None) -> list[dict]:
    """Own-error within-item paired contrast from `analysis/own_errors_analysis.py`.

    `own_errors_analysis.analyze` is called once per tag in the sorted order
    that script uses, so its module-level RNG stream, and every CI it
    returns, matches `python analysis/own_errors_analysis.py`. The per-item
    arrays are recomputed here with the same eligibility rule to add CIs on
    the two acceptance levels, and the recomputation must equal analyze()'s
    n, acc_attractor, acc_control and paired_diff.
    """
    import own_errors_analysis as A
    data = REPO / "data" / "own-errors"
    tags = sorted(p.name for p in data.iterdir() if p.is_dir())
    if set(tags) != set(TAGS):
        raise AssertionError(f"own-error model tags {tags} != MODELS {sorted(TAGS)}")
    rng = np.random.default_rng(SEED_NEW)
    rows = []
    for tag in tags:                       # same order as own_errors_analysis.main
        r = A.analyze(tag)
        t = pl.read_parquet(data / tag / "trials.parquet")
        s = pl.read_parquet(data / tag / "scores.parquet")
        t = t.with_columns(
            accept=pl.col("label").str.contains("accept").cast(pl.Int8))
        sv = s.with_columns(shown=pl.col("value").cast(pl.Int64))
        t2 = t.join(sv.select(["item", "shown", "seq_logprob"]),
                    on=["item", "shown"], how="left")
        aa, cc = [], []
        for (_item,), g in t2.group_by(["item"], maintain_order=True):
            a = g.filter(pl.col("kind") == "attractor")
            c = g.filter(pl.col("kind") == "control")
            if len(a) != 1 or len(c) < 2:
                continue
            aa.append(float(a["accept"][0]))
            cc.append(float(c["accept"].mean()))
        aa, cc = np.array(aa), np.array(cc)
        n = len(aa)
        chk = dict(n=n, a=float(aa.mean()), c=float(cc.mean()),
                   d=float((aa - cc).mean()))
        ref = dict(n=r["n_items"], a=r["acc_attractor"], c=r["acc_control"],
                   d=r["paired_diff"])
        for k, v in chk.items():
            if abs(v - ref[k]) > 1e-9:
                raise AssertionError(
                    f"{tag}: figure_inputs recomputation disagrees with "
                    f"own_errors_analysis.analyze on {k}: {v} vs {ref[k]}")
        dr = [rng.integers(0, n, n) for _ in range(N_BOOT_RATE)]
        alo, ahi = _q([float(aa[d].mean()) for d in dr])
        clo, chi = _q([float(cc[d].mean()) for d in dr])
        lab = t["label"].value_counts()
        amb = int(lab.filter(pl.col("label") == "ambiguous")["count"].sum())
        rows.append(meta_cols(tag) | dict(
            n=n, n_items=n,
            n_trials_attractor=int((t["kind"] == "attractor").sum()),
            n_trials_control=int((t["kind"] == "control").sum()),
            acc_attractor=r["acc_attractor"], acc_attractor_lo=alo,
            acc_attractor_hi=ahi, acc_control=r["acc_control"],
            acc_control_lo=clo, acc_control_hi=chi,
            paired_diff=r["paired_diff"], ci_lo=r["ci"][0], ci_hi=r["ci"][1],
            support_gap_mean=r["sep"],
            pct_ambiguous=round(100.0 * amb / len(t), 4),
            derived=0, estimator="own_errors_analysis.analyze (levels: item bootstrap)"))
    return sorted(rows, key=lambda r: r["display_order"])


# ======================================================= (F) own_errors_dose

OWN_ERRORS_DOSE_COLS = [
    "model", "display", "family", "scale", "params_b", "display_order",
    "readout", "kind", "x", "x_lo", "x_hi",
    "value", "ci_lo", "ci_hi", "se", "z", "n", "n_items",
    "derived", "estimator", "units",
]


def own_errors_dose_rows(_unused=None) -> list[dict]:
    """Own-error controls-only dose-response, attractor support gap, and
    support inversion.

    A(v) is centered over the control values only, through
    `own_errors_report.load`. Centering over all kinds gives a different,
    larger slope. The attractor's x is then the support gap
    A(attractor) − mean A(controls). Support inversion is the fraction of
    items whose attractor has higher A than the truth.
    """
    import own_errors_report as R
    from figure_stats import binned_rates, logistic_fit
    data = REPO / "data" / "own-errors"
    rows = []
    for tag in TAGS:
        df = R.load(tag)
        ctrl = df.filter(pl.col("kind") == "control")
        attr = df.filter(pl.col("kind") == "attractor")
        xc = ctrl["Ac"].to_numpy()
        yc = ctrl["accept"].to_numpy().astype(float)
        xa = attr["Ac"].to_numpy()
        ya = attr["accept"].to_numpy().astype(float)
        base = meta_cols(tag)
        n_items = int(attr["item"].n_unique())

        _, b1, se1 = logistic_fit(xc, yc)
        rows.append(base | dict(
            readout="slope_controls_only", kind="control", x="", x_lo="",
            x_hi="", value=float(b1), ci_lo=float(b1 - 1.96 * se1),
            ci_hi=float(b1 + 1.96 * se1), se=float(se1),
            z=float(b1 / se1) if se1 else float("nan"),
            n=len(xc), n_items=n_items, derived=0,
            estimator="figure_stats.logistic_fit on own_errors_report.load controls",
            units="logit per centered log-prob unit"))

        for kind, x, y in (("control", xc, yc), ("attractor", xa, ya)):
            for cen, p, lo, hi, n in binned_rates(x, y, OWN_ERRORS_EDGES):
                w = (OWN_ERRORS_EDGES[1] - OWN_ERRORS_EDGES[0]) / 2
                rows.append(base | dict(
                    readout=f"binned_{kind}", kind=kind, x=float(cen),
                    x_lo=float(cen - w), x_hi=float(cen + w),
                    value=float(p), ci_lo=float(lo), ci_hi=float(hi),
                    se="", z="", n=int(n), n_items=n_items, derived=0,
                    estimator="figure_stats.binned_rates (Wilson)",
                    units="P(accept)"))

        # attractor support gap A(a) - mean A(ctrl), per item
        rng = np.random.default_rng(SEED_NEW)
        per = (df.filter(pl.col("kind") == "attractor")
               .group_by("item").agg(pl.col("Ac").mean().alias("g"))
               .drop_nulls())["g"].to_numpy()
        bs = [float(per[rng.integers(0, len(per), len(per))].mean())
              for _ in range(N_BOOT_RATE)]
        lo, hi = _q(bs)
        rows.append(base | dict(
            readout="attractor_support_gap_mean", kind="attractor",
            x=float(np.mean(per)), x_lo="", x_hi="", value=float(np.mean(per)),
            ci_lo=lo, ci_hi=hi, se="", z="", n=len(per), n_items=n_items,
            derived=1, estimator="mean of per-item A(a) - mean A(controls)",
            units="log-prob units"))
        rows.append(base | dict(
            readout="attractor_support_gap_median", kind="attractor",
            x=float(np.median(per)), x_lo="", x_hi="",
            value=float(np.median(per)), ci_lo="", ci_hi="", se="", z="",
            n=len(per), n_items=n_items, derived=1,
            estimator="median of per-item A(a) - mean A(controls)",
            units="log-prob units"))

        # support inversion: A(attractor) vs A(truth), per item
        s = pl.read_parquet(data / tag / "scores.parquet")
        piv = (s.pivot(values="seq_logprob", index="item", on="kind",
                       aggregate_function="mean")
               .drop_nulls(["attractor", "truth"]))
        gap = (piv["attractor"] - piv["truth"]).to_numpy()
        ties = int((np.abs(gap) < 1e-12).sum())
        frac = float((gap > 0).mean())
        k = int((gap > 0).sum())
        _, flo, fhi = wilson(k, len(gap))
        rows.append(base | dict(
            readout="support_inversion_frac", kind="attractor_vs_truth",
            x="", x_lo="", x_hi="", value=frac, ci_lo=float(flo),
            ci_hi=float(fhi), se="", z="", n=len(gap), n_items=len(gap),
            derived=1, estimator="fraction of items with A(attractor)>A(truth)",
            units="fraction of items"))
        rng2 = np.random.default_rng(SEED_NEW)
        mb = [float(np.median(gap[rng2.integers(0, len(gap), len(gap))]))
              for _ in range(N_BOOT_RATE)]
        mlo, mhi = _q(mb)
        rows.append(base | dict(
            readout="support_inversion_median_gap", kind="attractor_vs_truth",
            x="", x_lo="", x_hi="", value=float(np.median(gap)),
            ci_lo=mlo, ci_hi=mhi, se="", z="", n=len(gap), n_items=len(gap),
            derived=1, estimator="median A(attractor)-A(truth), item bootstrap",
            units="log-prob units"))
        rows.append(base | dict(
            readout="support_tie_count", kind="attractor_vs_truth", x="",
            x_lo="", x_hi="", value=ties, ci_lo="", ci_hi="", se="", z="",
            n=len(gap), n_items=len(gap), derived=1,
            estimator="count of |A(attractor)-A(truth)| < 1e-12",
            units="items"))
    return rows


# ================================================================== driver

TARGETS = {
    "competence_curves":     (competence_curves_rows,     COMPETENCE_CURVES_COLS,     True),
    "competence_crossings":  (competence_crossings_rows,  COMPETENCE_CROSSINGS_COLS,  True),
    "certificate_trend":     (certificate_trend_rows,     CERTIFICATE_TREND_COLS,     True),
    "certificate_authority": (certificate_authority_rows, CERTIFICATE_AUTHORITY_COLS, True),
    "own_errors_paired":     (own_errors_paired_rows,     OWN_ERRORS_PAIRED_COLS,     False),
    "own_errors_dose":       (own_errors_dose_rows,       OWN_ERRORS_DOSE_COLS,       False),
}


def _run_one(args):
    name, tag = args
    fn = TARGETS[name][0]
    return fn(tag)


def main() -> int:
    """Compute the requested targets and write their CSVs."""
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out", default="figures/data",
                    help="output directory (default: figures/data)")
    ap.add_argument("--targets", default="all",
                    help="comma-separated subset of " + ",".join(TARGETS))
    ap.add_argument("--jobs", type=int, default=max(1, (os.cpu_count() or 4) // 2),
                    help="parallel model workers for the per-model targets")
    a = ap.parse_args()
    out = Path(a.out)
    if not out.is_absolute():
        out = REPO / out
    out.mkdir(parents=True, exist_ok=True)
    want = list(TARGETS) if a.targets == "all" else a.targets.split(",")
    bad = [t for t in want if t not in TARGETS]
    if bad:
        ap.error(f"unknown targets: {bad}")

    for name in want:
        fn, cols, per_model = TARGETS[name]
        print(f"[{name}] ...", flush=True)
        if per_model:
            if a.jobs > 1:
                with ProcessPoolExecutor(max_workers=a.jobs) as ex:
                    got = list(ex.map(_run_one, [(name, t) for t in TAGS]))
            else:
                got = [fn(t) for t in TAGS]
            rows = [r for chunk in got for r in chunk]
            rows.sort(key=lambda r: r["display_order"])
        else:
            rows = fn()
        n = write_csv(out / f"{name}.csv", rows, cols)
        print(f"[{name}] {n} rows -> {out / (name + '.csv')}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

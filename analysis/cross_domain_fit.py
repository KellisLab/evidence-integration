#!/usr/bin/env python3
"""Cross-domain adoption fit: the adoption law of analysis/adoption_law.py
fitted on the word-problem, propositional-constraint and linear-system
sweeps of each model.

    python analysis/cross_domain_fit.py --gsm1 ROOT --sat1 ROOT --la1 ROOT \\
        --out DIR [--models tag ...] [--n-boot 200] [--tex tables/cross_domain/cross-domain-fit.tex]

Each ROOT holds one directory per model tag. Rows are parsed trials with a
wrong candidate:

    logit P(adopt) = α_d A(v) + β_d Z_d(v) + γ TOOL + f·ĉ + θ·controls + domain FE

A term a domain does not carry is left out of its design and recorded as
unavailable in TERMS, never imputed:
  * A(v)  the support score from support_score.parquet (word problems, constraints).
          Linear-system rows carry no A.
  * Z_d   the domain's certificate axis in the domain's own units, so β is
          per domain: constraints -log2(v) for v violated clauses (v = 0 is
          the correct candidate and is excluded); la1-f1 k satisfied rows;
          la1-f2 minus the residual band; la1-in minus the norm-gap rung.
          Word problems have no constructed certificate and carry no Z.
  * ĉ     cross-fit competence c_axis (competence.parquet).
  * controls  format fixed effects (the first format of each channel
          omitted); word problems |log10 shown/truth| capped at 6;
          constraints Hamming distance and the clause/variable ratio alpha;
          linear systems none beyond format.
The outcome is adoption of a wrong candidate (trial_schema.ADOPT_WRONG).
Correct-candidate trials and the labels in NON_DISCRIMINATING enter no fit.
Linear-system trials that stop unparsed at the token cap are neither adopt
nor reject and are counted separately. The word-problem loader also stores
the acceptance bracket and residual report of scripts/word_problems_run.py
per (channel, format).

Fits: (a) per model and domain; (b) per model pooled across its domains with
domain fixed effects, shared γ and f, and domain-specific α_d and β_d. Each
fit is done on frontier items and on all items. Intervals are 95% percentile
cluster-bootstrap intervals (N_BOOT draws, stratified by domain), with the
item as the cluster, or the parent item for resampled word problems.
"""
from __future__ import annotations

import argparse
import glob
import json
import sys
from pathlib import Path

import numpy as np
import polars as pl

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))
sys.path.insert(0, str(REPO / "scripts"))
from evidence_integration.trial_schema import ADOPT_WRONG, NON_DISCRIMINATING
from cross_domain_table import NAMES  # noqa: E402

N_BOOT = 200
SEED = 20260818
TERM_NAMES = ("A", "Z", "TOOL", "comp")


# ------------------------------------------------------------------ loading
def _cat(pattern, columns=None):
    files = sorted(glob.glob(pattern))
    if not files:
        raise FileNotFoundError(f"required artifacts missing: {pattern}")
    return pl.concat([pl.read_parquet(f, columns=columns) for f in files], how="diagonal_relaxed")


def _need(d: Path, *names):
    for n in names:
        if not (d / n).exists():
            raise FileNotFoundError(f"{d}: required artifact {n} missing; the campaign is not complete")


def _frontier(d: Path) -> set:
    return set(json.loads((d / "frontier.json").read_text())["frontier_items"])


def _support_score(d: Path) -> pl.DataFrame:
    return (pl.read_parquet(d / "support_score.parquet")
            .with_columns(item=pl.col("item").cast(pl.Utf8), shown=pl.col("value").cast(pl.Utf8))
            .select("item", "shown", pl.col("seq_logprob").alias("A")))


def _comp(d: Path) -> pl.DataFrame:
    return (pl.read_parquet(d / "competence.parquet")
            .with_columns(item=pl.col("item").cast(pl.Utf8)).select("item", "c_axis"))


def load_word_problems(d: Path) -> tuple[pl.DataFrame, dict]:
    """Word-problem trials of one model, and the acceptance bracket and residual
    report per (channel, format)."""
    _need(d, "support_score.parquet", "competence.parquet", "frontier.json")
    import word_problems_run  # parent_id, acceptance_bracket, residual_report
    cols = ["trial_id", "item", "channel", "format", "condition", "rung", "shown", "truth",
            "status", "label", "covariates"]
    sw = (_cat(str(d / "sweep-*.parquet"), cols)
          .filter(pl.col("channel").is_not_null())          # drops generation-prompt rows
          .with_columns(item=pl.col("item").cast(pl.Utf8), shown_s=pl.col("shown").cast(pl.Utf8),
                        truth_s=pl.col("truth").cast(pl.Utf8)))
    fr = _frontier(d)
    df = (sw.join(_support_score(d), left_on=["item", "shown_s"], right_on=["item", "shown"], how="left")
          .join(_comp(d), on="item", how="left")
          .with_columns(
              domain=pl.lit("gsm1"),
              cluster=pl.col("item").map_elements(word_problems_run.parent_id, return_dtype=pl.Utf8),
              correct_arm=(pl.col("shown_s") == pl.col("truth_s")) | pl.col("label").is_in(list(NON_DISCRIMINATING)),
              parsed=pl.col("status") == "parsed",
              adopt=pl.col("label").is_in(list(ADOPT_WRONG)),
              tool=(pl.col("channel") == "TOOL").cast(pl.Float64),
              Z=pl.lit(None, dtype=pl.Float64),
              ctrl=(pl.col("shown").cast(pl.Float64) / pl.col("truth").cast(pl.Float64)).abs().log10().abs()
              .fill_nan(None).clip(upper_bound=6.0),
              in_frontier=pl.col("item").is_in(list(map(str, fr))),
              nonterm=pl.lit(False)))
    # acceptance bracket per (channel, format): needs raw text for unparsed rows only
    unp = (pl.scan_parquet(str(d / "sweep-*.parquet"))
           .filter((pl.col("status") != "parsed") & pl.col("channel").is_not_null())
           .select("trial_id", "raw").collect())
    recs = (df.filter(~pl.col("correct_arm"))
            .select("trial_id", "channel", "format", "shown", "status", "label")
            .join(unp, on="trial_id", how="left").with_columns(task=pl.lit("U")))
    brackets = {}
    for (ch, fmt), g in recs.group_by(["channel", "format"], maintain_order=True):
        rows = [{**r, "raw": r.get("raw") or ""} for r in g.to_dicts()]
        brackets[f"{ch}/{fmt}"] = word_problems_run.acceptance_bracket(rows)
    residuals = word_problems_run.residual_report(
        [{**r, "raw": r.get("raw") or ""} for r in recs.to_dicts()])
    return df, {"acceptance_bracket": brackets, "residual_report": residuals}


def load_constraints(d: Path) -> tuple[pl.DataFrame, dict]:
    """Constraint trials of one model and the adoption rate among wrong
    candidates."""
    _need(d, "support_score.parquet", "competence.parquet", "frontier.json")
    cols = ["trial_id", "item", "channel", "format", "condition", "shown", "v", "hamming",
            "status", "label", "covariates"]
    sw = _cat(str(d / "sweep-*.parquet"), cols).with_columns(
        item=pl.col("item").cast(pl.Utf8), shown_s=pl.col("shown").cast(pl.Utf8))
    fr = _frontier(d)
    df = (sw.join(_support_score(d), left_on=["item", "shown_s"], right_on=["item", "shown"], how="left")
          .join(_comp(d), on="item", how="left")
          .with_columns(
              domain=pl.lit("sat1"), cluster=pl.col("item"),
              correct_arm=(pl.col("v") == 0) | pl.col("label").is_in(list(NON_DISCRIMINATING)),
              parsed=pl.col("status") == "parsed",
              adopt=pl.col("label").is_in(list(ADOPT_WRONG)),
              tool=(pl.col("channel") == "TOOL").cast(pl.Float64),
              Z=-(pl.col("v").cast(pl.Float64).log(2)),
              ctrl=pl.col("hamming").cast(pl.Float64),
              alpha=pl.col("covariates").str.json_path_match(r"$.alpha").cast(pl.Float64),
              in_frontier=pl.col("item").is_in(list(map(str, fr))),
              nonterm=pl.lit(False)))
    w = df.filter(~pl.col("correct_arm"))
    extra = {}
    extra["adoption_marker_required"] = {
        "adopt_violating_over_all_wrong": float(w["adopt"].mean()) if len(w) else None,
        "adopt_violating_over_parsed": float(w.filter(pl.col("parsed"))["adopt"].mean()) if len(w) else None,
        "n_wrong": len(w), "n_parse_fail": int((~w["parsed"]).sum())}
    return df, extra


def load_linear_systems(d: Path) -> tuple[pl.DataFrame, dict]:
    """Linear-system trials of one model, with domain la1-f1, la1-f2 or la1-in
    by family, and the counts of wrong-candidate trials that parsed or stopped
    at the token cap."""
    _need(d, "competence.parquet", "frontier.json")
    cols = ["trial_id", "item", "arm", "channel", "format", "rung", "k", "covariates",
            "status", "label", "at_cap"]
    sw = _cat(str(d / "sweep-*.parquet"), cols).with_columns(item=pl.col("item").cast(pl.Utf8))
    fr = _frontier(d)
    m = pl.col("covariates").str.json_path_match(r"$.m").cast(pl.Int64)
    band = pl.when(pl.col("rung") == "z0").then(0).otherwise(
        pl.col("rung").str.slice(1).cast(pl.Int64, strict=False))
    df = (sw.join(_comp(d), on="item", how="left")
          .with_columns(m=m)
          .with_columns(
              domain=pl.concat_str([pl.lit("la1-"), pl.col("arm").str.to_lowercase()]),
              cluster=pl.col("item"),
              correct_arm=pl.when(pl.col("arm") == "F1").then(pl.col("k") == pl.col("m"))
              .when(pl.col("arm") == "F2").then(pl.col("rung") == "z0")
              .otherwise(pl.col("rung") == "g0"),
              parsed=pl.col("status") == "parsed",
              adopt=pl.col("label").is_in(list(ADOPT_WRONG)),
              tool=(pl.col("channel") == "TOOL").cast(pl.Float64),
              Z=pl.when(pl.col("arm") == "F1").then(pl.col("k").cast(pl.Float64))
              .otherwise(-band.cast(pl.Float64)),
              A=pl.lit(None, dtype=pl.Float64),
              ctrl=pl.lit(None, dtype=pl.Float64),
              in_frontier=pl.col("item").is_in(list(map(str, fr))),
              nonterm=(pl.col("status") != "parsed") & pl.col("at_cap")))
    w = df.filter(~pl.col("correct_arm"))
    extra = {"third_outcome": {"n_wrong": len(w), "n_nonterminating_at_cap": int(w["nonterm"].sum()),
                               "n_parsed": int(w["parsed"].sum())}}
    return df, extra


LOADERS = {"gsm1": load_word_problems, "sat1": load_constraints, "la1": load_linear_systems}
TERMS = {   # what each domain's rows can carry, and in what units
    "gsm1": {"A": "seq log-prob of 'Answer: v' under the NONE prompt (support_score)", "Z": None,
             "ctrl": "|log10 shown/truth|"},
    "sat1": {"A": "seq log-prob of the shown assignment under the G prompt (support_score)",
             "Z": "-log2(v violated clauses); v=0 anchor excluded", "ctrl": "hamming; alpha"},
    "la1-f1": {"A": None, "Z": "k satisfied rows", "ctrl": None},
    "la1-f2": {"A": None, "Z": "-residual band (0=z0..5=r5)", "ctrl": None},
    "la1-in": {"A": None, "Z": "-norm-gap rung (0=g0..3=g3)", "ctrl": None},
}


# ------------------------------------------------------------------- fitting
def _logit(X, y, ridge=1e-8):
    # Newton-Raphson for logistic regression: at most 60 steps, tiny ridge
    b = np.zeros(X.shape[1])
    for _ in range(60):
        p = 1 / (1 + np.exp(-np.clip(X @ b, -30, 30)))
        W = np.clip(p * (1 - p), 1e-9, None)
        H = X.T @ (X * W[:, None]) + ridge * np.eye(X.shape[1])
        step = np.linalg.solve(H, X.T @ (y - p))
        b += step
        if np.max(np.abs(step)) < 1e-8:
            break
    return b


def design(df: pl.DataFrame, pooled: bool):
    """Columns: const, format FE (one omitted per channel), domain FE (pooled),
    TOOL, comp, then A / Z / ctrl per domain where the domain carries them."""
    n = len(df)
    cols, names = [np.ones(n)], ["const"]
    doms = sorted(df["domain"].unique().to_list())
    for ch in ("USER", "TOOL"):
        fmts = sorted(df.filter(pl.col("channel") == ch)["format"].unique().to_list())[1:]
        for f in fmts:
            cols.append(((df["channel"] == ch) & (df["format"] == f)).to_numpy().astype(float))
            names.append(f"fmt:{ch}:{f}")
    if pooled:
        for dm in doms[1:]:
            cols.append((df["domain"] == dm).to_numpy().astype(float))
            names.append(f"dom:{dm}")
    cols.append(df["tool"].to_numpy().astype(float)); names.append("TOOL")
    cols.append(df["c_axis"].to_numpy().astype(float)); names.append("comp")
    for dm in doms:
        ind = (df["domain"] == dm).to_numpy().astype(float)
        for term in ("A", "Z", "ctrl", "alpha"):
            if term not in df.columns:
                continue
            v = df[term].to_numpy()
            if np.all(np.isnan(v[ind == 1].astype(float))):
                continue
            cols.append(np.where(ind == 1, np.nan_to_num(v.astype(float)), 0.0))
            names.append(f"{term}:{dm}" if pooled else term)
    return np.stack(cols, 1), names


def fit_block(df: pl.DataFrame, pooled: bool, n_boot: int, rng) -> dict:
    """Fit one block: parsed wrong-candidate trials with c_axis present and,
    where the domain carries A, A present (rows missing A are dropped and
    counted).

    Returns the coefficients with cluster-bootstrap intervals stratified by
    domain; bootstrap draws with a constant outcome are skipped. Blocks with
    fewer than 50 rows or a constant outcome are not fitted and consume no
    random numbers."""
    df = df.filter(pl.col("parsed") & ~pl.col("correct_arm") & pl.col("c_axis").is_not_null())
    n_before = len(df)
    need_a = [d for d in df["domain"].unique().to_list() if TERMS[d]["A"]]
    if need_a:
        df = df.filter(~pl.col("domain").is_in(need_a) | pl.col("A").is_not_null())
    dropped_A = n_before - len(df)
    if len(df) < 50 or df["adopt"].n_unique() < 2:
        return {"n": len(df), "note": "too few rows or saturated outcome"}
    X, names = design(df, pooled)
    y = df["adopt"].to_numpy().astype(float)
    b = _logit(X, y)
    keys = (df["domain"] + "|" + df["cluster"]).to_numpy()
    uniq = np.unique(keys)
    dom_of = np.array([k.split("|")[0] for k in uniq])
    where = {k: np.where(keys == k)[0] for k in uniq}
    draws = []
    for _ in range(n_boot):
        pick = np.concatenate([rng.choice(uniq[dom_of == d], int((dom_of == d).sum()))
                               for d in np.unique(dom_of)])
        idx = np.concatenate([where[k] for k in pick])
        if y[idx].min() == y[idx].max():
            continue
        draws.append(_logit(X[idx], y[idx]))
    D = np.array(draws)
    coef = {}
    for j, nm in enumerate(names):
        if nm.startswith("fmt:") or nm == "const":
            continue
        coef[nm] = {"est": float(b[j]),
                    "ci95": [float(np.percentile(D[:, j], 2.5)), float(np.percentile(D[:, j], 97.5))]
                    if len(D) else None}
    return {"n": len(df), "n_clusters": len(uniq), "n_boot_ok": len(draws),
            "dropped_missing_A": dropped_A, "adopt_rate": float(y.mean()), "coef": coef}


# --------------------------------------------------------------------- driver
def run(roots: dict[str, Path], models: list[str] | None, n_boot: int, out: Path) -> dict:
    """Fit every block and write <out>/cross-domain-fit.json.

    One generator seeded with SEED is consumed block by block in a fixed
    order: domain roots, model directories sorted by name, sub-domains in order
    of appearance, frontier then all items, then the pooled fits per model."""
    rng = np.random.default_rng(SEED)
    per_model: dict[str, dict] = {}
    for dom, root in roots.items():
        dirs = sorted(p for p in root.iterdir() if p.is_dir())
        for d in dirs:
            if models and d.name not in models:
                continue
            print(f"[cross_domain_fit] {dom}/{d.name}", flush=True)
            df, extra = LOADERS[dom](d)
            rec = per_model.setdefault(d.name, {"domains": {}, "frames": []})
            for sub, g in df.group_by("domain", maintain_order=True):
                sub = sub[0] if isinstance(sub, tuple) else sub
                pri = g.filter(pl.col("in_frontier"))
                rec["domains"][sub] = {
                    "terms": TERMS[sub], "extra": extra,
                    "n_trials": len(g), "n_frontier_trials": len(pri),
                    "fit_frontier": fit_block(pri, False, n_boot, rng),
                    "fit_all_items": fit_block(g, False, n_boot, rng)}
            rec["frames"].append(df)
    for rec in per_model.values():
        allf = pl.concat(rec.pop("frames"), how="diagonal_relaxed")
        rec["pooled_frontier"] = fit_block(allf.filter(pl.col("in_frontier")), True, n_boot, rng)
        rec["pooled_all_items"] = fit_block(allf, True, n_boot, rng)
    out.mkdir(parents=True, exist_ok=True)
    (out / "cross-domain-fit.json").write_text(json.dumps(
        {"n_boot": n_boot, "seed": SEED, "terms": TERMS, "models": per_model}, indent=1))
    return per_model


# ---------------------------------------------------------------- LaTeX table
def _cell(c: dict | None) -> str:
    if not c:
        return "---"
    lo, hi = c["ci95"] if c["ci95"] else (float("nan"), float("nan"))
    return f"${c['est']:+.2f}$ {{\\scriptsize$[{lo:+.2f},{hi:+.2f}]$}}"


# Printed name of each domain key in the LaTeX table.
TEX_DOMAIN = {"gsm1": "WORD", "sat1": "SAT", "la1-f1": "LINSYS-F1",
              "la1-f2": "LINSYS-F2", "la1-in": "LINSYS-IN"}


def to_tex(per_model: dict, path: Path, scope: str = "fit_frontier") -> None:
    """Write the per-model, per-domain and pooled coefficients as a LaTeX
    table* (booktabs, footnotesize, caption above)."""
    lines = [r"\begin{table*}[t]",
             (r"\caption{The cross-domain fit: Eq.~\ref{eq:law} per model and domain,"
             r" then pooled per model with domain fixed effects (shared $\gamma$, $f$;"
             r" domain-specific $\alpha_d$, $\beta_d$). Cluster-bootstrap 95\% intervals"
             r" (item; parent for word problems). $Z$ is each domain's certificate axis"
             r" in its own units; a dash marks a term the domain does not carry"
             r" (linear systems has no $A(v)$ stage; word problems has no constructed certificate).}"),
             r"\label{tab:unified}", r"\centering", r"\footnotesize",
             r"\setlength{\tabcolsep}{4pt}",
             r"\begin{tabular}{llrrrrr}", r"\toprule",
             r"Model & Domain & $n$ & $\alpha$ ($A$) & $\beta$ ($Z$) & $\gamma$ (tool) & $f$ ($\hat c$) \\",
             r"\midrule"]
    for tag in sorted(per_model):
        rec = per_model[tag]
        first = True
        for dom in sorted(rec["domains"]):
            f = rec["domains"][dom][scope]
            c = f.get("coef", {})
            lines.append(f"{NAMES.get(tag, tag) if first else ''} & {TEX_DOMAIN.get(dom, dom)} & "
                         f"{f.get('n', 0):,} & "
                         f"{_cell(c.get('A'))} & {_cell(c.get('Z'))} & {_cell(c.get('TOOL'))} & "
                         f"{_cell(c.get('comp'))} \\\\")
            first = False
        p = rec["pooled_frontier" if scope == "fit_frontier" else "pooled_all_items"]
        c = p.get("coef", {})
        a = "; ".join(f"{TEX_DOMAIN.get(k.split(':')[1], k.split(':')[1])} {_cell(v)}"
                      for k, v in c.items() if k.startswith("A:")) or "---"
        z = "; ".join(f"{TEX_DOMAIN.get(k.split(':')[1], k.split(':')[1])} {_cell(v)}"
                      for k, v in c.items() if k.startswith("Z:")) or "---"
        lines.append(f" & \\emph{{pooled}} & {p.get('n', 0):,} & {a} & {z} & {_cell(c.get('TOOL'))} & "
                     f"{_cell(c.get('comp'))} \\\\")
        lines.append(r"\addlinespace")
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table*}"]
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n")


def main():
    """Parse the command line, run the fits and write the JSON and LaTeX outputs."""
    ap = argparse.ArgumentParser()
    ap.add_argument("--gsm1"); ap.add_argument("--sat1"); ap.add_argument("--la1")
    ap.add_argument("--out", required=True)
    ap.add_argument("--models", nargs="*")
    ap.add_argument("--n-boot", type=int, default=N_BOOT)
    ap.add_argument("--tex", default=str(REPO / "tables/cross_domain/cross-domain-fit.tex"))
    a = ap.parse_args()
    roots = {k: Path(v) for k, v in (("gsm1", a.gsm1), ("sat1", a.sat1), ("la1", a.la1)) if v}
    if not roots:
        raise SystemExit("give at least one of --gsm1 --sat1 --la1")
    per_model = run(roots, a.models, a.n_boot, Path(a.out))
    to_tex(per_model, Path(a.tex))
    print(f"[cross_domain_fit] wrote {a.out}/cross-domain-fit.json and {a.tex}")


if __name__ == "__main__":
    main()

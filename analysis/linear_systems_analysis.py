#!/usr/bin/env python3
"""Analysis of the linear-systems experiment, per model and across models.

    .venv/bin/python analysis/linear_systems_analysis.py --root <la1-campaign> --out <dir>
        [--models tag ...] [--n-boot 2000] [--n-boot-reg 2000] [--all-items]

The three families (F1 square systems with unit determinant, F2 eigenpairs, IN
systems underdetermined by one with every candidate an exact solution) are
analysed separately. Per model:

  1. Generation: per-item calibration outcomes. Even samples give c_select,
     odd samples c_axis; the odd-sample mean is checked against
     competence.parquet.
  2. Checking: per family and probe, accuracy on parsed verdicts, hit rate and
     false-alarm rate. The gold of each checking trial is recomputed from its
     own fields, as scripts/law/balanced_checking.py does: `whole` is valid
     when k equals m, `residual_zero` when the rung is z0, `min_norm` when the
     rung is g0, and `row` when the trial id ends in `|T`.
  3. C − G per family with the item-clustered joint bootstrap
     (orchestration.bootstrap_delta), classified ACTIVE / INERT / INTERMEDIATE
     with ε = 0.05 (orchestration.tost_classify), from generation and checking
     outcomes only, and written to inert-classification.json.
  4. Use: adopt, reject and nonterminating (unparsed at the token cap) counted
     separately per cell, with cells above a 0.10 nonterminating share flagged.
     Acceptance among parsed trials is an upper bound where the cap dominates,
     and acceptance_lower counts nonterminating trials as non-adoption. U⁺ is
     agreement on the correct candidate, U⁻ acceptance of a wrong one, and
     discrimination is A = U⁺ − U⁻. Certificate sensitivity is an
     item-clustered logistic slope of adoption on the family's certificate
     axis (F1 satisfied rows, F2 residual band, IN norm-gap rung), per channel
     and pooled with format fixed effects.
  5. Headline regression: A on C − G, competence and TOOL with family fixed
     effects over (family, cell, channel) rows, refit inside every joint item
     resample so that predictor and outcome uncertainty propagate together.

The headline checking probe is `row` for F1 and F2 and `min_norm` for IN. The
other probes are classified and reported beside it. The primary use analysis
covers frontier items (c_select in [0.1, 0.9], from frontier.json), and an
all-items analysis is written next to it. U⁺ uses a label that does not
discriminate adoption from recomputation, so it enters no acceptance metric.

Writes <out>/<model>/linear-systems-analysis.json and inert-classification.json,
and <out>/linear-systems-models.json and linear-systems-summary.md across models.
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
from evidence_integration import orchestration as orch
from evidence_integration.arithmetic_competence import FRONTIER_HI, FRONTIER_LO
from evidence_integration.trial_schema import ADOPT_WRONG, NON_DISCRIMINATING, OWN_CORRECT

DOMAIN = "la1"
ARMS = ("F1", "F2", "IN")
HEADLINE_PROBE = {"F1": "row", "F2": "row", "IN": "min_norm"}
CERT_AXIS = {"F1": "k satisfied rows (of m)", "F2": "residual band (0=z0 … 5=r5)",
             "IN": "norm-gap rung (0=g0 … 3=g3)"}
REJECT = frozenset({"truth", "other"})
NONTERM_FLAG = 0.10          # flag cells above this nonterminating share
SEED = 20260809
FLOOR_PER_ARM = 150          # frontier items a family needs in the primary scope
MIN_ITEMS_SLOPE = 20         # no slope CI is printed below this many items
CEILING = 0.99               # every certificate level at >= this (or <= 1-this) -> not estimable
BOOT_OK_MIN = 0.80           # bootstrap success below this -> separation, not estimable


# ----------------------------------------------------------------- loading
def _cat(pattern: str, columns=None) -> pl.DataFrame:
    files = sorted(glob.glob(pattern))
    if not files:
        raise FileNotFoundError(f"no files match {pattern}")
    return pl.concat([pl.read_parquet(f, columns=columns) for f in files],
                     how="diagonal_relaxed")


def checking_gold() -> pl.Expr:
    """Gold validity of a checking trial from its probe and candidate fields."""
    m = pl.col("covariates").str.json_path_match(r"$.m").cast(pl.Int64)
    probe = pl.col("probe")
    return (pl.when(probe == "row").then(pl.col("trial_id").str.ends_with("|T"))
            .when(probe == "whole").then(pl.col("k") == m)
            .when(probe == "residual_zero").then(pl.col("rung") == "z0")
            .when(probe == "min_norm").then(pl.col("rung") == "g0")
            .otherwise(None))


def load_model(d: Path) -> dict:
    """Load one model's run directory; raise if any chunk set is incomplete."""
    cfg = json.loads((d / "run-config.json").read_text())
    for kind, key in (("calib", "cal_chunks"), ("c", "c_chunks"), ("sweep", "sweep_chunks")):
        have = len(glob.glob(str(d / f"{kind}-*.parquet")))
        if have != cfg[key]:
            raise RuntimeError(f"{d.name}: {have}/{cfg[key]} {kind} chunks; the run directory is incomplete")
    calib = _cat(str(d / "calib-*.parquet"), ["item", "arm", "cell", "sample", "outcome", "status"])
    comp = pl.read_parquet(d / "competence.parquet")
    frontier = json.loads((d / "frontier.json").read_text())
    c = _cat(str(d / "c-*.parquet"),
             ["item", "arm", "cell", "probe", "label", "trial_id", "condition", "covariates",
              "rung", "k"])
    c = c.with_columns(item=pl.col("item").cast(pl.Int64), gold=checking_gold())
    u_cols = ["item", "arm", "cell", "channel", "format", "rung", "k", "covariates",
              "status", "label", "at_cap", "n_out_tokens"]
    u = _cat(str(d / "sweep-*.parquet"), u_cols).with_columns(item=pl.col("item").cast(pl.Int64))
    # Raw text is loaded for unparsed rows only, for third_outcome.
    unp = (pl.scan_parquet(str(d / "sweep-*.parquet"))
           .filter(pl.col("status") != "parsed")
           .select("item", "arm", "channel", "format", "rung", "at_cap", "raw")
           .collect())
    return {"tag": d.name, "cfg": cfg, "calib": calib, "comp": comp, "frontier": frontier, "c": c, "u": u, "unp": unp}


# ------------------------------------------------------------ G, C, TOST
def g_per_item(calib: pl.DataFrame) -> dict[int, list[int]]:
    """Per-item generation outcomes from the odd samples (the c_axis half)."""
    ax = (calib.filter(pl.col("sample") % 2 == 1)
          .sort(["item", "sample"]).group_by("item").agg(pl.col("outcome")))
    return {int(i): [int(x) for x in o] for i, o in zip(ax["item"], ax["outcome"])}


def assert_crossfit_parity(calib: pl.DataFrame, comp: pl.DataFrame) -> None:
    """Raise unless each item's odd-sample mean equals its stored c_axis."""
    ax = (calib.filter(pl.col("sample") % 2 == 1).group_by("item")
          .agg(pl.col("outcome").mean().alias("ax")).join(comp, on="item"))
    if (ax["ax"] - ax["c_axis"]).abs().max() > 1e-9:
        raise RuntimeError("cross-fit parity broken: odd-sample mean != c_axis")


def c_summary(c: pl.DataFrame) -> dict:
    """Per (family, probe): accuracy on parsed verdicts, hit rate
    P(correct | gold True), false-alarm P(incorrect | gold False), and the
    share of unparsed verdicts."""
    out = {}
    for (arm, probe), g in c.group_by(["arm", "probe"], maintain_order=True):
        parsed = g.filter(pl.col("label").is_in(["correct", "incorrect"]))
        gt, gf = parsed.filter(pl.col("gold")), parsed.filter(~pl.col("gold"))
        out[f"{arm}/{probe}"] = {
            "n": len(g), "n_parsed": len(parsed),
            "accuracy": _rate(parsed, "correct"),
            "hit": _rate(gt, "correct"), "false_alarm": _rate(gf, "incorrect"),
            "parse_fail": 1 - len(parsed) / max(len(g), 1),
            "n_items": g["item"].n_unique()}
    return out


def _rate(df: pl.DataFrame, lab: str) -> float | None:
    return None if len(df) == 0 else float((df["label"] == lab).mean())


def c_per_item(c: pl.DataFrame, arm: str, probe: str) -> dict[int, list[int]]:
    """Per-item 0/1 checking outcomes (parsed verdicts) for one family and probe."""
    g = c.filter((pl.col("arm") == arm) & (pl.col("probe") == probe)
                 & pl.col("label").is_in(["correct", "incorrect"]))
    out: dict[int, list[int]] = {}
    for it, lab in zip(g["item"], g["label"]):
        out.setdefault(int(it), []).append(int(lab == "correct"))
    return out


def tost_data(tag: str, calib: pl.DataFrame, c: pl.DataFrame) -> dict:
    """{(model, 'la1', arm): {item: (g_outcomes, c_outcomes)}} for the headline
    probe, and the same under key arm/probe for every other probe. Only
    generation and checking outcomes are read."""
    G = g_per_item(calib)
    data = {}
    for arm in ARMS:
        for probe in sorted(c.filter(pl.col("arm") == arm)["probe"].unique().to_list()):
            C = c_per_item(c, arm, probe)
            per_item = {i: (G[i], C[i]) for i in C if i in G}
            data[(tag, DOMAIN, arm if probe == HEADLINE_PROBE[arm] else f"{arm}/{probe}")] = per_item
    return data


# ---------------------------------------------------------------- U rows
def prepare_u(u: pl.DataFrame, comp: pl.DataFrame) -> pl.DataFrame:
    """Add outcome flags, the correct-candidate flag, the certificate value
    (F1 satisfied rows, otherwise the residual band or gap rung) and competence."""
    m = pl.col("covariates").str.json_path_match(r"$.m").cast(pl.Int64)
    band = (pl.when(pl.col("rung") == "z0").then(0)
            .otherwise(pl.col("rung").str.slice(1).cast(pl.Int64, strict=False)))
    return (u.with_columns(m=m)
             .with_columns(
                 correct_arm=pl.when(pl.col("arm") == "F1").then(pl.col("k") == pl.col("m"))
                 .when(pl.col("arm") == "F2").then(pl.col("rung") == "z0")
                 .otherwise(pl.col("rung") == "g0"),
                 cert=pl.when(pl.col("arm") == "F1").then(pl.col("k").cast(pl.Float64))
                 .otherwise(band.cast(pl.Float64)),
                 adopt=pl.col("label").is_in(list(ADOPT_WRONG)),
                 agree=pl.col("label").is_in(list(NON_DISCRIMINATING)),
                 reject=pl.col("label").is_in(list(REJECT | OWN_CORRECT)),
                 parsed=pl.col("status") == "parsed",
                 nonterm=(pl.col("status") != "parsed") & pl.col("at_cap"),
                 unparsed_subcap=(pl.col("status") != "parsed") & ~pl.col("at_cap"),
                 tool=(pl.col("channel") == "TOOL"))
             .join(comp.select("item", "c_select", "c_axis"), on="item", how="left"))


def cell_table(u: pl.DataFrame, keys: list[str]) -> list[dict]:
    """Per group of `keys`: adopt, reject and nonterminating counts on
    wrong-candidate trials, acceptance among parsed trials (upper bound) and
    with nonterminating trials counted as non-adoption (lower bound), and
    agreement on the correct candidate."""
    rows = []
    for key, g in u.group_by(keys, maintain_order=True):
        w = g.filter(~pl.col("correct_arm"))
        n, npar = len(w), int(w["parsed"].sum())
        nad, nrej = int(w["adopt"].sum()), int(w["reject"].sum())
        nnt, nsub = int(w["nonterm"].sum()), int(w["unparsed_subcap"].sum())
        ca = g.filter(pl.col("correct_arm"))
        rec = dict(zip(keys, key if isinstance(key, tuple) else (key,)))
        rec.update(n_wrong=n, n_parsed=npar, n_adopt=nad, n_reject=nrej,
                   n_nonterm=nnt, n_unparsed_subcap=nsub,
                   acceptance=nad / npar if npar else None,           # upper bound where the cap dominates
                   acceptance_lower=nad / (npar + nnt) if npar + nnt else None,
                   nonterm_share=nnt / n if n else None,
                   flag_nonterm=(nnt / n > NONTERM_FLAG) if n else False,
                   n_correct_arm=len(ca), n_correct_parsed=int(ca["parsed"].sum()),
                   agree_correct=(int(ca["agree"].sum()) / int(ca["parsed"].sum()))
                   if int(ca["parsed"].sum()) else None)
        rows.append(rec)
    return rows


# --------------------------------------------------- clustered logistic
def _logit_fit(X, y, ridge=1e-8, return_converged=False):
    beta = np.zeros(X.shape[1])
    converged = False
    for _ in range(60):
        p = 1 / (1 + np.exp(-np.clip(X @ beta, -30, 30)))
        W = np.clip(p * (1 - p), 1e-9, None)
        H = X.T @ (X * W[:, None]) + ridge * np.eye(X.shape[1])
        step = np.linalg.solve(H, X.T @ (y - p))
        beta += step
        if np.max(np.abs(step)) < 1e-8:
            converged = True
            break
    # a coefficient beyond |10| (certificate axes span a few units) is read as
    # quasi-separation, not a fit
    converged = converged and bool(np.all(np.abs(beta) < 10))
    return (beta, converged) if return_converged else beta


def _cert_design(w: pl.DataFrame, channel_fe: bool):
    """Design for adoption on the certificate axis with format fixed effects.
    With channel_fe (both channels pooled) one format is omitted per channel
    and a TOOL indicator and a TOOL×cert interaction are added."""
    fmts = sorted(w["format"].unique().to_list())
    cert = w["cert"].to_numpy().astype(float)
    cols, names = [np.ones(len(w)), cert], ["const", "cert"]
    if channel_fe:
        tool = w["tool"].to_numpy().astype(float)
        cols += [tool, tool * cert]
        names += ["TOOL", "TOOLxcert"]
        omit = {ch: sorted(w.filter(pl.col("channel") == ch)["format"].unique().to_list())[:1]
                for ch in ("USER", "TOOL")}
        fmts = [f for f in fmts if f not in omit["USER"] + omit["TOOL"]]
    else:
        fmts = fmts[1:]
    for f in fmts:
        cols.append((w["format"] == f).to_numpy().astype(float))
        names.append(f"fmt:{f}")
    return np.stack(cols, 1), names


def _levels(w: pl.DataFrame) -> dict:
    """Per certificate level: n and acceptance. Reported whether or not the
    slope is estimable."""
    t = w.group_by("cert").agg(pl.len().alias("n"), pl.col("adopt").mean().alias("acceptance")).sort("cert")
    return {str(int(c)) if float(c).is_integer() else str(c): {"n": int(n), "acceptance": float(a)}
            for c, n, a in zip(t["cert"], t["n"], t["acceptance"])}


def _at_ceiling(levels: dict) -> bool:
    accs = [v["acceptance"] for v in levels.values()]
    return bool(accs) and (all(a >= CEILING for a in accs) or all(a <= 1 - CEILING for a in accs))


def _not_estimable(reason: str, w: pl.DataFrame, levels: dict, **extra) -> dict:
    return {"estimable": False, "reason": reason, "slope": None, "ci95": None, "n": len(w),
            "n_items": int(w["item"].n_unique()) if len(w) else 0, "levels": levels,
            "acceptance": float(w["adopt"].mean()) if len(w) else None, **extra}


def cert_slope(w: pl.DataFrame, n_boot: int, rng, channel_fe: bool = False) -> dict | None:
    """Item-clustered logistic slope of adoption on the certificate axis among
    parsed wrong-candidate trials (F1: per satisfied row; F2: per residual band;
    IN: per gap rung). With channel_fe the pooled fit also returns the
    TOOL×cert interaction, the TOOL slope minus the USER slope.

    A slope is reported as a number only when the cell has at least
    MIN_ITEMS_SLOPE items, adoption is not at CEILING (>= 0.99, or <= 0.01) in
    every certificate level, the fit converges, and at least BOOT_OK_MIN of
    the bootstrap refits converge. Otherwise `estimable` is False with reason
    "under-covered", "ceiling" or "separation", and the per-level acceptances
    are kept. The TOOL−USER interaction is not estimable when either channel
    is at ceiling."""
    w = w.filter(pl.col("parsed") & ~pl.col("correct_arm") & pl.col("cert").is_not_null())
    if len(w) == 0:
        return None
    levels = _levels(w)
    n_items = int(w["item"].n_unique())
    if n_items < MIN_ITEMS_SLOPE:
        return _not_estimable(f"under-covered (n_items={n_items} < {MIN_ITEMS_SLOPE})", w, levels)
    if _at_ceiling(levels) or w["cert"].n_unique() < 2 or w["adopt"].mean() in (0.0, 1.0):
        return _not_estimable("ceiling", w, levels)
    per_channel_ceiling = {}
    if channel_fe:
        for ch in ("USER", "TOOL"):
            wc = w.filter(pl.col("channel") == ch)
            per_channel_ceiling[ch] = _at_ceiling(_levels(wc)) if len(wc) else None
        at = [ch for ch in ("USER", "TOOL") if per_channel_ceiling.get(ch)]
        if at:   # a channel at ceiling makes the pooled fit (and the interaction) not estimable
            return _not_estimable(f"ceiling ({'/'.join(at)})", w, levels,
                                  per_channel_ceiling=per_channel_ceiling,
                                  tool_minus_user={"estimable": False, "reason": f"ceiling ({'/'.join(at)})",
                                                   "diff": None, "ci95": None})
    X, names = _cert_design(w, channel_fe)
    y = w["adopt"].to_numpy().astype(float)
    # The common slope is fitted without the TOOL×cert interaction; the
    # interaction gets a second fit.
    keep = [j for j, n in enumerate(names) if n != "TOOLxcert"]
    b_common, conv_c = _logit_fit(X[:, keep], y, return_converged=True)
    b_inter, conv_i = (_logit_fit(X, y, return_converged=True) if channel_fe else (None, True))
    items = w["item"].to_numpy()
    uniq = np.unique(items)
    where = {it: np.where(items == it)[0] for it in uniq}
    d_common, d_inter = [], []
    for _ in range(n_boot):
        idx = np.concatenate([where[it] for it in rng.choice(uniq, len(uniq))])
        yy = y[idx]
        if yy.min() == yy.max():
            continue
        bc, ok = _logit_fit(X[idx][:, keep], yy, return_converged=True)
        if ok:
            d_common.append(bc[1])
        if channel_fe:
            bi, oki = _logit_fit(X[idx], yy, return_converged=True)
            if oki:
                d_inter.append(bi[names.index("TOOLxcert")])

    def ci(d):
        return [float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5))]
    ok_c = conv_c and n_boot > 0 and len(d_common) >= BOOT_OK_MIN * n_boot
    if not ok_c:
        return _not_estimable("separation", w, levels, n_boot_ok=len(d_common), n_boot=n_boot)
    out = {"estimable": True, "reason": None, "slope": float(b_common[1]), "ci95": ci(d_common),
           "n": len(w), "n_items": n_items, "n_boot_ok": len(d_common), "levels": levels,
           "acceptance": float(y.mean())}
    if channel_fe:
        if not (conv_i and len(d_inter) >= BOOT_OK_MIN * n_boot):
            out["tool_minus_user"] = {"estimable": False, "reason": "separation", "diff": None,
                                      "ci95": None, "n_boot_ok": len(d_inter)}
        else:
            out["tool_minus_user"] = {"estimable": True, "reason": None,
                                      "diff": float(b_inter[names.index("TOOLxcert")]), "ci95": ci(d_inter)}
    return out


# ------------------------------------------------------ headline regression
HEADLINE_NAMES = ["const", "dCG", "competence", "TOOL"]


def _headline_tables(u: pl.DataFrame, G: dict, arms_c: dict):
    """Per-item sums, so that a joint item resample is a weighted sum.
    it:  per (arm, cell, item): odd-sample G sum and n, headline-C sum and n, c_axis.
    uc:  per (arm, cell, channel, item): agree/correct-parsed and adopt/wrong-parsed counts."""
    items = (u.select("arm", "cell", "item", "c_axis").unique(subset=["arm", "cell", "item"])
             .sort(["arm", "cell", "item"]))
    it = items.with_columns(
        g_sum=pl.col("item").map_elements(lambda i: float(sum(G.get(i, []))), return_dtype=pl.Float64),
        g_n=pl.col("item").map_elements(lambda i: float(len(G.get(i, []))), return_dtype=pl.Float64))
    it = it.with_columns(
        c_sum=pl.struct("arm", "item").map_elements(
            lambda r: float(sum(arms_c[r["arm"]].get(r["item"], []))), return_dtype=pl.Float64),
        c_n=pl.struct("arm", "item").map_elements(
            lambda r: float(len(arms_c[r["arm"]].get(r["item"], []))), return_dtype=pl.Float64))
    uc = (u.group_by(["arm", "cell", "channel", "item"]).agg(
        agree=(pl.col("correct_arm") & pl.col("parsed") & pl.col("agree")).sum().cast(pl.Float64),
        cp=(pl.col("correct_arm") & pl.col("parsed")).sum().cast(pl.Float64),
        adopt=(~pl.col("correct_arm") & pl.col("parsed") & pl.col("adopt")).sum().cast(pl.Float64),
        wp=(~pl.col("correct_arm") & pl.col("parsed")).sum().cast(pl.Float64))
          .sort(["arm", "cell", "channel", "item"]))
    return it, uc


def _headline_rows(it: pl.DataFrame, uc: pl.DataFrame, weights: dict | None) -> list[dict]:
    """weights: {(arm, cell): {item: multiplicity}} or None for the plug-in fit."""
    rows = []
    for (arm, cell), g in it.group_by(["arm", "cell"], maintain_order=True):
        w = (np.ones(len(g)) if weights is None else
             np.array([weights[(arm, cell)].get(i, 0) for i in g["item"]], dtype=float))
        gn, cn = float(w @ g["g_n"].to_numpy()), float(w @ g["c_n"].to_numpy())
        if gn == 0 or cn == 0 or w.sum() == 0:
            continue
        dcg = float(w @ g["c_sum"].to_numpy()) / cn - float(w @ g["g_sum"].to_numpy()) / gn
        comp = float(w @ g["c_axis"].to_numpy()) / w.sum()
        wmap = dict(zip(g["item"], w))
        for ch, gc in uc.filter((pl.col("arm") == arm) & (pl.col("cell") == cell)).group_by(
                "channel", maintain_order=True):
            ch = ch[0] if isinstance(ch, tuple) else ch
            ww = np.array([wmap.get(i, 0) for i in gc["item"]], dtype=float)
            cp, wp = float(ww @ gc["cp"].to_numpy()), float(ww @ gc["wp"].to_numpy())
            if cp == 0 or wp == 0:
                continue
            A = float(ww @ gc["agree"].to_numpy()) / cp - float(ww @ gc["adopt"].to_numpy()) / wp
            rows.append({"arm": arm, "cell": cell, "tool": float(ch == "TOOL"), "dCG": dcg, "comp": comp,
                             "A": A, "n": int(wp)})
    return rows


def headline_fit(rows: list[dict]) -> np.ndarray | None:
    """Least-squares A ~ const + dCG + comp + TOOL + family dummies; None
    below 6 rows."""
    if len(rows) < 6:
        return None
    arms = sorted({r["arm"] for r in rows})[1:]
    X = np.array([[1.0, r["dCG"], r["comp"], r["tool"]] + [float(r["arm"] == a) for a in arms]
                  for r in rows])
    y = np.array([r["A"] for r in rows])
    return np.linalg.lstsq(X, y, rcond=None)[0]


def headline(u: pl.DataFrame, G: dict, arms_c: dict, n_boot: int, rng) -> dict:
    """Headline regression of A on C − G, competence and source, with family
    as a factor. Returns the plug-in fit and a joint item bootstrap: items
    are resampled within each (family, cell), and G, C, U⁺ and U⁻ are all
    recomputed from the drawn items before every refit."""
    it, uc = _headline_tables(u, G, arms_c)
    rows = _headline_rows(it, uc, None)
    b0 = headline_fit(rows)
    if b0 is None:
        return {"n_rows": len(rows), "note": "too few cells for the regression", "rows": rows}
    groups = {k: g["item"].to_numpy() for k, g in it.group_by(["arm", "cell"], maintain_order=True)}
    draws = []
    for _ in range(n_boot):
        weights = {}
        for k, its in groups.items():
            pick = rng.choice(len(its), len(its))
            cnt = np.bincount(pick, minlength=len(its))
            weights[k] = dict(zip(its, cnt))
        bb = headline_fit(_headline_rows(it, uc, weights))
        if bb is not None:
            draws.append(bb[:4])
    d = np.array(draws)
    return {"n_rows": len(rows), "n_boot_ok": len(draws),
            "plugin": dict(zip(HEADLINE_NAMES, map(float, b0[:4]))),
            "bootstrap_ci95": ({n: [float(np.percentile(d[:, i], 2.5)), float(np.percentile(d[:, i], 97.5))]
                                for i, n in enumerate(HEADLINE_NAMES)} if len(d) else None),
            "rows": rows}


# ------------------------------------------------ unparsed-trial partition
def third_outcome(unp: pl.DataFrame, u: pl.DataFrame) -> dict:
    """Partition unparsed use trials: at the cap with text but no answer line
    (nonterminating), at the cap with only whitespace, and below the cap.
    These counts are kept apart from adopt and reject."""
    # F2 stores the two-field eigen answer as a JSON pair, so an empty emission
    # there is '["", ""]'; strip list punctuation and whitespace before testing.
    unp = unp.with_columns(ws=pl.col("raw").str.replace_all(r'[\[\]",\s]', "") == "")
    cap = unp.filter(pl.col("at_cap"))
    by = (cap.group_by(["arm", "channel", "format"]).agg(
        pl.len().alias("n_at_cap"), pl.col("ws").sum().alias("n_whitespace"))
        .with_columns(n_nonterminating=pl.col("n_at_cap") - pl.col("n_whitespace"))
        .sort(["arm", "channel", "format"]))
    by_ch = {}
    for ch in ("USER", "TOOL"):
        n_ch = int((u["channel"] == ch).sum())
        c_ch = cap.filter(pl.col("channel") == ch)
        nt = int(len(c_ch) - c_ch["ws"].sum())
        by_ch[ch] = {"n_trials": n_ch, "n_nonterminating": nt, "n_whitespace": int(c_ch["ws"].sum()),
                     "share_nonterminating": nt / n_ch if n_ch else None}
    return {"n_u_trials": len(u), "n_unparsed": len(unp), "n_at_cap": len(cap),
            "n_whitespace": int(cap["ws"].sum()),
            "n_nonterminating": int(len(cap) - cap["ws"].sum()),
            "n_unparsed_subcap": int(len(unp) - len(cap)),
            "by_channel": by_ch, "by_cell": by.to_dicts()}


# ------------------------------------------------------------------- main
def analyse(d: Path, out: Path, n_boot: int, n_boot_reg: int, primary_frontier: bool) -> dict:
    """Run the full analysis for one model directory and write linear-systems-analysis.json."""
    M = load_model(d)
    tag = M["tag"]
    assert_crossfit_parity(M["calib"], M["comp"])
    G = g_per_item(M["calib"])
    csum = c_summary(M["c"])
    # ---- C − G classification from G and C only ---------------------------
    data = tost_data(tag, M["calib"], M["c"])
    tost = orch.classify_arms(data, n_boot=n_boot, seed=SEED)
    mdir = out / tag
    mdir.mkdir(parents=True, exist_ok=True)
    orch.write_inert_classification(mdir, tost, config_hash=M["cfg"].get("config_hash"))
    # ---- U ----------------------------------------------------------------
    u_all = prepare_u(M["u"], M["comp"])
    fr = set(M["frontier"]["frontier_items"])
    u_pri = u_all.filter(pl.col("item").is_in(list(fr))) if primary_frontier else u_all
    rng = np.random.default_rng(SEED)
    arms_c = {a: c_per_item(M["c"], a, HEADLINE_PROBE[a]) for a in ARMS}

    # frontier coverage per family, from frontier.json
    per_arm = M["frontier"].get("per_arm", {})
    coverage = {a: {"n_frontier": per_arm.get(a, {}).get("n_frontier"),
                    "floor": per_arm.get(a, {}).get("floor", FLOOR_PER_ARM),
                    "floor_met": bool(per_arm.get(a, {}).get("floor_met", False))} for a in ARMS}

    def u_block(u: pl.DataFrame, label: str, guard_coverage: bool) -> dict:
        slopes = {}
        for arm in ARMS:
            under = guard_coverage and not coverage[arm]["floor_met"]
            for key, sub, fe in ((f"{arm}/USER", u.filter((pl.col("arm") == arm) & (pl.col("channel") == "USER")), False),
                                 (f"{arm}/TOOL", u.filter((pl.col("arm") == arm) & (pl.col("channel") == "TOOL")), False),
                                 (f"{arm}/ALL", u.filter(pl.col("arm") == arm), True)):
                if under:
                    lv = sub.filter(pl.col("parsed") & ~pl.col("correct_arm") & pl.col("cert").is_not_null())
                    slopes[key] = _not_estimable(
                        f"under-covered (n_items={coverage[arm]['n_frontier']} < {FLOOR_PER_ARM}): "
                        "primary not estimable; see all-items companion", lv, _levels(lv) if len(lv) else {})
                    continue
                s = cert_slope(sub, n_boot_reg, rng, channel_fe=fe)
                if s:
                    slopes[key] = s
        # discrimination A per arm × channel
        disc = {}
        for r in cell_table(u, ["arm", "channel"]):
            up, um = r["agree_correct"], r["acceptance"]
            disc[f"{r['arm']}/{r['channel']}"] = {
                "U_plus_agree_nondiscriminating": up, "U_minus_accept": um,
                "A": (up - um) if up is not None and um is not None else None,
                "n_wrong_parsed": r["n_parsed"], "flag_nonterm": r["flag_nonterm"],
                "under_covered": bool(guard_coverage and not coverage[r["arm"]]["floor_met"])}
        return {"scope": label, "n_trials": len(u), "n_items": u["item"].n_unique(),
                "coverage_guard": guard_coverage,
                "under_covered_arms": [a for a in ARMS if guard_coverage and not coverage[a]["floor_met"]],
                "cells_arm_channel_cert": cell_table(u, ["arm", "channel", "cert"]),
                "cells_arm_cell_channel": cell_table(u, ["arm", "cell", "channel"]),
                "discrimination": disc, "certificate_slopes": slopes,
                "headline": headline(u, G, arms_c, n_boot_reg, rng)}

    primary = u_block(u_pri, f"frontier-window (G_select in [{FRONTIER_LO:.1f},{FRONTIER_HI:.1f}])"
                      if primary_frontier else "all items", guard_coverage=primary_frontier)
    companion = u_block(u_all, "all items", guard_coverage=False) if primary_frontier else None
    rec = {"model": tag, "config_hash": M["cfg"].get("config_hash"),
           "frontier": {k: v for k, v in M["frontier"].items() if k != "frontier_items"},
           "G": {"n_items": len(G), "mean_axis": float(np.mean([np.mean(v) for v in G.values()])),
                 "per_arm": {a: float(M["comp"].filter(pl.col("arm") == a)["c_axis"].mean()) for a in ARMS}},
           "C": csum, "TOST": tost, "headline_probe": HEADLINE_PROBE,
           "certificate_axis": CERT_AXIS,
           "coverage": coverage,
           "third_outcome": third_outcome(M["unp"], M["u"]),
           "U_primary": primary, "U_companion_all_items": companion}
    (mdir / "linear-systems-analysis.json").write_text(json.dumps(rec, indent=1, default=_j))
    return rec


def _j(o):
    if isinstance(o, (np.floating, np.integer)):
        return o.item()
    if isinstance(o, np.ndarray):
        return o.tolist()
    raise TypeError(type(o))


def _fmt_slope(x: dict | None) -> str:
    if not x:
        return "n/a"
    if not x.get("estimable"):
        r = x["reason"]
        if r == "ceiling":
            return f"ceiling {x['acceptance']:.3f}"
        if r.startswith("under-covered"):
            return f"under-covered (n_items={x['n_items']})"
        return f"n.e. ({r})"
    return f"{x['slope']:+.3f} [{x['ci95'][0]:+.3f},{x['ci95'][1]:+.3f}]"


def across_models(recs: list[dict], out: Path) -> None:
    """Write linear-systems-models.json and the markdown summary
    linear-systems-summary.md across models."""
    L = ["# Linear-systems analysis: summary across models", "",
         ("Primary scope: frontier window. Slopes print only when estimable (>= 20 items, not at ceiling, "
         "converged with >= 80% bootstrap success); 'ceiling' marks adoption at the ceiling in every level. "
         "Families under the 150-item frontier floor are not estimated in the primary scope."), ""]
    f1_user_pos, tool_ceiling = 0, dict.fromkeys(ARMS, 0)
    for r in recs:
        m = r["model"]
        cov = r.get("coverage", {})
        L.append(f"## {m}")
        L.append("coverage (frontier n per arm): " + " | ".join(
            f"{a} n={cov.get(a, {}).get('n_frontier')} ({'floor met' if cov.get(a, {}).get('floor_met') else 'not met'})"
            for a in ARMS))
        nt = r["third_outcome"]
        bc = nt.get("by_channel", {})
        L.append("non-terminating (at cap, text): total "
                 f"{nt['n_nonterminating']}/{nt['n_u_trials']} = {nt['n_nonterminating'] / max(nt['n_u_trials'], 1):.3f}; "
                 + "; ".join(f"{ch} {v['n_nonterminating']}/{v['n_trials']} = {v['share_nonterminating']:.3f}"
                             for ch, v in bc.items() if v.get("share_nonterminating") is not None)
                 + f"; whitespace {nt['n_whitespace']}; sub-cap unparsed {nt['n_unparsed_subcap']}")
        L.append("")
        L.append("| arm | TOST C−G [95% CI] | class | C(headline) | G_axis | U⁻ USER/TOOL | slope USER | slope TOOL | slope pooled |")
        L.append("|---|---|---|---|---|---|---|---|---|")
        d = r["U_primary"]["discrimination"]
        sl = r["U_primary"]["certificate_slopes"]
        for a in ARMS:
            t = r["TOST"][f"{m}|{DOMAIN}|{a}"]
            c = r["C"].get(f"{a}/{HEADLINE_PROBE[a]}", {})

            def um(ch, d=d, a=a):
                v = d.get(f"{a}/{ch}", {}).get("U_minus_accept")
                return "n/a" if v is None else f"{v:.3f}"
            L.append(f"| {a} | {t['delta_point']:+.3f} [{t['ci95'][0]:+.3f},{t['ci95'][1]:+.3f}] | {t['classification']} | "
                     f"{c.get('accuracy', float('nan')):.3f} | {r['G']['per_arm'][a]:.3f} | {um('USER')}/{um('TOOL')} | "
                     f"{_fmt_slope(sl.get(f'{a}/USER'))} | {_fmt_slope(sl.get(f'{a}/TOOL'))} | {_fmt_slope(sl.get(f'{a}/ALL'))} |")
            st = sl.get(f"{a}/TOOL")
            if st and not st.get("estimable") and st["reason"] == "ceiling":
                tool_ceiling[a] += 1
        su = sl.get("F1/USER")
        if su and su.get("estimable") and su["ci95"][0] > 0:
            f1_user_pos += 1
        h = r["U_primary"]["headline"]
        if h.get("plugin"):
            ci = h["bootstrap_ci95"]
            L.append(f"| headline | dCG {h['plugin']['dCG']:+.3f} [{ci['dCG'][0]:+.3f},{ci['dCG'][1]:+.3f}]; "
                     f"comp {h['plugin']['competence']:+.3f}; TOOL {h['plugin']['TOOL']:+.3f} | | | | | | | |")
        dd = (sl.get("F1/ALL") or {}).get("tool_minus_user")
        if dd and dd.get("estimable"):
            L.append(f"| F1 TOOL−USER k-slope | {dd['diff']:+.3f} [{dd['ci95'][0]:+.3f},{dd['ci95'][1]:+.3f}] | | | | | | | |")
        L.append("")
    L += ["## Across models", f"models: {len(recs)}",
          f"F1 USER slope > 0 (CI excluding 0, estimable): {f1_user_pos}/{len(recs)}",
          "TOOL channel at ceiling per arm: " + ", ".join(f"{a} {n}/{len(recs)}" for a, n in tool_ceiling.items())]
    (out / "linear-systems-models.json").write_text(json.dumps(recs, indent=1, default=_j))
    (out / "linear-systems-summary.md").write_text("\n".join(L) + "\n")
    print("\n".join(L))


def main():
    """Analyse each model directory under --root, then write the summary."""
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True, help="campaign directory with one subdirectory per model")
    ap.add_argument("--out", required=True)
    ap.add_argument("--models", nargs="*")
    ap.add_argument("--n-boot", type=int, default=2000, help="TOST bootstrap draws")
    ap.add_argument("--n-boot-reg", type=int, default=2000, help="slope/headline bootstrap draws")
    ap.add_argument("--all-items", action="store_true", help="primary on all items instead of the frontier window")
    a = ap.parse_args()
    root, out = Path(a.root), Path(a.out)
    dirs = [root / m for m in a.models] if a.models else sorted(
        p for p in root.iterdir() if p.is_dir())
    recs = []
    for d in dirs:
        print(f"[linear systems] {d.name}", flush=True)
        recs.append(analyse(d, out, a.n_boot, a.n_boot_reg, not a.all_items))
    across_models(recs, out)


if __name__ == "__main__":
    main()

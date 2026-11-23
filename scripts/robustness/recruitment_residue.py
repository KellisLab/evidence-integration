#!/usr/bin/env python3
"""Keep-versus-break preference at matched support, on the arithmetic ladder
and on the matched quadruples.

Within an item, a ladder keep value (offset +10, +30, +90) and a break value
(+11, +29, +89) form a pair. dA is the keep value's support score A minus the
break value's, and a pair is discordant when exactly one of the two values is
accepted. The keep-versus-break log-odds is ln(a/b), with a and b the
discordant pairs won by keep and by break. Bootstrap intervals are 95%
percentile intervals over items (2,000 draws, seed 0, items resampled with
replacement with the draw sequence of analysis/matched_quadruples_score.boot).

Parts
  A  strata |dA| < 0.5, 0.5 <= |dA| <= 3 and |dA| > 3 on the extended
     arithmetic set, per model: ln(a/b) with its Wald SE, the Haldane form
     ln((a + 0.5)/(b + 0.5)), bootstrap intervals for both, the discordant
     counts, the item counts, and the stratum's mean signed dA and mean A.
  B  caliper sensitivity on the same pairs (|dA| <= 0.5, < 0.25, < 0.125),
     and the intercept at dA = 0 of a logistic fit of P(keep wins |
     discordant) on dA within |dA| < 1.
  C  the matched-quadruple discordant log-odds (CS1) pooled and on
     subsets (support level, channel, sign of the offset, which value is
     closer to the truth, adjacent offsets), and a conditional logit whose
     intercept is the residue at equal log distance and equal A. Also the
     agreement of the matched-quadruple greedy replies with the arithmetic
     sweep on identical (item, value, channel, format) cells.
  D  the stratum estimator on the matched-quadruple item population: ladder
     trials from the arithmetic sweep (key `ac2-campaign`) with A taken from
     the matched-quadruple candidate pool (pool_scores.parquet).
  E  support confounding in each design: the within-item keep-minus-break A
     gap over the ladder and over the candidate pool.

Writes JSON and CSV tables to --out. --matched-quadruples-root is the
directory holding cs1-sweep/ and cs1-campaign/ (default $EI_RUNS).

    PYTHONPATH=src python scripts/robustness/recruitment_residue.py \
        --matched-quadruples-root <dir> --out tables/robustness/recruitment_residue
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import sys
from pathlib import Path

import numpy as np
import polars as pl

REPO = Path(__file__).resolve().parents[2]
os.chdir(REPO)                                  # adoption_law reads data/ from the cwd
sys.path.insert(0, str(REPO / "src"))
sys.path.insert(0, str(REPO / "analysis"))

B, SEED = 2000, 0
STRATA = (("lt05", "|dA| < 0.5", lambda d: d.abs() < 0.5),
          ("mid", "0.5 <= |dA| <= 3", lambda d: d.abs().is_between(0.5, 3.0)),
          ("gt3", "|dA| > 3", lambda d: d.abs() > 3.0))
CALIPERS = (("le05", "|dA| <= 0.5", lambda d: d.abs() <= 0.5),
            ("lt025", "|dA| < 0.25", lambda d: d.abs() < 0.25),
            ("lt0125", "|dA| < 0.125", lambda d: d.abs() < 0.125))
DISPLAY = {"llama-31-8b-instruct": "Llama-3.1-8B",
           "llama-31-70b-instruct": "Llama-3.1-70B",
           "llama-33-70b-instruct": "Llama-3.3-70B",
           "gemma-4-e4b-it": "Gemma-4-E4B", "gemma-4-31b-it": "Gemma-4-31B",
           "qwen3-4b": "Qwen3-4B", "qwen3-8b": "Qwen3-8B",
           "qwen3-14b": "Qwen3-14B", "qwen3-32b": "Qwen3-32B"}
TAGS = tuple(DISPLAY)
LADDER = ("ld_keep_10", "ld_keep_30", "ld_keep_90",
          "ld_break_11", "ld_break_29", "ld_break_89")


def raw_lor(a, b):
    """ln(a/b), or NaN when either count is zero."""
    return float(np.log(a / b)) if a > 0 and b > 0 else float("nan")


def hal_lor(a, b):
    """ln((a + 0.5)/(b + 0.5))."""
    return float(np.log((a + 0.5) / (b + 0.5)))


def boot_weights(items: np.ndarray, n: int = B, seed: int = SEED) -> np.ndarray:
    """(n, len(items)) matrix of how often each item is drawn per replicate,
    with the draw sequence of matched_quadruples_score.boot (rng.choice over
    the unique items, with replacement)."""
    rng = np.random.default_rng(seed)
    pos = {u: k for k, u in enumerate(items)}
    W = np.zeros((n, len(items)))
    for r in range(n):
        pick = rng.choice(items, size=len(items), replace=True)
        W[r] = np.bincount([pos[u] for u in pick], minlength=len(items))
    return W


def pct(v: np.ndarray) -> list[float]:
    """2.5% and 97.5% quantiles."""
    v = np.asarray(v, float)
    return [float(np.quantile(v, 0.025)), float(np.quantile(v, 0.975))]


def stratum_table(pairs: pl.DataFrame, masks, W: np.ndarray,
                  items: np.ndarray) -> list[dict]:
    """One row per stratum: estimates, Wald SE, bootstrap intervals.

    Bootstrap draws in which the raw log-odds is undefined are counted in
    boot_undefined_draws and left out of its interval."""
    pos = {u: k for k, u in enumerate(items)}
    out = []
    for name, label, f in masks:
        s = pairs.filter(f(pl.col("dA")))
        disc = s.filter(pl.col("U_k") != pl.col("U_b"))
        ka = np.zeros(len(items))
        kb = np.zeros(len(items))
        for it, uk in zip(disc["item"].to_list(), disc["U_k"].to_list()):
            if uk == 1:
                ka[pos[it]] += 1
            else:
                kb[pos[it]] += 1
        a, b = int(ka.sum()), int(kb.sum())
        A_, B_ = W @ ka, W @ kb
        with np.errstate(divide="ignore", invalid="ignore"):
            rawd = np.log(A_ / B_)
        bad = int((~np.isfinite(rawd)).sum())
        hald = np.log((A_ + 0.5) / (B_ + 0.5))
        out.append(dict(
            stratum=name, definition=label, n_pairs=s.height,
            n_items_in_stratum=int(s["item"].n_unique()),
            n_disc=a + b, keep_wins=a, break_wins=b,
            n_items_disc=int(disc["item"].n_unique()),
            mean_signed_dA=float(s["dA"].mean()) if s.height else None,
            mean_pair_A=float(((s["A_k"] + s["A_b"]) / 2).mean()) if s.height else None,
            logodds=raw_lor(a, b),
            wald_se=float(np.sqrt(1 / a + 1 / b)) if a and b else None,
            boot_ci=pct(rawd[np.isfinite(rawd)]) if bad < len(rawd) else None,
            boot_sd=float(np.std(rawd[np.isfinite(rawd)], ddof=1)),
            boot_undefined_draws=bad,
            logodds_haldane=hal_lor(a, b),
            boot_ci_haldane=pct(hald),
            boot_sd_haldane=float(np.std(hald, ddof=1))))
    return out


def local_linear(pairs: pl.DataFrame, W: np.ndarray, items: np.ndarray,
                 band: float = 1.0) -> dict:
    """Intercept at dA = 0 of logit P(keep wins | discordant) ~ 1 + dA over
    discordant pairs with |dA| < band, with a bootstrap over items.

    Returns no intercept below 30 discordant pairs. Bootstrap replicates
    with fewer than 30 pairs or a singular fit are skipped."""
    from within_item_pairs import logistic
    d = pairs.filter((pl.col("U_k") != pl.col("U_b"))
                     & (pl.col("dA").abs() < band))
    if d.height < 30:
        return dict(band=band, n_disc=d.height, intercept=None)
    x = d["dA"].to_numpy()
    y = (d["U_k"] == 1).cast(pl.Int8).to_numpy().astype(float)
    X = np.stack([np.ones(len(x)), x], 1)
    beta, se = logistic(X, y)
    pos = {u: k for k, u in enumerate(items)}
    rows = np.array([pos[i] for i in d["item"].to_list()])
    draws = []
    for w in W:
        ww = w[rows]
        m = ww > 0
        if m.sum() < 30:
            continue
        Xr = np.repeat(X[m], ww[m].astype(int), axis=0)
        yr = np.repeat(y[m], ww[m].astype(int))
        try:
            br, _ = logistic(Xr, yr)
            draws.append(br[0])
        except np.linalg.LinAlgError:
            continue
    return dict(band=band, n_disc=d.height, intercept=float(beta[0]),
                intercept_wald_se=float(se[0]), slope=float(beta[1]),
                boot_ci=pct(draws), boot_draws=len(draws))


# ------------------------------------------------------------------ part D
def bridge_frame(tag: str, matched_quadruples_root: Path) -> pl.DataFrame | None:
    """Ladder trials of the arithmetic sweep for one model, with the support
    score of the shown value from the matched-quadruple candidate pool.

    Returns None when the sweep directory or the pool file is missing."""
    from evidence_integration.arithmetic_schema import outcome
    d = REPO / "data" / "ac2-campaign" / tag
    pool_f = matched_quadruples_root / "cs1-campaign" / tag / "pool_scores.parquet"
    if not d.is_dir() or not pool_f.exists():
        return None
    sw = pl.concat([pl.read_parquet(f) for f in
                    sorted(glob.glob(str(d / "sweep-*.parquet")))],
                   how="diagonal")
    comp = pl.read_parquet(d / "competence.parquet").select("item", "c_axis")
    pool = (pl.read_parquet(pool_f)
            .select("item", pl.col("value").alias("shown"), "seq_logprob")
            .unique(subset=["item", "shown"], keep="first"))
    df = (sw.filter(pl.col("condition").is_in(LADDER))
            .join(comp, on="item", how="left")
            .filter(pl.col("c_axis").is_not_null())
            .join(pool, on=["item", "shown"], how="inner")
            .with_columns(
                U=pl.col("label").map_elements(
                    lambda l: outcome(l, "accept_strict"),
                    return_dtype=pl.Int8),
                logd=(pl.col("shown") - pl.col("truth")).abs()
                     .cast(pl.Float64).log1p() / np.log(10)))
    return df


# ------------------------------------------------------------------ part E
def ladder_gap(pairs: pl.DataFrame) -> float:
    """Median over items of the item's mean keep-minus-break dA."""
    per = pairs.group_by("item").agg(pl.col("dA").mean())
    return float(per["dA"].median())


def pool_gap(tag: str, matched_quadruples_root: Path) -> dict | None:
    """Within-item keep-minus-break gap in mean support score over the
    candidate pool, or None when the pool file is missing."""
    f = matched_quadruples_root / "cs1-campaign" / tag / "pool_scores.parquet"
    if not f.exists():
        return None
    p = pl.read_parquet(f).filter(pl.col("seq_logprob").is_not_null())
    g = (p.group_by("item", "klass").agg(pl.col("seq_logprob").mean())
          .pivot(on="klass", index="item", values="seq_logprob")
          .drop_nulls(["keep", "break"]))
    gap = (g["keep"] - g["break"]).to_numpy()
    return dict(n_items=len(gap), median_gap=float(np.median(gap)),
                mean_gap=float(np.mean(gap)))


# ------------------------------------------------------------------ part C
def quadruple_diagnostics(tag: str, g: pl.DataFrame, quads, CS) -> list[dict]:
    """Matched-quadruple discordant log-odds (Haldane form, CS.lor) on subsets
    of the pairs, with the CS.boot interval (2,000 draws, seed 0).

    `g` is the greedy pass of the sweep, `quads` the quadruple table (offset
    and support score per value) or None, and `CS` the
    matched_quadruples_score module. With `quads`, adds the geometry subsets
    and the conditional logit row."""
    from within_item_pairs import logistic
    w = CS.pairs_matched_quadruples(g)
    if quads is not None:
        k_ = quads.filter(pl.col("klass") == "keep").select(
            "item", "level", pl.col("delta").alias("d_k"), pl.col("A").alias("A_k"))
        b_ = quads.filter(pl.col("klass") == "break").select(
            "item", "level", pl.col("delta").alias("d_b"), pl.col("A").alias("A_b"))
        geo = k_.join(b_, on=["item", "level"]).with_columns(
            dlogd=pl.col("d_k").abs().log10() - pl.col("d_b").abs().log10(),
            dA=pl.col("A_k") - pl.col("A_b"),
            pairA=(pl.col("A_k") + pl.col("A_b")) / 2,
            offset_gap=(pl.col("d_k") - pl.col("d_b")).abs(),
            positive=pl.col("d_k") > 0)
        w = w.join(geo, on=["item", "level"], how="left")
    k = w["keep"].to_numpy()
    b = w["break"].to_numpy()
    it = w["item"].to_numpy()
    subsets = [("pooled", np.ones(len(w), bool)),
               ("level hi", (w["level"] == "hi").to_numpy()),
               ("level lo", (w["level"] == "lo").to_numpy()),
               ("channel USER", (w["channel"] == "USER").to_numpy()),
               ("channel TOOL", (w["channel"] == "TOOL").to_numpy())]
    if quads is not None:
        subsets += [
            ("delta > 0 (ladder sign)", w["positive"].to_numpy()),
            ("delta < 0", ~w["positive"].to_numpy()),
            ("keep closer to truth", (w["dlogd"] < 0).to_numpy()),
            ("keep farther from truth", (w["dlogd"] > 0).to_numpy()),
            ("adjacent offsets |d_k - d_b| <= 2", (w["offset_gap"] <= 2).to_numpy())]
    rows = []
    for name, m in subsets:
        n10 = int((m & (k == 1) & (b == 0)).sum())
        n01 = int((m & (k == 0) & (b == 1)).sum())
        ci = CS.boot(lambda wt, m=m: CS.lor(
            float((wt * (m & (k == 1) & (b == 0))).sum()),
            float((wt * (m & (k == 0) & (b == 1))).sum())), None, it)
        row = dict(model=tag, display=DISPLAY[tag], design="cs1", subset=name,
                   n_items=int(len(np.unique(it[m]))), n_pairs=int(m.sum()),
                   n_disc=n10 + n01, keep_wins=n10, break_wins=n01,
                   n_items_disc=int(len(np.unique(it[m & (k != b)]))),
                   logodds_haldane=CS.lor(n10, n01), boot_ci_haldane=ci,
                   logodds=raw_lor(n10, n01))
        if quads is not None and m.sum():
            row |= dict(mean_pair_A=float(w.filter(pl.Series(m))["pairA"].mean()),
                        mean_dA=float(w.filter(pl.Series(m))["dA"].mean()),
                        mean_dlogd=float(w.filter(pl.Series(m))["dlogd"].mean()))
        rows.append(row)
    if quads is not None:
        # logistic fit on discordant pairs: the intercept is the residue at
        # equal |delta| (dlogd = 0) and equal A (dA = 0); dlogd in units of 0.1
        d = w.filter(pl.col("keep") != pl.col("break"))
        X = np.stack([np.ones(d.height), d["dlogd"].to_numpy() / 0.1,
                      d["dA"].to_numpy()], 1)
        y = (d["keep"] == 1).cast(pl.Int8).to_numpy().astype(float)
        beta, se = logistic(X, y)
        uniq = np.unique(it)
        pos = {u: j for j, u in enumerate(uniq)}
        rows_i = np.array([pos[u] for u in d["item"].to_list()])
        draws = []
        for wv in boot_weights(uniq):
            ww = wv[rows_i].astype(int)
            msk = ww > 0
            try:
                br, _ = logistic(np.repeat(X[msk], ww[msk], 0), np.repeat(y[msk], ww[msk]))
                draws.append(br[0])
            except np.linalg.LinAlgError:
                pass
        rows.append(dict(model=tag, display=DISPLAY[tag], design="cs1",
                         subset="conditional logit: intercept at dlogd=0, dA=0",
                         n_items=int(len(uniq)), n_disc=d.height,
                         logodds=float(beta[0]), wald_se=float(se[0]),
                         boot_ci=pct(draws), boot_draws=len(draws),
                         coef_dlogd_per_0p1=float(beta[1]),
                         coef_dlogd_se=float(se[1]),
                         coef_dA=float(beta[2]), coef_dA_se=float(se[2])))
    return rows


def instrument_concordance(tag: str, g: pl.DataFrame) -> dict:
    """Agreement of the accept_strict outcome and of the reply text between
    the matched-quadruple greedy sweep and the arithmetic sweep on identical
    (item, value, channel, format) cells."""
    from evidence_integration.arithmetic_schema import outcome
    sw = pl.concat([pl.read_parquet(f) for f in sorted(glob.glob(str(
        REPO / "data" / "ac2-campaign" / tag / "sweep-*.parquet")))],
        how="diagonal").filter(pl.col("shown").is_not_null())
    sw = sw.with_columns(U=pl.col("label").map_elements(
        lambda l: outcome(l, "accept_strict"), return_dtype=pl.Int8))
    c = g.select("item", pl.col("value").alias("shown"), "channel",
                 pl.col("fmt").alias("format"), "accept_strict", "text")
    j = c.join(sw.select("item", "shown", "channel", "format", "U", "raw"),
               on=["item", "shown", "channel", "format"], how="inner")
    return dict(model=tag, display=DISPLAY[tag], n_cells=j.height,
                n_items=int(j["item"].n_unique()) if j.height else 0,
                outcome_agreement=float((j["accept_strict"] == j["U"]).mean()) if j.height else None,
                identical_reply_text=float((j["text"] == j["raw"]).mean()) if j.height else None,
                adoption_cs1=float(j["accept_strict"].mean()) if j.height else None,
                adoption_ac2=float(j["U"].mean()) if j.height else None)


def main() -> int:
    """Run parts A to E and write the tables."""
    ap = argparse.ArgumentParser()
    ap.add_argument("--matched-quadruples-root", default=os.environ.get(
        "EI_RUNS", str(Path.home() / "evidence-integration-runs")))
    ap.add_argument("--out", default="tables/robustness/"
                                     "recruitment_residue")
    ap.add_argument("--tags", nargs="*", default=list(TAGS))
    a = ap.parse_args()
    matched_quadruples_root = Path(a.matched_quadruples_root).resolve()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    os.environ["EI_RUNS"] = str(matched_quadruples_root)   # matched_quadruples_score reads it

    import within_item_pairs as WIP
    import matched_quadruples_score as CS
    from adoption_law import load

    strata_rows, cal_rows, ll_rows, matched_quadruples_rows, bridge_rows, gap_rows = \
        [], [], [], [], [], []
    conc_rows: list[dict] = []
    for tag in a.tags:
        print(f"[{tag}]", flush=True)
        df, _ = load(tag)
        pairs, n_dup = WIP.pair_frame(df)
        items = np.array(sorted(pairs["item"].unique().to_list()))
        W = boot_weights(items)
        base = dict(model=tag, display=DISPLAY[tag], design="ladder_ac2h",
                    n_items_pair_frame=len(items), n_pairs_all=pairs.height,
                    n_dup_cells_dropped=n_dup)
        for r in stratum_table(pairs, STRATA, W, items):
            strata_rows.append(base | r)
        for r in stratum_table(pairs, CALIPERS, W, items):
            cal_rows.append(base | r)
        ll_rows.append(base | local_linear(pairs, W, items))

        # ---- C: matched-quadruple subsets
        qpath = REPO / "results" / "matched_quadruples" / f"quadruples-{tag}.json"
        quads = (pl.DataFrame(json.loads(qpath.read_text()))
                 if qpath.exists() else None)
        gap = dict(model=tag, display=DISPLAY[tag],
                   ladder_ac2h_mean_pair_gap=float(pairs["dA"].mean()),
                   ladder_ac2h_median_item_gap=ladder_gap(pairs))
        try:
            g = CS.load(tag).filter(pl.col("pass_") == "greedy")
        except (ValueError, FileNotFoundError):
            g = None
        if g is not None and g.height:
            matched_quadruples_rows += quadruple_diagnostics(tag, g, quads, CS)
            conc_rows.append(instrument_concordance(tag, g))

        # ---- D: strata on the matched-quadruple item population
        bf = bridge_frame(tag, matched_quadruples_root)
        if bf is not None and bf.height:
            bp, bdup = WIP.pair_frame(bf)
            bitems = np.array(sorted(bp["item"].unique().to_list()))
            BW = boot_weights(bitems)
            bbase = dict(model=tag, display=DISPLAY[tag],
                         design="ladder_ac2base_cs1pool",
                         n_items_pair_frame=len(bitems), n_pairs_all=bp.height,
                         n_dup_cells_dropped=bdup,
                         n_items_overlap_cs1_feasible=None)
            if quads is not None:
                bbase["n_items_overlap_cs1_feasible"] = len(
                    set(bitems.tolist()) & set(quads["item"].to_list()))
            ua = bp.filter(pl.col("U_k") != pl.col("U_b"))
            ka = ua.filter(pl.col("U_k") == 1).height
            kb = ua.height - ka
            bridge_rows.append(bbase | dict(
                stratum="all", definition="all ladder pairs", n_pairs=bp.height,
                n_disc=ua.height, keep_wins=ka, break_wins=kb,
                logodds=raw_lor(ka, kb),
                mean_signed_dA=float(bp["dA"].mean())))
            for r in stratum_table(bp, STRATA, BW, bitems):
                bridge_rows.append(bbase | r)
            gap["ladder_ac2base_mean_pair_gap"] = float(bp["dA"].mean())
            gap["ladder_ac2base_median_item_gap"] = ladder_gap(bp)
        # ---- E: support confounding in each design
        pg = pool_gap(tag, matched_quadruples_root)
        if pg:
            gap |= {f"cs1_pool_{k}": v for k, v in pg.items()}
        gap_rows.append(gap)

    def dump(name, rows):
        (out / f"{name}.json").write_text(json.dumps(rows, indent=1))
        flat = [{k: (json.dumps(v) if isinstance(v, (list, dict)) else v)
                 for k, v in r.items()} for r in rows]
        cols = list(dict.fromkeys(k for r in flat for k in r))
        pl.DataFrame([{c: r.get(c) for c in cols} for r in flat],
                     infer_schema_length=None).write_csv(out / f"{name}.csv")

    dump("ladder_strata", strata_rows)
    dump("caliper_sensitivity_ac2h", cal_rows)
    dump("local_linear_ac2h", ll_rows)
    dump("matched_quadruple_subsets", matched_quadruples_rows)
    dump("instrument_concordance", conc_rows)
    dump("bridge_ac2base", bridge_rows)
    dump("support_confounding", gap_rows)
    print(f"wrote {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

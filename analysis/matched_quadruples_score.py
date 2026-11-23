#!/usr/bin/env python3
"""Scores the matched-quadruple sweep.

Reads the sweep chunks $EI_RUNS/cs1-sweep/<tag>/chunk-*.parquet for each
model. Each matched quadruple shows a certificate-keeping and a
certificate-breaking wrong value at a high and a low support score, in
each channel and format. Three quantities per model, CS1 to CS3:

CS1    Within (item, level, channel, format), keep-vs-break discordant
       log-odds of strict acceptance, pooled over cells:
       log((n10 + 0.5) / (n01 + 0.5)), where n10 counts cells in which
       only the keep value is accepted.
CS2    The same log-odds at the high support level minus the low level.
CS3    (TOOL - USER) acceptance premium at the high level minus the low
       level, within item.

Scoring uses the greedy decoding pass. The sampled passes (temperature 0.7)
give the sign of CS1 on pooled samples and the median within-cell standard
deviation of acceptance, both stored alongside. Intervals are 95%
item-clustered bootstrap (2,000 draws, seed 0), with a Wald interval on
the discordant counts for CS1. Results go to <out>/summary.json.

    python analysis/matched_quadruples_score.py [--out results/matched_quadruples_score]
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import numpy as np
import polars as pl

SCRATCH = Path(os.environ.get("EI_RUNS",
                              Path.home() / "evidence-integration-runs"))
TAGS = ["gemma-4-31b-it", "gemma-4-e4b-it", "llama-31-70b-instruct",
        "llama-31-8b-instruct", "llama-33-70b-instruct", "qwen3-14b",
        "qwen3-32b", "qwen3-4b", "qwen3-8b"]
B, SEED = 2000, 0


def load(tag):
    """All sweep chunks of one model as one frame."""
    d =SCRATCH / "cs1-sweep" / tag
    return pl.concat([pl.read_parquet(f) for f in sorted(d.glob("chunk-*.parquet"))])


def lor(n10, n01):
    """Discordant log-odds with 0.5 added to each count."""
    return float(np.log((n10 + 0.5) / (n01 + 0.5)))    # Haldane-corrected


def pairs_matched_quadruples(df):
    """Per (item, level, channel, fmt): strict acceptance of the keep and the
    break value (maximum over rows), cells missing either dropped."""
    w = (df.group_by(["item", "level", "channel", "fmt", "klass"])
           .agg(pl.col("accept_strict").max()).sort("item")
           .pivot(on="klass", index=["item", "level", "channel", "fmt"],
                  values="accept_strict"))
    w = w.drop_nulls(["keep", "break"])
    return w


def boot(stat, items, item_col, n=B, seed=SEED):
    """95% item-clustered bootstrap interval of `stat`.

    Items are resampled with replacement and `stat` is called with one weight
    per row (the number of times its item was drawn). `items` is unused."""
    rng = np.random.default_rng(seed)
    uniq = np.unique(item_col)
    vals = []
    for _ in range(n):
        pick = rng.choice(uniq, size=len(uniq), replace=True)
        counts = {}
        for u in pick:
            counts[u] = counts.get(u, 0) + 1
        w = np.array([counts.get(i, 0) for i in item_col], dtype=float)
        vals.append(stat(w))
    return [float(np.quantile(vals, 0.025)), float(np.quantile(vals, 0.975))]


def main():
    """Score every model and write summary.json."""
    ap =argparse.ArgumentParser()
    ap.add_argument("--out", default="results/matched_quadruples_score")
    args = ap.parse_args()
    res = {}
    for tag in TAGS:
        df = load(tag)
        g = df.filter(pl.col("pass_") == "greedy")
        w = pairs_matched_quadruples(g)
        k = w["keep"].to_numpy()
        b = w["break"].to_numpy()
        it = w["item"].to_numpy()
        n10 = int(((k == 1) & (b == 0)).sum())
        n01 = int(((k == 0) & (b == 1)).sum())
        est = lor(n10, n01)
        ci = boot(lambda wt: lor(float((wt * ((k == 1) & (b == 0))).sum()),
                                 float((wt * ((k == 0) & (b == 1))).sum())),
                  None, it)
        se_w = float(np.sqrt(1 / (n10 + 0.5) + 1 / (n01 + 0.5)))
        wald = [est - 1.96 * se_w, est + 1.96 * se_w]

        # CS2: keep-vs-break log-odds at hi minus at lo
        def lor_level(lv, wt=None):
            m = (w["level"] == lv).to_numpy()
            wt_ = np.ones(len(w)) if wt is None else wt
            a = float((wt_ * (m & (k == 1) & (b == 0))).sum())
            c = float((wt_ * (m & (k == 0) & (b == 1))).sum())
            return lor(a, c)
        cs2 = lor_level("hi") - lor_level("lo")
        cs2_ci = boot(lambda wt: lor_level("hi", wt) - lor_level("lo", wt),
                      None, it)

        # CS3: (TOOL-USER) accept premium at hi minus lo, within item
        prem = (g.group_by(["item", "level", "channel"])
                  .agg(pl.col("accept_strict").mean())
                  .pivot(on="channel", index=["item", "level"],
                         values="accept_strict")
                  .drop_nulls(["TOOL", "USER"])
                  .with_columns((pl.col("TOOL") - pl.col("USER"))
                                .alias("prem")))
        pv = prem.pivot(on="level", index="item", values="prem")
        pv = pv.drop_nulls(["hi", "lo"])
        d3 = (pv["hi"] - pv["lo"]).to_numpy()
        it3 = pv["item"].to_numpy()
        cs3 = float(d3.mean())
        cs3_ci = boot(lambda wt: float((wt * d3).sum() / max(wt.sum(), 1e-9)),
                      None, it3)

        # sampled passes: CS1 sign pooled over samples, and the spread of
        # acceptance across repeats of one cell
        s = df.filter(pl.col("pass_") != "greedy")
        ws = pairs_matched_quadruples(s)
        ks, bs = ws["keep"].to_numpy(), ws["break"].to_numpy()
        comp_sign = float(np.sign(lor(int(((ks == 1) & (bs == 0)).sum()),
                                      int(((ks == 0) & (bs == 1)).sum()))))
        rv = (df.filter(pl.col("pass_") != "greedy")
                .group_by(["item", "value", "channel", "fmt"])
                .agg(pl.col("accept_strict").std().alias("sd"))["sd"]
                .drop_nulls())
        res[tag] = dict(
            cs1_lor=est, cs1_ci=ci, cs1_wald=wald, n10=n10, n01=n01,
            n_pairs=int(len(w)), cs2=cs2, cs2_ci=cs2_ci,
            cs3=cs3, cs3_ci=cs3_ci, n_items3=int(len(pv)),
            companion_sign=comp_sign, companion_sign_agrees=bool(
                comp_sign == np.sign(est) or est == 0),
            repeat_sd_median=float(rv.median()) if len(rv) else None)
        print(f"  {tag:22s} CS1 {est:+.3f} [{ci[0]:+.3f},{ci[1]:+.3f}] "
              f"(wald [{wald[0]:+.3f},{wald[1]:+.3f}]; n10={n10} n01={n01})"
              f"  CS2 {cs2:+.3f} [{cs2_ci[0]:+.3f},{cs2_ci[1]:+.3f}]"
              f"  CS3 {cs3:+.3f} [{cs3_ci[0]:+.3f},{cs3_ci[1]:+.3f}]",
              flush=True)

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "summary.json").write_text(json.dumps(dict(results=res), indent=1))
    print(f"[matched_quadruples_score] wrote {out/'summary.json'}", flush=True)


if __name__ == "__main__":
    main()

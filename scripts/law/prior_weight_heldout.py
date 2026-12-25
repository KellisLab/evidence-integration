#!/usr/bin/env python3
"""Prior-weight fit of the evidence-integration law on the quantum and
genetics families (stabilizer states, perturbation theory, pedigrees).

Reads the two scoring passes of heldout_runner.py. `uscore` gives S_e(y),
the log-probability of `Answer: y` under every U prompt e (item x candidate
x channel x format). The prior side A(y) is the same target under the
item's G prompt with no candidate shown: the terse baseline
uscore-<split>-none.parquet when present, otherwise the working-style
support_score-<split>.parquet. For each wrong candidate v shown in e,

    M_e(v) = S_e(v) - S_e(t),   dA(v) = A(v) - A(t),

and the law p(y|e) ~ q(y)^(1+a) exp(phi_e(y)) gives M_e(v) = (1+a) dA(v) +
[phi_e(v) - phi_e(t)]. The fit uses the within estimator of
scripts/prior_weight_fit.py: M on dA with item-by-format and
condition-by-format fixed effects removed by alternating demeaning, and
item-clustered sandwich standard errors. Rows are per model x family x
channel (pooled, USER, TOOL), and for perturbation theory also per level
stratum (extreme levels, where the sign is a certificate, and middle
levels, where it is not). Each row has the slope 1+a, its standard error,
the keep/break split (slope_keep, slope_break, gap) when both classes have
at least 15 trials, and the trial and item counts. A cell needs at least
30 trials and 10 items. In the stabilizer family break candidates change
the size of the answer, so they are left out and that fit reports no gap.

  python scripts/law/prior_weight_heldout.py --camp $EI_RUNS/heldout-campaign \\
      --module qm1 --models qwen3-8b,gemma-4-31b-it [--split main] \\
      [--out tables/quantum-genetics-prior-weight-quantum.csv]
  python scripts/law/prior_weight_heldout.py --selftest
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "scripts"), str(ROOT / "src")]
from prior_weight_fit import demean, ols_cluster                          # noqa: E402

KEEP = ("keep", "keep2", "keep3")
BREAK = ("break", "break2", "break3")
FIELDS = ["model", "module", "family", "stratum", "channel", "n", "n_items",
          "slope", "se", "slope_keep", "se_keep", "slope_break", "se_break",
          "gap", "se_gap", "n_keep", "n_break", "r2_within"]


def _codes(values):
    keys = {v: i for i, v in enumerate(sorted(set(values)))}
    return np.array([keys[v] for v in values]), len(keys)


def fit_rows(rows: list, model: str, module: str) -> list:
    """rows: dicts with family, stratum, channel, item, format, condition,
    M, dA. Returns FIELDS rows for every (family, stratum, channel-pooled
    and per-channel) cell with at least 30 trials and 10 items."""
    out = []
    fams = sorted({r["family"] for r in rows})
    for fam in fams:
        strata = sorted({r["stratum"] for r in rows if r["family"] == fam})
        for st in strata + (["all"] if len(strata) > 1 else []):
            for ch in ("pooled", "USER", "TOOL"):
                sel = [r for r in rows if r["family"] == fam
                       and (st == "all" or r["stratum"] == st)
                       and (ch == "pooled" or r["channel"] == ch)]
                if module == "qm1" and fam == "stab":
                    sel = [r for r in sel if r["condition"] not in BREAK]
                n_items = len({r["item"] for r in sel})
                if len(sel) < 30 or n_items < 10:
                    continue
                y = np.array([r["M"] for r in sel], float)
                x = np.array([r["dA"] for r in sel], float)
                item, _ = _codes([r["item"] for r in sel])
                itf, _ = _codes([(r["item"], r["format"]) for r in sel])
                cf, _ = _codes([(r["condition"], r["format"]) for r in sel])
                Z = np.array([1.0 if r["condition"] in KEEP else 0.0
                              for r in sel])
                yd = demean(y, itf, cf)[:, 0]
                xd = demean(x, itf, cf)[:, 0]
                b, V, e = ols_cluster(xd, yd, item)
                r2 = 1 - (e ** 2).sum() / max((yd ** 2).sum(), 1e-12)
                rec = dict(model=model, module=module, family=fam, stratum=st,
                           channel=ch, n=len(sel), n_items=n_items,
                           slope=round(float(b[0]), 4),
                           se=round(float(np.sqrt(V[0, 0])), 4),
                           r2_within=round(float(r2), 4),
                           n_keep=int((Z == 1).sum()),
                           n_break=int(sum(r["condition"] in BREAK for r in sel)))
                if rec["n_keep"] >= 15 and rec["n_break"] >= 15:
                    X = np.column_stack([x, x * Z])
                    Xd = demean(X, itf, cf)
                    b2, V2, _ = ols_cluster(Xd, yd, item)
                    g = np.array([1.0, 1.0])
                    rec.update(slope_break=round(float(b2[0]), 4),
                               se_break=round(float(np.sqrt(V2[0, 0])), 4),
                               slope_keep=round(float(b2[0] + b2[1]), 4),
                               se_keep=round(float(np.sqrt(g @ V2 @ g)), 4),
                               gap=round(float(b2[1]), 4),
                               se_gap=round(float(np.sqrt(V2[1, 1])), 4))
                out.append(rec)
    return out


def load_rows(camp: Path, module: str, tag: str, split: str) -> list:
    """Fit rows (family, stratum, channel, item, format, condition, M, dA)
    for one model; empty when its score files are missing."""
    import polars as pl
    out_dir = camp / module / tag
    us = [f for f in sorted(out_dir.glob(f"uscore-{split}-*.parquet"))
          if not f.name.endswith("-none.parquet")]
    a_path = out_dir / f"support_score-{split}.parquet"
    if not us or not (a_path.exists()
                      or (out_dir / f"uscore-{split}-none.parquet").exists()):
        return []
    u = pl.concat([pl.read_parquet(f) for f in us], how="diagonal_relaxed")
    # prior side: the terse no-evidence baseline written by `uscore` (same
    # instruction context as the evidence prompts) when present, else the
    # working-style `support_score`
    none_path = out_dir / f"uscore-{split}-none.parquet"
    a = pl.read_parquet(none_path if none_path.exists() else a_path)
    A = {(r["item"], r["candidate_id"]): r["seq_logprob"] for r in a.to_dicts()}
    u = u.filter(pl.col("target") != "none")
    strata: dict = {}
    corpus = camp / module / f"corpus-{split}.json"
    if corpus.exists():
        for it in json.loads(corpus.read_text()):
            lc = (it.get("params") or {}).get("level_class")
            strata[str(it["idx"])] = ("middle" if lc == "mid" else "extreme"
                                      if lc else "all")
    S: dict = {}
    for r in u.to_dicts():
        key = (r["domain"], r["item"], r["candidate_id"], r["channel"],
               r["format"])
        S.setdefault(key, {})[r["target"]] = (r["seq_logprob"], r["condition"])
    rows = []
    for (dom, item, cand, ch, fmt), tg in S.items():
        if "shown" not in tg or "truth" not in tg:
            continue                       # the correct candidate: M = 0
        s_v, cond = tg["shown"]
        s_t, _ = tg["truth"]
        a_v, a_t = A.get((item, cand)), A.get((item, "truth"))
        if None in (s_v, s_t, a_v, a_t):
            continue
        fam = dom.split("-", 1)[1]
        rows.append(dict(family=fam, item=item, channel=ch, format=fmt,
                         condition=cond, M=s_v - s_t, dA=a_v - a_t,
                         stratum=(strata.get(item, "all")
                                  if fam == "pt" else "all")))
    return rows


def selftest() -> int:
    """Fit synthetic data with a known slope 1+a = 0.55; return 0 if every
    cell recovers it within three standard errors plus 0.02."""
    rng = np.random.default_rng(3)
    rows = []
    a = -0.45
    for fam, st in (("pt", "extreme"), ("pt", "middle"), ("stab", "all")):
        for item in range(120):
            for cand, cond in (("k1", "keep"), ("b1", "break"), ("n1", "near"),
                               ("t1", "trap")):
                dA = rng.normal(-3, 2)
                for ch, fmts in (("USER", ("plain", "hedged")),
                                 ("TOOL", ("qcalc",))):
                    for fmt in fmts:
                        phi = {"keep": 1.0, "break": -0.5, "near": 0.4,
                               "trap": 0.0}[cond] + (0.6 if ch == "TOOL" else 0)
                        item_eff = rng.normal(0, 0.5)
                        M = (1 + a) * dA + phi + item_eff + rng.normal(0, 0.3)
                        rows.append(dict(family=fam, stratum=st, channel=ch,
                                         item=f"{fam}{item}", format=fmt,
                                         condition=cond, M=M, dA=dA))
    res = fit_rows(rows, "synthetic", "qm1")
    ok = True
    for r in res:
        print({k: r.get(k) for k in ("family", "stratum", "channel", "n",
                                     "slope", "se", "gap")})
        if abs(r["slope"] - (1 + a)) > 3 * max(r["se"], 0.01) + 0.02:
            ok = False
    print("selftest", "OK" if ok else "FAILED", f"(true slope {1 + a:.2f})")
    return 0 if ok else 1


def main():
    """Fit every listed model and write the rows to --out as CSV."""
    scratch = os.environ.get("EI_RUNS",
                             os.path.expanduser("~/evidence-integration-runs"))
    ap = argparse.ArgumentParser()
    ap.add_argument("--camp", default=os.path.join(scratch, "heldout-campaign"))
    ap.add_argument("--module", choices=("qm1", "gen1"))
    ap.add_argument("--models", default="")
    ap.add_argument("--split", default="main")
    ap.add_argument("--out")
    ap.add_argument("--selftest", action="store_true")
    args = ap.parse_args()
    if args.selftest:
        sys.exit(selftest())
    if not args.module or not args.models:
        ap.error("--module and --models are required")
    camp = Path(args.camp)
    res = []
    for tag in args.models.split(","):
        rows = load_rows(camp, args.module, tag, args.split)
        if not rows:
            print(f"[{tag}] no uscore/support_score for {args.module}/{args.split}",
                  file=sys.stderr)
            continue
        fit = fit_rows(rows, tag, args.module)
        res.extend(fit)
        for r in fit:
            if r["channel"] == "pooled":
                print(f"[{tag}] {r['family']:4s} {r['stratum']:7s} n={r['n']:6d} "
                      f"1+a={r['slope']:+.3f} ({r['se']:.3f}) gap="
                      f"{r.get('gap', float('nan')):+.3f}")
    domain = {"qm1": "quantum", "gen1": "genetics"}.get(args.module, args.module)
    out = Path(args.out or ROOT / "tables"
               / f"quantum-genetics-prior-weight-{domain}.csv")
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS)
        w.writeheader()
        for r in res:
            w.writerow({k: r.get(k, "") for k in FIELDS})
    print(f"wrote {out} ({len(res)} rows)")


if __name__ == "__main__":
    main()

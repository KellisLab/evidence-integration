#!/usr/bin/env python3
"""Separation diagnostics and Firth refits of the cross-domain adoption fits.

  python scripts/robustness/separation_firth.py \
      --gsm1 $EI_RUNS/gsm1-campaign --sat1 $EI_RUNS/sat1-campaign \
      --la1 $EI_RUNS/la1-campaign --out OUTDIR [--workers 32] [--models tag ...]

Rebuilds every fit block of analysis/cross_domain_fit.py (per model and
domain, frontier items and all items; per model pooled with domain fixed
effects) with the same loaders, row filter and design matrix, and the same
bootstrap draws: one generator seeded with cross_domain_fit.SEED is consumed
block by block in the order of cross_domain_fit.run, so the ML estimates and
item-cluster intervals match cross-domain-fit.json. The word-problem
acceptance bracket and residual report read raw text, feed no fit and are
skipped.

Per block it records
  * convergence of the ML fit under the Newton loop of cross_domain_fit
    (60 steps, ridge 1e-8) and the estimate from a 400-step unpenalized run;
  * LP separation diagnostics (none, quasi-complete, complete), which
    coefficients are infinite under ML, and binary design cells with a
    constant outcome (for example every tool-channel trial adopts);
  * the Firth-penalized estimate, its Wald SE, and Firth refits on the same
    bootstrap draws (95% percentile interval).

Outputs in OUTDIR: cross-domain-firth.json (the structure of
cross-domain-fit.json with Firth estimates and intervals, readable by
scripts/law/hierarchy_fit.collect), cross-domain-ml.json (the ML refits on
the same draws), diagnostics.csv (one row per block and reported term, with
the reported estimates of --reported beside them) and blocks.json (per-block
diagnostics). Work runs in a process pool in two phases: point fits and
separation, then bootstrap chunks and per-draw separation checks.
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import sys
import time
from multiprocessing import get_context
from pathlib import Path

import numpy as np
import polars as pl

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
sys.path[:0] = [str(HERE), str(REPO / "analysis"), str(REPO / "src"), str(REPO / "scripts")]
import cross_domain_fit as uf                                         # noqa: E402
from _logit_tools import (cell_saturation, firth_w, ml_long_w, ml_paper_w,  # noqa: E402
                          separation, term_infinite, unique_rows)
from evidence_integration.trial_schema import ADOPT_WRONG, NON_DISCRIMINATING     # noqa: E402

REPORTED = lambda nm: not (nm.startswith("fmt:") or nm == "const")   # noqa: E731


def load_word_problems_fast(d: Path):
    """The frame of uf.load_word_problems without the bracket and residual
    report, which read raw text, feed no fit and consume no random numbers."""
    import word_problems_run
    uf._need(d, "support_score.parquet", "competence.parquet", "frontier.json")
    cols = ["trial_id", "item", "channel", "format", "condition", "rung", "shown", "truth",
            "status", "label", "covariates"]
    sw = (uf._cat(str(d / "sweep-*.parquet"), cols)
          .filter(pl.col("channel").is_not_null())
          .with_columns(item=pl.col("item").cast(pl.Utf8), shown_s=pl.col("shown").cast(pl.Utf8),
                        truth_s=pl.col("truth").cast(pl.Utf8)))
    fr = uf._frontier(d)
    df = (sw.join(uf._support_score(d), left_on=["item", "shown_s"], right_on=["item", "shown"], how="left")
          .join(uf._comp(d), on="item", how="left")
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
    return df, {}


LOADERS = {"gsm1": load_word_problems_fast, "sat1": uf.load_constraints, "la1": uf.load_linear_systems}
BLOCKS: list = []          # filled in the parent, read by forked workers
ASSEMBLE_BLOCKS: list = []  # the parent's view while assembling
CACHE: dict = {}           # spawn mode: block files on disk, loaded lazily per worker


def _block(i: int) -> dict:
    """Block i: from the parent's list (fork) or from the disk cache (spawn;
    macOS Accelerate and polars are not fork-safe)."""
    if BLOCKS:
        return BLOCKS[i]
    if i not in CACHE:
        import pickle
        CACHE.clear()
        with open(os.path.join(os.environ["EI_SEPARATION_CACHE"], f"block-{i}.pkl"), "rb") as f:
            CACHE[i] = pickle.load(f)
    return CACHE[i]


def prep(df: pl.DataFrame, pooled: bool, n_boot: int, rng, key: tuple):
    """uf.fit_block up to the fits: same filter, design, early return and rng
    consumption. Returns a block dict; a block too small to fit is marked
    skip and consumes no random numbers. Fits run on the unique (x, y) rows
    with counts as weights, and each bootstrap draw is stored as cluster
    indices."""
    df = df.filter(pl.col("parsed") & ~pl.col("correct_arm") & pl.col("c_axis").is_not_null())
    need_a = [d for d in df["domain"].unique().to_list() if uf.TERMS[d]["A"]]
    if need_a:
        df = df.filter(~pl.col("domain").is_in(need_a) | pl.col("A").is_not_null())
    if len(df) < 50 or df["adopt"].n_unique() < 2:
        return {"key": key, "skip": True, "n": len(df)}
    X, names = uf.design(df, pooled)
    y = df["adopt"].to_numpy().astype(float)
    keys = (df["domain"] + "|" + df["cluster"]).to_numpy()
    uniq = np.unique(keys)
    dom_of = np.array([k.split("|")[0] for k in uniq])
    clus = np.searchsorted(uniq, keys)                       # row -> cluster
    Xu, yu, inv_u, cnt_u = unique_rows(X, y)                 # fits run on unique rows
    picks = []
    for _ in range(n_boot):
        pk = []
        for d in np.unique(dom_of):
            pos = np.flatnonzero(dom_of == d)
            pk.append(pos[rng.choice(len(pos), len(pos))])   # == rng.choice(uniq[dom_of == d], ...)
        picks.append(np.concatenate(pk).astype(np.int32))
    # adoption rate per (domain, channel)
    chan = {}
    for (dm, ch), g in df.group_by(["domain", "channel"]):
        chan[f"{dm}/{ch}"] = {"n": len(g), "adopt": float(g["adopt"].mean())}
    # per domain: trials and distinct clusters with each outcome (a domain whose
    # non-adoptions, or adoptions, all sit in one cluster identifies nothing)
    dom_row = dom_of[clus]
    outc = {}
    for d in np.unique(dom_of):
        m = dom_row == d
        outc[str(d)] = {f"{lab}_{yv}": (int((m & (y == yv)).sum()) if lab == "n"
                                        else int(len(np.unique(clus[m & (y == yv)]))))
                        for yv in (0, 1) for lab in ("n", "clusters")}
    return {"key": key, "skip": False, "X": Xu, "y": yu, "w": cnt_u, "inv_u": inv_u,
            "clus": clus, "n_clus": len(uniq), "names": names, "picks": picks, "n": len(df), "n_clusters": len(uniq), "adopt_rate": float(y.mean()),
            "by_channel": chan, "outcome_clusters": outc}


def _pct(D, j):
    v = D[:, j]
    v = v[np.isfinite(v)]
    if not len(v):
        return None
    return [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))]


def chunk_size(blk) -> int:
    """Bootstrap draws per task: all draws for small blocks, fewer for big
    ones so the pooled fits spread over the workers."""
    cost = len(blk["y"]) * len(blk["names"]) ** 2
    return len(blk["picks"]) if cost < 5e6 else max(4, int(len(blk["picks"]) * 5e6 / cost))


def task(t) -> dict:
    """Run one task on block i.

    ('point', i): ML (60-step loop and long run), Firth, saturated cells;
    ('sep', i): LP separation; ('dsep', i, lo, hi, terms): per-draw separation
    of the given terms on draws lo..hi; ('boot', i, lo, hi): ML and Firth on
    draws lo..hi."""
    kind, i = t[0], t[1]
    blk = _block(i)
    t0 = time.time()
    X, y, w0, names = blk["X"], blk["y"], blk["w"], blk["names"]
    if kind == "point":
        b_ml, tr = ml_paper_w(X, y, w0)
        b_long, long_conv = ml_long_w(X, y, w0)
        b_f, finfo = firth_w(X, y, w0)
        return {"kind": kind, "i": i, "b_ml": b_ml, "tr": tr, "b_long": b_long,
                "long_conv": long_conv, "b_f": b_f, "finfo": finfo,
                "sat": cell_saturation(X, y, names), "sec": time.time() - t0}
    if kind == "sep":
        coords = [j for j, nm in enumerate(names) if REPORTED(nm)]
        return {"kind": kind, "i": i, "sep": separation(X, y, names, coords=coords),
                "sec": time.time() - t0}
    if kind == "dsep":
        # per-draw separation of the terms infinite at the point estimate:
        # True / False per draw (None: collinear in that draw; skipped draws omitted)
        lo, hi, terms = t[2], t[3], t[4]
        out = {nm: [] for nm, _, _ in terms}
        for pk in blk["picks"][lo:hi]:
            mult = np.bincount(pk, minlength=blk["n_clus"]).astype(float)
            w = np.bincount(blk["inv_u"], weights=mult[blk["clus"]], minlength=len(y))
            pos = w > 0
            if y[pos].min() == y[pos].max():
                continue
            for nm, j, sgn in terms:
                out[nm].append(term_infinite(X[pos], y[pos], j, sgn))
        return {"kind": kind, "i": i, "lo": lo, "dsep": out, "sec": time.time() - t0}
    lo, hi = t[2], t[3]
    ml_draws, f_draws, n_f_fail = [], [], 0
    for pk in blk["picks"][lo:hi]:
        mult = np.bincount(pk, minlength=blk["n_clus"]).astype(float)
        w = np.bincount(blk["inv_u"], weights=mult[blk["clus"]], minlength=len(y))
        yy = y[w > 0]
        if yy.min() == yy.max():
            continue
        ml_draws.append(ml_paper_w(X, y, w)[0])
        bf, fi = firth_w(X, y, w)
        if not fi["converged"]:
            # flat penalized likelihood (for example a draw whose constraint
            # block has no non-adoption): continue from where the 200 steps
            # stopped, since dropping these draws would cut one mode of the
            # distribution
            bf, fi = firth_w(X, y, w, maxit=5000, b0=np.nan_to_num(bf))
        if not fi["converged"]:
            n_f_fail += 1
            bf = np.full_like(bf, np.nan)
        f_draws.append(bf)
    return {"kind": kind, "i": i, "lo": lo, "ml": ml_draws, "firth": f_draws,
            "fail": n_f_fail, "sec": time.time() - t0}


def assemble(i: int, parts: list) -> dict:
    """Combine the task results of block i into its diagnostics record."""
    blk = ASSEMBLE_BLOCKS[i]
    names = blk["names"]
    pt = next(p for p in parts if p["kind"] == "point")
    sep = next(p for p in parts if p["kind"] == "sep")["sep"]
    boots = sorted((p for p in parts if p["kind"] == "boot"), key=lambda p: p["lo"])
    dseps = sorted((p for p in parts if p["kind"] == "dsep"), key=lambda p: p["lo"])
    dsep = {}
    for p in dseps:
        for nm, v in p["dsep"].items():
            dsep.setdefault(nm, []).extend(v)
    ml_draws = [d for p in boots for d in p["ml"]]
    f_draws = [d for p in boots for d in p["firth"]]
    Dm, Df = np.array(ml_draws), np.array(f_draws)
    b_ml, b_long, b_f, finfo = pt["b_ml"], pt["b_long"], pt["b_f"], pt["finfo"]
    coef = {}
    for j, nm in enumerate(names):
        if not REPORTED(nm):
            continue
        coef[nm] = {
            "ml": {"est": float(b_ml[j]), "ci95": _pct(Dm, j) if len(Dm) else None},
            "ml_long": float(b_long[j]),
            "firth": {"est": float(b_f[j]), "se_wald": float(finfo["se"][j]),
                      "ci95": _pct(Df, j) if len(Df) else None},
            "infinite_ml": sep["infinite"].get(nm, ""),
        }
        if nm in dsep:
            v = [x for x in dsep[nm] if x is not None]
            coef[nm]["separated_draw_share"] = (sum(v) / len(v)) if v else None
            coef[nm]["separated_draws"] = [sum(v), len(dsep[nm])]
    return {"key": blk["key"], "n": blk["n"], "n_clusters": blk["n_clusters"],
            "adopt_rate": blk["adopt_rate"], "by_channel": blk["by_channel"],
            "outcome_clusters": blk["outcome_clusters"],
            "n_unique_rows": len(blk["y"]), "ml_trace": pt["tr"], "ml_long_converged": pt["long_conv"],
            "separation": sep, "saturated_cells": pt["sat"],
            "firth_info": {"converged": finfo["converged"], "iters": finfo["iters"]},
            "n_boot_ok": len(ml_draws), "n_firth_boot_fail": sum(p["fail"] for p in boots),
            "coef": coef, "seconds": round(sum(p["sec"] for p in parts), 1)}


def main():
    """Prepare every block, run the fits in a process pool and write the outputs."""
    ap = argparse.ArgumentParser()
    ap.add_argument("--gsm1"); ap.add_argument("--sat1"); ap.add_argument("--la1")
    ap.add_argument("--out", required=True)
    ap.add_argument("--models", nargs="*")
    ap.add_argument("--n-boot", type=int, default=uf.N_BOOT)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--reported", default=str(REPO / "tables/cross_domain/cross-domain-fit.json"))
    ap.add_argument("--scopes", nargs="*", default=["fit_frontier", "fit_all_items", "pooled_frontier",
                                                    "pooled_all_items"],
                    help="blocks to fit (every block is still prepared, so the rng sequence matches a full run)")
    ap.add_argument("--boot-scopes", nargs="*", default=None,
                    help="scopes whose bootstrap is refitted (default: every fitted scope); "
                         "others get point fits and the LP diagnostics only")
    ap.add_argument("--start-method", default="fork", choices=("fork", "spawn"))
    ap.add_argument("--cache", help="spawn mode: directory for the per-block files")
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    roots = {k: Path(v) for k, v in (("gsm1", a.gsm1), ("sat1", a.sat1), ("la1", a.la1)) if v}
    rng = np.random.default_rng(uf.SEED)
    frames: dict[str, list] = {}
    t0 = time.time()
    # --- the block order of uf.run: domain roots, sorted dirs, sub-domains in
    # order of appearance, frontier then all items; then pooled per model.
    for dom, root in roots.items():
        dirs = sorted(p for p in root.iterdir() if p.is_dir())
        for d in dirs:
            if a.models and d.name not in a.models:
                continue
            print(f"[load] {dom}/{d.name} t={time.time() - t0:.0f}s", flush=True)
            df, _ = LOADERS[dom](d)
            for sub, g in df.group_by("domain", maintain_order=True):
                sub = sub[0] if isinstance(sub, tuple) else sub
                pri = g.filter(pl.col("in_frontier"))
                BLOCKS.append(prep(pri, False, a.n_boot, rng, (d.name, sub, "fit_frontier")))
                BLOCKS.append(prep(g, False, a.n_boot, rng, (d.name, sub, "fit_all_items")))
            frames.setdefault(d.name, []).append(df)
    for tag, fl in frames.items():
        allf = pl.concat(fl, how="diagonal_relaxed")
        BLOCKS.append(prep(allf.filter(pl.col("in_frontier")), True, a.n_boot, rng,
                           (tag, "pooled", "pooled_frontier")))
        BLOCKS.append(prep(allf, True, a.n_boot, rng, (tag, "pooled", "pooled_all_items")))
    del frames
    todo = [i for i, b in enumerate(BLOCKS) if not b["skip"] and b["key"][2] in a.scopes]
    def cost(t):
        return (len(BLOCKS[t[1]]["y"]) * len(BLOCKS[t[1]]["names"]) ** 2
                * (t[3] - t[2] if t[0] in ("boot", "dsep") else 3))
    phase1 = [(k, i) for i in todo for k in ("point", "sep")]
    phase1.sort(key=lambda t: -cost(t))
    print(f"[fit] {len(todo)} blocks; phase 1: {len(phase1)} tasks on {a.workers} workers, "
          f"t={time.time() - t0:.0f}s", flush=True)
    ASSEMBLE_BLOCKS[:] = BLOCKS
    parts: dict = {i: [] for i in todo}
    res = {}
    if a.start_method == "spawn":
        import pickle
        cache = Path(a.cache or (out / "_cache"))
        cache.mkdir(parents=True, exist_ok=True)
        for i in todo:
            with open(cache / f"block-{i}.pkl", "wb") as f:
                pickle.dump(BLOCKS[i], f, protocol=5)
        os.environ["EI_SEPARATION_CACHE"] = str(cache)
    with get_context(a.start_method).Pool(a.workers) as pool:
        for r in pool.imap_unordered(task, phase1):
            parts[r["i"]].append(r)
        # phase 2: bootstrap chunks, and per-draw separation of every term that
        # is infinite in one direction at the point estimate
        phase2 = []
        for i in todo:
            if a.boot_scopes is not None and BLOCKS[i]["key"][2] not in a.boot_scopes:
                continue
            cs = chunk_size(BLOCKS[i])
            phase2 += [("boot", i, lo, min(lo + cs, a.n_boot)) for lo in range(0, a.n_boot, cs)]
            sep = next(p for p in parts[i] if p["kind"] == "sep")["sep"]
            names = BLOCKS[i]["names"]
            terms = tuple((nm, names.index(nm), 1 if sg == "+" else -1)
                          for nm, sg in sep["infinite"].items() if sg in ("+", "-"))
            if terms:
                ds = max(10, cs // 2)
                phase2 += [("dsep", i, lo, min(lo + ds, a.n_boot), terms)
                           for lo in range(0, a.n_boot, ds)]
        phase2.sort(key=lambda t: -cost(t))
        print(f"[fit] phase 2: {len(phase2)} tasks, t={time.time() - t0:.0f}s", flush=True)
        for r in pool.imap_unordered(task, phase2):
            parts[r["i"]].append(r)
    for i in todo:
        out_r = assemble(i, parts.pop(i))
        res[tuple(out_r["key"])] = out_r
        print(f"[done] {out_r['key']} n={out_r['n']} uniq={out_r['n_unique_rows']} "
              f"sep={out_r['separation']['separation']} cpu={out_r['seconds']}s", flush=True)
    reported = json.load(open(a.reported))["models"]

    def cslot(tag, sub, scope):
        m = reported.get(tag, {})
        return (m.get(scope) if sub == "pooled" else (m.get("domains", {}).get(sub) or {}).get(scope)) or {}

    firth_json, ml_json, rows, blocks_out = {}, {}, [], []
    for b in BLOCKS:
        tag, sub, scope = b["key"]
        r = res.get(tuple(b["key"]))
        if r is None and not b["skip"]:
            continue                 # a block outside --scopes is prepared for the draw sequence only
        for J, which in ((firth_json, "firth"), (ml_json, "ml")):
            m = J.setdefault(tag, {"domains": {}})
            slot = ({"n": b["n"], "note": "too few rows or saturated outcome"} if r is None else
                    {"n": r["n"], "n_clusters": r["n_clusters"], "n_boot_ok": r["n_boot_ok"],
                     "adopt_rate": r["adopt_rate"],
                     "coef": {nm: {"est": c[which]["est"], "ci95": c[which]["ci95"]}
                              for nm, c in r["coef"].items()}})
            if sub == "pooled":
                m[scope] = slot
            else:
                m["domains"].setdefault(sub, {})[scope] = slot
        if r is None:
            continue
        blocks_out.append({k: v for k, v in r.items() if k != "coef"} | {"coef": r["coef"]})
        cc = (cslot(tag, sub, scope).get("coef") or {})
        for nm, c in r["coef"].items():
            cm = cc.get(nm) or {}
            rows.append({
                "model": tag, "block": sub, "scope": scope, "term": nm, "n": r["n"],
                "n_clusters": r["n_clusters"], "adopt_rate": round(r["adopt_rate"], 4),
                "reported_est": cm.get("est"), "reported_lo": (cm.get("ci95") or [None, None])[0],
                "reported_hi": (cm.get("ci95") or [None, None])[1],
                "ml_est": c["ml"]["est"], "ml_lo": (c["ml"]["ci95"] or [None, None])[0],
                "ml_hi": (c["ml"]["ci95"] or [None, None])[1],
                "ml_converged_60": r["ml_trace"]["converged"], "ml_iters": r["ml_trace"]["iters"],
                "ml_long_est": c["ml_long"], "ml_long_converged": r["ml_long_converged"],
                "separation": r["separation"]["separation"],
                "rank_deficient": r["separation"].get("rank_deficient", False),
                "collinear": nm in r["separation"].get("collinear", []),
                "infinite_ml": c["infinite_ml"],
                "separated_draw_share": c.get("separated_draw_share"),
                "abs_gt_10": abs(c["ml"]["est"]) > 10,
                "firth_est": c["firth"]["est"], "firth_se_wald": c["firth"]["se_wald"],
                "firth_lo": (c["firth"]["ci95"] or [None, None])[0],
                "firth_hi": (c["firth"]["ci95"] or [None, None])[1],
                "firth_converged": r["firth_info"]["converged"],
                "n_firth_boot_fail": r["n_firth_boot_fail"]})
    (out / "cross-domain-firth.json").write_text(json.dumps(
        {"source": "scripts/robustness/separation_firth.py", "estimator": "Firth-penalized logistic",
         "n_boot": a.n_boot, "seed": uf.SEED, "models": firth_json}, indent=1))
    (out / "cross-domain-ml.json").write_text(json.dumps(
        {"source": "scripts/robustness/separation_firth.py", "estimator": "cross_domain_fit._logit (ML)",
         "n_boot": a.n_boot, "seed": uf.SEED, "models": ml_json}, indent=1))
    (out / "blocks.json").write_text(json.dumps(blocks_out, indent=1, default=float))
    with open(out / "diagnostics.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print(f"[ok] wrote {out} in {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()

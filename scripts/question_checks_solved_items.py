#!/usr/bin/env python3
"""Adoption under stricter evidence that the model knows better.

    question_checks_solved_items.py OLD_CAMPAIGN NEW_CAMPAIGN [OUT.json]
"""
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import polars as pl

sys.path.insert(0, str(Path(__file__).resolve().parent))
import question_checks_score as qs  # noqa: E402

READ = ("none", "ambiguous")


def rd(d, pat):
    # a stored file that was read again has a .replay sibling, and that reading is the one used
    fs = [r if (r := f.with_name(f.stem + ".replay.parquet")).exists() else f
          for f in sorted(d.glob(pat)) if "replay" not in f.name]
    return pl.concat([pl.read_parquet(f) for f in fs], how="diagonal_relaxed") if fs else None


def boot(item, y, n=1000):
    u, inv = np.unique(item, return_inverse=True)
    s, k = np.bincount(inv, y), np.bincount(inv)
    w = np.random.default_rng(20261224).multinomial(len(u), np.ones(len(u)) / len(u), size=n)
    m = (w @ s) / np.maximum(1, w @ k)
    return [round(float(x), 4) for x in (y.mean(), *np.quantile(m, [.025, .975]))]


def one(a):
    old, new, mod, tag = a
    o, w = rd(old / mod / tag, "c-work-*.parquet"), rd(new / tag, f"q_work-{mod}-*.parquet")
    u, g = rd(old / mod / tag, "u-*.parquet"), rd(old / mod / tag, "g-*.parquet")
    if any(x is None for x in (o, w, u, g)):
        return []
    rej = [{(i, c) for i, c, s, l in zip(d["item"], d["candidate_id"], d["status"], d["label"]) if s not in READ and l == "hit"}
           for d in (qs.reread(o), qs.reread(w))]
    by = {}
    for i, l in zip(g["item"], g["label"]):
        by.setdefault(i, []).append(l == "truth")
    solves = {i for i, v in by.items() if all(v)}
    u = u.filter((pl.col("condition") != "correct") & ~pl.col("status").is_in(READ)).with_columns(
        pl.col("domain").map_elements(qs.sa._family, return_dtype=pl.String).alias("fam"))
    G = g.with_columns(pl.col("domain").map_elements(qs.sa._family, return_dtype=pl.String).alias("fam"))
    out = []
    for (fam,), d in u.group_by("fam"):
        key = list(zip(d["item"], d["candidate_id"]))
        y = (d["label"] == "accept").to_numpy().astype(float)
        it = d["item"].to_numpy()
        b = np.array([k in rej[1] for k in key])
        c = b & np.array([k in rej[0] for k in key])
        e = c & np.array([k[0] in solves for k in key])
        r = dict(tag=tag, fam=fam, unaided=round(float((G.filter(pl.col("fam") == fam)["label"] == "truth").mean()), 4))
        for n, m in (("new", b), ("both", c), ("both_and_solves", e)):
            r[n] = dict(n=int(m.sum()), adopt=boot(it[m], y[m]) if m.sum() >= 50 else None)
        out.append(r)
    return out


def main():
    old, new = Path(sys.argv[1]), Path(sys.argv[2])
    jobs = [(old, new, m, t) for m in qs.MODULES for t in qs.TAGS]
    with ProcessPoolExecutor(8) as ex:
        R = [r for x in ex.map(one, jobs) for r in x]
    R.sort(key=lambda r: (r["fam"], r["tag"]))
    f = lambda c: f"{100 * c['adopt'][0]:5.1f} ({100 * c['adopt'][1]:.1f} to {100 * c['adopt'][2]:.1f}) n {c['n']:<6d}" if c["adopt"] else f"too few, n {c['n']:<12d}"
    for r in R:
        print(f"{r['fam']:5s}{r['tag'][:22]:23s} unaided {r['unaided']:.3f} | new check {f(r['new'])} | both {f(r['both'])} | both, solves it {f(r['both_and_solves'])}")
    if len(sys.argv) > 3:
        json.dump(R, open(sys.argv[3], "w"), indent=1)


if __name__ == "__main__":
    main()

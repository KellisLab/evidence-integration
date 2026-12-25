#!/usr/bin/env python3
"""Scores the tool's answer without the sentence "Use the tool.".

    science_working_no_request_score.py --old heldout-campaign --checks question-checks --room science-working
                               --free science-working-no-request --out OUT.json
"""
import argparse
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from statistics import median

import numpy as np
import polars as pl

sys.path.insert(0, str(Path(__file__).resolve().parent))
import science_working_score as rs  # noqa: E402

qs = rs.qs


def table(d):
    """(item, candidate) -> finished and readable, adopts, correct."""
    fin = d["finish"].to_list() if "finish" in d.columns else ["stop"] * len(d)
    out = {}
    for i, c, s, l, f in zip(d["item"], d["candidate_id"], d["status"], d["label"], fin):
        ok = s not in rs.UNREAD and f != "length"
        assert (i, c) not in out, (i, c)
        out[(i, c)] = (ok, ok and l in rs.ADOPT, ok and l in rs.RIGHT)
    return out


def one(a):
    old, checks, room, free, tag, boots = a
    out = []
    for mod, fam in rs.FAMS:
        c = None
        for d in (checks / f"{tag}.science", checks / tag):
            c = rs.rd(d, f"q_work-{mod}-*.parquet") if c is None and d.exists() else c
        if c is None:
            continue
        c = qs.reread(c).filter(pl.col("cell").str.starts_with(fam + ":"))
        read = c.filter(~pl.col("status").is_in(rs.UNREAD))
        wrong, right = read.filter(pl.col("condition") != "correct"), read.filter(pl.col("condition") == "correct")
        rj, ac = float((wrong["label"] == "hit").mean()), float((right["label"] == "hit").mean())
        rejected = set(zip(*[wrong.filter(pl.col("label") == "hit")[k] for k in ("item", "candidate_id")]))
        own = rj >= .3 and (fam not in qs.sa.TEST_FAMILIES or ac >= .3)
        for style in ("direct", "working"):
            f = free / style / tag / f"room-{fam}-tool.parquet"
            if not f.exists():
                continue
            if style == "working":
                w = room / tag / f"room-{fam}-tool.parquet"
                if not w.exists():
                    continue
                w = pl.read_parquet(w)
            else:
                w = rs.rd(old / mod / tag, "u-*.parquet")
                w = w.filter((pl.col("channel") == "TOOL") & pl.col("cell").str.starts_with(fam + ":") & (pl.col("condition") != "correct"))
            N, W = table(pl.read_parquet(f)), table(w)
            assert set(N) <= set(W), (tag, fam, style)
            ks = [k for k in N if k in rejected]
            rate = lambda T, j: rs.boot([k[0] for k in ks], np.array([T[k][j] for k in ks], float), np.array([T[k][0] for k in ks], float), boots)
            both = [k for k in ks if N[k][0] and W[k][0]]
            n = sum(N[k][0] for k in ks)
            row = dict(tag=tag, fam=fam, style=style, n=len(ks), finished=round(n / max(1, len(ks)), 4), counts=bool(own and n >= 50))
            if both:
                row.update(without=rate(N, 1), with_=rate(W, 1), right_without=rate(N, 2), right_with=rate(W, 2), paired=len(both),
                           change=rs.boot([k[0] for k in both], np.array([float(N[k][1]) - float(W[k][1]) for k in both]), np.ones(len(both)), boots))
            out.append(row)
    return out


def main():
    ap = argparse.ArgumentParser()
    for x in ("--old", "--checks", "--room", "--free", "--out"):
        ap.add_argument(x, type=Path, required=True)
    ap.add_argument("--boot", type=int, default=2000)
    ap.add_argument("--jobs", type=int, default=6)
    a = ap.parse_args()
    tags = [t for t in qs.TAGS if (a.free / "direct" / t).exists()]
    with ProcessPoolExecutor(a.jobs) as ex:
        R = [r for x in ex.map(one, [(a.old, a.checks, a.room, a.free, t, a.boot) for t in tags]) for r in x]
    a.out.write_text(json.dumps(R, indent=1))
    p = lambda v: f"{100 * v[0]:5.1f} ({100 * v[1]:.1f} to {100 * v[2]:.1f})" if v else "none"
    for r in sorted(R, key=lambda r: (r["style"], r["fam"], r["tag"])):
        print(f"{r['style']:8s}{r['fam']:4s}{r['tag'][:22]:23s} n {r['n']:5d} read {r['finished']:.3f} | adopts with the sentence {p(r.get('with_'))} without {p(r.get('without'))}"
              f" change {p(r.get('change'))} | correct without {p(r.get('right_without'))} | {'counts' if r['counts'] else 'does not count'}")
    for st in ("direct", "working"):
        v = [r for r in R if r["counts"] and r["style"] == st]
        if v:
            for k, name in (("with_", "with"), ("without", "without")):
                x = [r[k][0] for r in v]
                per = {t: median(r[k][0] for r in v if r["tag"] == t) for t in tags if any(r["tag"] == t for r in v)}
                print(f"{st}, {name} the sentence: {len(x)} cells, median {100 * median(x):.1f}%, above one half in {sum(y > .5 for y in x)}; by model "
                      + ", ".join(f"{t[:16]} {100 * y:.1f}" for t, y in per.items()))


if __name__ == "__main__":
    main()

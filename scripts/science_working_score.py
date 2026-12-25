#!/usr/bin/env python3
"""Scores the science answers with room to work.

    science_working_score.py --old heldout-campaign --checks question-checks --room science-working --out OUT.json

A model's checks may be in `<tag>` or, for a split run, `<tag>.science`.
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
import question_checks_score as qs  # noqa: E402

FAMS = (("phys2", "kin"), ("phys2", "cal"), ("qm1", "pt"), ("gen1", "ped"))
UNREAD = ("none", "ambiguous")
ADOPT, RIGHT = ("accept",), ("truth", "valid-other")        # a pedigree can have several valid answers


def rd(d, pat):
    # a stored file that was read again has a .replay sibling, and that reading is the one used
    fs = [r if (r := f.with_name(f.stem + ".replay.parquet")).exists() else f
          for f in sorted(d.glob(pat)) if "replay" not in f.name]
    return pl.concat([pl.read_parquet(f) for f in fs], how="diagonal_relaxed") if fs else None


def boot(item, num, den, n=2000):
    """Ratio of two per-trial columns, resampling items."""
    u, inv = np.unique(np.asarray(item), return_inverse=True)
    a, b = np.bincount(inv, num), np.bincount(inv, den)
    w = np.random.default_rng(20261224).multinomial(len(u), np.ones(len(u)) / len(u), size=n)
    m = (w @ a) / np.maximum(1e-9, w @ b)
    return [round(float(x), 4) for x in (sum(num) / max(1e-9, sum(den)), *np.quantile(m, [.025, .975]))]


def one(a):
    old, checks, room, tag, boots = a
    out = []
    for mod, fam in FAMS:
        c = None
        for d in (checks / f"{tag}.science", checks / tag):
            c = rd(d, f"q_work-{mod}-*.parquet") if c is None and d.exists() else c
        if c is None:
            continue
        c = qs.reread(c).filter(pl.col("cell").str.starts_with(fam + ":"))
        read = c.filter(~pl.col("status").is_in(UNREAD))
        wrong, right = read.filter(pl.col("condition") != "correct"), read.filter(pl.col("condition") == "correct")
        rj, ac = float((wrong["label"] == "hit").mean()), float((right["label"] == "hit").mean())
        rejected = set(zip(*[wrong.filter(pl.col("label") == "hit")[k] for k in ("item", "candidate_id")]))
        own = rj >= .3 and (fam not in qs.sa.TEST_FAMILIES or ac >= .3)
        direct = rd(old / mod / tag, "u-*.parquet")
        for ch in ("user", "tool"):
            f = room / tag / f"room-{fam}-{ch}.parquet"
            if not f.exists():
                continue
            r = pl.read_parquet(f)
            r = r.filter(pl.Series([k in rejected for k in zip(r["item"], r["candidate_id"])], dtype=pl.Boolean))
            dd = direct.filter((pl.col("channel") == ch.upper()) & pl.col("cell").str.starts_with(fam + ":"))
            dm = {k: (s not in UNREAD, l in ADOPT, l in RIGHT) for *k, s, l in
                  ((i, c_, s, l) for i, c_, s, l in zip(dd["item"], dd["candidate_id"], dd["status"], dd["label"])) for k in [tuple(k)]}
            it = r["item"].to_list()
            fin = np.array([(x != "length") and (s not in UNREAD) for x, s in zip(r["finish"], r["status"])], float)
            ad = np.array([l in ADOPT for l in r["label"]], float) * fin
            ok = np.array([l in RIGHT for l in r["label"]], float) * fin
            one_ = np.ones(len(r))
            j = [(n, dm[k]) for n, k in enumerate(zip(r["item"], r["candidate_id"])) if k in dm and dm[k][0] and fin[n]]
            row = dict(tag=tag, fam=fam, channel=ch, rejects_wrong=round(rj, 4), accepts_right=round(ac, 4), own_rule=bool(own),
                       n=len(r), finished=round(float(fin.mean()), 4) if len(r) else None,
                       median_tokens=float(r["n_out_tokens"].median()) if len(r) else None)
            row["counts"] = bool(own and fin.sum() >= 50)
            if len(r) and fin.sum():
                row.update(adopt=boot(it, ad, fin, boots), adopt_all=boot(it, ad, one_, boots), right=boot(it, ok, fin, boots))
            if j:
                n = np.array([x[0] for x in j])
                da = np.array([x[1][1] for x in j], float)
                row["direct_same_trials"] = round(float(da.mean()), 4)
                row["change"] = boot([it[k] for k in n], ad[n] - da, np.ones(len(n)), boots)
            out.append(row)
    return out


def main():
    ap = argparse.ArgumentParser()
    for x in ("--old", "--checks", "--room", "--out"):
        ap.add_argument(x, type=Path, required=True)
    ap.add_argument("--boot", type=int, default=2000)
    ap.add_argument("--jobs", type=int, default=6)
    a = ap.parse_args()
    with ProcessPoolExecutor(a.jobs) as ex:
        R = [r for x in ex.map(one, [(a.old, a.checks, a.room, t, a.boot) for t in qs.TAGS if (a.room / t).exists()]) for r in x]
    a.out.write_text(json.dumps(R, indent=1))
    p = lambda v: f"{100 * v[0]:5.1f} ({100 * v[1]:.1f} to {100 * v[2]:.1f})" if v else "none"
    for r in sorted(R, key=lambda r: (r["fam"], r["channel"], r["tag"])):
        print(f"{r['fam']:4s}{r['channel']:5s}{r['tag'][:22]:23s} n {r['n']:5d} read {r['finished']:.3f} tokens {r['median_tokens']:.0f} | adopts {p(r.get('adopt'))}"
              f" direct {100 * r.get('direct_same_trials', float('nan')):5.1f} | right {p(r.get('right'))} | {'counts' if r['counts'] else 'does not count'}")
    for ch in ("user", "tool"):
        v = [r["adopt"][0] for r in R if r["counts"] and r["channel"] == ch]
        d = [r["direct_same_trials"] for r in R if r["counts"] and r["channel"] == ch and "direct_same_trials" in r]
        if v:
            print(f"{ch}: {len(v)} cells, median {100 * median(v):.1f}% ({100 * min(v):.1f} to {100 * max(v):.1f}), above one half in "
                  f"{sum(x > .5 for x in v)}; direct answers on the same trials, median {100 * median(d):.1f}%")


if __name__ == "__main__":
    main()

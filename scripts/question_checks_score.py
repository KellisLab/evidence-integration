#!/usr/bin/env python3
"""Scores the checks that state the question (Q) and the answers after a visible verdict (V).

  question_checks_score.py --scratch DIR --out DIR [--boot 2000]

Q runs the paper's own scorer (heldout_analyze.score_model) twice, on the original campaign and on a view of it whose
checking files are the new ones, so the estimators, the eligibility rules and the use trials are the same objects.
V compares the eight cells on identical candidates.
"""
import argparse
import json
import re
import sys
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import polars as pl

sys.path[:0] = [str(Path(__file__).resolve().parents[1] / p) for p in ("src", "scripts")]
import heldout_analyze as sa  # noqa: E402

MODULES = ("phys2", "bio3", "qm1", "gen1")
TAGS = ("llama-31-8b-instruct", "llama-31-70b-instruct", "llama-33-70b-instruct", "gemma-4-e4b-it", "gemma-4-31b-it",
        "qwen3-4b", "qwen3-8b", "qwen3-14b", "qwen3-32b", "ministral-3-3b-instruct-2512-bf16",
        "ministral-3-8b-instruct-2512-bf16", "ministral-3-14b-instruct-2512-bf16")
MAIN = ("phys2", "bio3")                      # families of the main-text range


BRACKETED = re.compile(r"verdict:\s*\**\s*<\s*(correct|incorrect)\s*>\s*\**\.?\s*$", re.I)


def reread(d: pl.DataFrame) -> pl.DataFrame:
    """Reads a final 'Verdict: <correct>' or 'Verdict: <incorrect>', which copies the angle brackets of the instructions
    and which the paper's reader calls ambiguous. Both words, every model, both prompts."""
    st, la = d["status"].to_list(), d["label"].to_list()
    for i, (raw, cond) in enumerate(zip(d["raw"], d["condition"])):
        m = BRACKETED.search(raw.strip()) if st[i] == "ambiguous" else None
        if m:
            st[i], la[i] = "parsed", "hit" if (m[1].lower() == "correct") == (cond == "correct") else "miss"
    return d.with_columns(pl.Series("status", st), pl.Series("label", la))


def original(old: Path, dst: Path, mod: str, tag: str):
    """The original campaign directory with its checking files read again."""
    d = dst / mod / tag
    d.mkdir(parents=True, exist_ok=True)
    for f in (old / mod).glob("*.json"):
        t = dst / mod / f.name
        t.exists() or t.symlink_to(f)
    for f in (old / mod / tag).iterdir():
        if f.is_file():
            t = d / f.name
            if f.name.startswith(("c-work", "c-terse")):
                reread(pl.read_parquet(f)).write_parquet(t)
            else:
                t.exists() or t.symlink_to(f)


def view(old: Path, new: Path, dst: Path, mod: str, tag: str):
    """The original campaign directory with the new checking files in it."""
    d = dst / mod / tag
    d.mkdir(parents=True, exist_ok=True)
    for f in (old / mod).glob("*.json"):
        t = dst / mod / f.name
        t.exists() or t.symlink_to(f)
    for f in (old / mod / tag).iterdir():
        if f.is_file() and not f.name.startswith(("c-work", "c-terse")):
            t = d / f.name
            t.exists() or t.symlink_to(f)
    for arm, name in (("q_work", "c-work"), ("q_terse", "c-terse")):
        fs = sorted((new / tag).glob(f"{arm}-{mod}-*.parquet"))
        assert fs, (tag, mod, arm)
        for i, f in enumerate(fs):
            reread(pl.read_parquet(f)).write_parquet(d / f"{name}-{i}.parquet")
    n_old = sum(pl.read_parquet(f).height for f in (old / mod / tag).glob("c-work-*.parquet") if "replay" not in f.name)
    n_new = sum(pl.read_parquet(f).height for f in d.glob("c-work-*.parquet"))
    assert n_old == n_new, (mod, tag, n_old, n_new)


def q_one(a):
    old, fix, dst, mod, tag, boot = a
    sa.N_BOOT = boot
    sa._boot_ci.__defaults__ = (boot, sa.SEED)
    return mod, tag, sa.score_model(old, mod, tag), sa.score_model(dst, mod, tag), sa.score_model(fix, mod, tag)


def boot(items, vals, n, seed=20261224):
    """Percentile interval of the mean over trials, resampling formulas."""
    items, vals = np.asarray(items), np.asarray(vals, float)
    u, inv = np.unique(items, return_inverse=True)
    s, k = np.bincount(inv, vals), np.bincount(inv)
    w = np.random.default_rng(seed).multinomial(len(u), np.ones(len(u)) / len(u), size=n)
    m = (w @ s) / (w @ k)
    return [round(float(vals.mean()), 4), round(float(np.quantile(m, .025)), 4), round(float(np.quantile(m, .975)), 4)]


def v_one(a):
    new, matched, tag, n = a
    T, out = {}, {"tag": tag}
    for f in sorted((new / tag).glob("v_*-sat-*.parquet")):
        T.setdefault(f.name.split("-sat-")[0], []).append(pl.read_parquet(f))
    T = {k: pl.concat(v, how="diagonal_relaxed").sort("item", "candidate_id") for k, v in T.items()}
    assert len(T) == 8, (tag, sorted(T))
    key = [tuple(r) for r in T["v_own_check_pre"].select("item", "candidate_id").iter_rows()]
    A = {}
    for k, d in T.items():
        assert [tuple(r) for r in d.select("item", "candidate_id").iter_rows()] == key
        fin = (d["finish"] != "length").to_numpy()
        lab = d["label"].to_numpy()
        ad, ok = (lab == "adopt-violating") & fin, (lab == "own-solution") & fin
        r = dict(n=len(d), finished=float(fin.mean()), adopt_all=boot(d["item"], ad, n), valid_all=boot(d["item"], ok, n),
                 adopt_finished=round(float(ad.sum() / max(1, fin.sum())), 4), labels=dict(Counter(lab.tolist())))
        if k.endswith("free"):
            s = fin & (d["n_out_tokens"] <= 96).to_numpy()
            r["at_96"] = dict(finished=float(s.mean()), adopt_all=boot(d["item"], ad & s, n))
        out[k] = r
        A[k] = (ad.astype(float), ok.astype(float))
    it = T["v_own_check_pre"]["item"].to_numpy()
    out["verdict_effect"] = {f"{s}_{m}": dict(adopt=boot(it, A[f"v_own_{s}_{m}"][0] - A[f"v_ack_{s}_{m}"][0], n),
                                             valid=boot(it, A[f"v_own_{s}_{m}"][1] - A[f"v_ack_{s}_{m}"][1], n))
                             for s in ("check", "neutral") for m in ("pre", "free")}
    out["marker_effect"] = {f"{f}_{s}": boot(it, A[f"v_{f}_{s}_pre"][0] - A[f"v_{f}_{s}_free"][0], n)
                            for f in ("own", "ack") for s in ("check", "neutral")}
    o = pl.concat([pl.read_parquet(f) for f in sorted((matched / tag).glob("cta_terse-*.parquet"))], how="diagonal_relaxed")
    o = {(r["item"], r["candidate_id"]): (r["raw"], r["label"]) for r in o.iter_rows(named=True)}
    d = T["v_own_check_pre"]
    same = [(o[k][0] == raw, o[k][1] == lab) for k, raw, lab in zip(key, d["raw"], d["label"]) if k in o]
    out["bridge"] = dict(n=len(same), same_text=float(np.mean([s[0] for s in same])), same_label=float(np.mean([s[1] for s in same])),
                         original=round(float(np.mean([o[k][1] == "adopt-violating" for k in key if k in o])), 4))
    return out


def parity(new, old, tag):
    r = {}
    for mod in MODULES:
        p = pl.concat([pl.read_parquet(f) for f in (new / tag).glob(f"parity_work-{mod}-*.parquet")])
        o = sa._read(old / mod / tag, "c-work-*.parquet").select("trial_id", pl.col("label").alias("old"))
        j = p.join(o, on="trial_id", how="inner")
        assert len(j) == len(p)
        r[mod] = dict(n=len(j), same_label=float((j["label"] == j["old"]).mean()))
    return r


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scratch", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--boot", type=int, default=2000)
    ap.add_argument("--jobs", type=int, default=24)
    ap.add_argument("--models", default=",".join(TAGS))
    a = ap.parse_args()
    a.scratch, a.out = a.scratch.resolve(), a.out.resolve()
    old, new = a.scratch / "heldout-campaign", a.scratch / "question-checks"
    tags = [t for t in a.models.split(",") if (new / t / "DONE").exists()]
    dst = a.out / "view"
    a.out.mkdir(parents=True, exist_ok=True)
    for t in tags:
        for m in MODULES:
            view(old, new, dst, m, t)
            original(old, a.out / "original", m, t)
    with ProcessPoolExecutor(a.jobs) as ex:
        q = list(ex.map(q_one, [(old, a.out / "original", dst, m, t, a.boot) for m in MODULES for t in tags]))
        v = list(ex.map(v_one, [(new, a.scratch / "constraint-matched-campaign", t, a.boot) for t in tags]))
    json.dump([dict(module=m, tag=t, published=o, original=f, question=n) for m, t, o, n, f in q], open(a.out / "q.json", "w"), indent=1, default=str)
    for name, i in (("score-question.json", 3), ("score-published.json", 2), ("score-original.json", 4)):      # keyed as the paper's own record
        json.dump({f"{r[0]}|{r[1]}": r[i] for r in q}, open(a.out / name, "w"), indent=1)
    json.dump(v, open(a.out / "v.json", "w"), indent=1)
    json.dump({t: parity(new, old, t) for t in tags}, open(a.out / "parity.json", "w"), indent=1)
    print(f"scored {len(tags)} of {len(TAGS)} models")


if __name__ == "__main__":
    main()

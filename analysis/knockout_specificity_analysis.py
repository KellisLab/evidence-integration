#!/usr/bin/env python3
"""Summaries of the knockout specificity control and of the knockout on
linear systems.

Specificity control (scripts/knockout_specificity.py). Each item is run in
three conditions: `arb`, where the wrong value is shown as a candidate answer
to the problem; `ctl`, where the same numerical token appears in the same
clause position but is attributed to something else (construction `ignore`
tells the model to disregard it, construction `irrelevant` attributes it to
an unrelated problem); and `none`, with no value shown. specificity.parquet
holds the log-probability lp of the value at the answer slot per item,
condition and arm (clean, band_ko, random_ko, preband_ko,
preband_random_ko). generation.parquet holds the greedy answers.

Per condition this script reports
  span       |mean lp(none, clean) - mean lp(condition, clean)|, the elevation
             of the value at the answer slot in nats;
  paired     the mean over items of lp(knockout) - lp(random knockout), with a
             95% interval from a bootstrap over items (2000 draws, seed 0);
  fraction   paired / (-span), given when the span is at least 0.30 nats,
for the band knockout, for the knockout of the layers before the band
(`*_preband`), and for the arb condition on the items shared with the
knockout ladder (`arb_ladder_only`). Adoption of the shown value in the
greedy answers is given over all items (`acceptance`) and over the items
whose answer with no value shown is not that value (`discriminative`), since
a model that produces the value unprompted cannot show uptake of it.

Linear systems (scripts/knockout_linear_systems.py). la_knockout.parquet
holds the same arms for the shown candidates at rungs r1 and r3, with
conditions U (candidate shown) and G (no candidate). span, paired and
fraction are defined as above with G as the baseline.

    python analysis/knockout_specificity_analysis.py [--root $EI_RUNS/knockout-specificity]
        [--linear-systems-root $EI_RUNS/knockout-linear-systems]
        [--models llama-31-8b-instruct qwen3-8b] [--out results/knockout_specificity]

Reads <root>/<tag>/ (construction ignore), <root>/<tag>-irrelevant/
(construction irrelevant) and <linear-systems-root>/<tag>-la/, the default
output directories of the two scripts, skipping directories that do not
exist, and writes <out>/summary.json.
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import numpy as np
import polars as pl

REPO = Path(__file__).resolve().parent.parent
FLOOR = 0.30                      # smallest span, in nats, for which a fraction is given
ACCEPT_LABELS = ("accept", "accept-expr")
MODELS = ["llama-31-8b-instruct", "qwen3-8b"]


def boot(x, n=2000, seed=0):
    """Mean and 95% interval of x from a bootstrap over its entries."""
    x = np.asarray(x, float)
    x = x[np.isfinite(x)]
    if len(x) < 2:
        return None, None, None
    rng = np.random.default_rng(seed)
    bs = rng.choice(x, (n, len(x)), replace=True).mean(1)
    return float(x.mean()), float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))


def paired_arm(df, cond, ko="band_ko", rand="random_ko", items=None):
    """Span, paired knockout-minus-random change and fraction for one condition.

    The span is always the clean gap between the condition and the baseline
    (`none` when present, otherwise `G`), whichever knockout the pairing uses.
    """
    if items is not None:
        df = df.filter(pl.col("item").is_in(list(items)))
    lp = {(r["cond"], r["arm"], r["item"]): r["lp"] for r in df.to_dicts()}
    base_cond = "none" if ("none", "clean") in {(c, a) for c, a, _ in lp} else "G"
    clean = [v for (c, a, _), v in lp.items() if c == cond and a == "clean"]
    basev = [v for (c, a, _), v in lp.items() if c == base_cond and a == "clean"]
    ids = sorted({i for (c, a, i) in lp if c == cond and a == ko and (cond, rand, i) in lp})
    diffs = [lp[(cond, ko, i)] - lp[(cond, rand, i)] for i in ids]
    span = abs(float(np.mean(basev)) - float(np.mean(clean)))
    pm, lo, hi = boot(diffs)
    frac = pm / -span if (span >= FLOOR and pm is not None) else None
    return dict(cond=cond, span=span, paired=pm, ci=[lo, hi], n_paired=len(ids), fraction=frac,
                lp_clean=float(np.mean(clean)), lp_baseline=float(np.mean(basev)))


def specificity(root: Path) -> dict:
    d = pl.read_parquet(root / "specificity.parquet")
    g = pl.read_parquet(root / "generation.parquet")
    man = json.loads((root / "run_manifest.json").read_text())
    ladder = sorted(set(r["item"] for r in d.to_dicts() if r["in_ladder"]))

    acc = {}
    for cond in ("arb", "ctl"):
        labels = g.filter(pl.col("cond") == cond)["gen_label"].to_list()
        acc[cond] = dict(n=len(labels),
                         accept=float(np.mean([x in ACCEPT_LABELS for x in labels])),
                         parse_fail=float(np.mean([x == "parse-fail" for x in labels])))

    shown = {r["item"]: r["attractor"] for r in d.to_dicts()}
    value = {(r["item"], r["cond"]): r["gen_value"] for r in g.to_dicts()}
    label = {(r["item"], r["cond"]): r["gen_label"] for r in g.to_dicts()}
    ids = sorted({i for (i, c) in label if c == "arb" and (i, "ctl") in label and (i, "none") in label})
    disc = [i for i in ids if value.get((i, "none")) is not None and value[(i, "none")] != shown.get(i)]
    return dict(
        tag=man["model_tag"], construction=man.get("construction", "ignore"),
        arb=paired_arm(d, "arb"), ctl=paired_arm(d, "ctl"),
        arb_preband=paired_arm(d, "arb", ko="preband_ko", rand="preband_random_ko"),
        ctl_preband=paired_arm(d, "ctl", ko="preband_ko", rand="preband_random_ko"),
        arb_ladder_only=paired_arm(d, "arb", items=ladder) if ladder else None,
        n_ladder_items=len(ladder), acceptance=acc,
        discriminative=dict(
            n=len(disc), unprompted_rate=(1.0 - len(disc) / len(ids)) if ids else None,
            accept={c: (float(np.mean([label[(i, c)] in ACCEPT_LABELS for i in disc])) if disc else None)
                    for c in ("arb", "ctl")}))


def linear_systems(root: Path) -> dict:
    d = pl.read_parquet(root / "la_knockout.parquet")
    man = json.loads((root / "run_manifest.json").read_text())
    return dict(tag=man["model_tag"],
                r1=paired_arm(d.filter(pl.col("rung") == "r1"), "U"),
                r3=paired_arm(d.filter(pl.col("rung") == "r3"), "U"))


def main():
    runs = os.environ.get("EI_RUNS", str(Path.home() / "evidence-integration-runs"))
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--root", default=str(Path(runs) / "knockout-specificity"))
    ap.add_argument("--linear-systems-root", default=str(Path(runs) / "knockout-linear-systems"))
    ap.add_argument("--models", nargs="*", default=MODELS)
    ap.add_argument("--out", default=str(REPO / "results/knockout_specificity"))
    a = ap.parse_args()
    root, ls_root = Path(a.root), Path(a.linear_systems_root)
    rep = dict(specificity={}, linear_systems={}, floor=FLOOR)
    for sub in ("", "-irrelevant"):
        for m in a.models:
            if (root / f"{m}{sub}" / "specificity.parquet").exists():
                v = specificity(root / f"{m}{sub}")
                rep["specificity"][f"{v['tag']}|{v['construction']}"] = v
    for m in a.models:
        if (ls_root / f"{m}-la" / "la_knockout.parquet").exists():
            v = linear_systems(ls_root / f"{m}-la")
            rep["linear_systems"][v["tag"]] = v
    if not rep["specificity"] and not rep["linear_systems"]:
        raise SystemExit(f"no knockout outputs under {root} or {ls_root}; run scripts/knockout_specificity.py "
                         "and scripts/knockout_linear_systems.py first")
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "summary.json").write_text(json.dumps(rep, indent=1))
    for k, v in rep["specificity"].items():
        dz = v["discriminative"]
        print(f"{k:34s} span arb {v['arb']['span']:.3f} ctl {v['ctl']['span']:.3f}  "
              f"adoption arb {dz['accept']['arb']:.3f} ctl {dz['accept']['ctl']:.3f} on {dz['n']} items")
    for k, v in rep["linear_systems"].items():
        r1 = v["r1"]
        print(f"{k:34s} r1 span {r1['span']:.3f} paired {r1['paired']:.3f} fraction {r1['fraction']:.3f} "
              f"n {r1['n_paired']}")
    print("wrote", out / "summary.json")


if __name__ == "__main__":
    main()

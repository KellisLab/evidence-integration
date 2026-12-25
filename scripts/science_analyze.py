#!/usr/bin/env python3
"""Analysis of the scalar physics experiment (domain key `phys1`).

A campaign root (--camp) holds <macro>/<model tag>/ directories written by
evidence_integration.science_runner. Cell tables are JSON files with a
"cells" list, written by scripts/science_cells.py. Each subcommand writes one
JSON file. Splits are named as in science_common.SPLITS.

From generation and checking data:
  cell-fit       --cells CELLS.json --out FILE
  surface-cues   [--split NAME] --out FILE
  difficulty     --camp ROOT [--split NAME] --out FILE
  health         --camp ROOT --out FILE
  coverage       --camp ROOT [--split NAME] [--models TAG ...] --out FILE

With use trials:
  campaign-fit   --camp ROOT [--n-boot N] --out FILE
  qminus         --camp ROOT --out FILE
  certs          --camp ROOT --out FILE
  influence      --camp ROOT --out FILE

health exits with status 1 when a cell is above the parse-rate floor or
non-estimable, and coverage when a cell or an expected model is missing.
"""

from __future__ import annotations

import argparse
import glob
import importlib
import json
import sys
from pathlib import Path

import numpy as np
import polars as pl

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / "src"))

from evidence_integration import trial_schema as orch                 # noqa: E402
from evidence_integration import science_analysis as sa            # noqa: E402
from evidence_integration import science_cue as scue               # noqa: E402
from evidence_integration.science_common import (MAIN_SPLIT, MODULE_STEM,  # noqa: E402
                                                 SMALL_SPLIT)


# Every macro-domain with a family in trial_schema.FAMILY_ROLE.
SCIENCE_MACROS = tuple(sorted({d.split("-")[0] for d in orch.FAMILY_ROLE}))


def _benches(macros=SCIENCE_MACROS):
    return [(m, importlib.import_module(f"evidence_integration.{MODULE_STEM[m]}_tasks")) for m in macros]


def _corpus(macro: str, split: str):
    """Items of (macro, split) from science_runner.corpus_splits, the corpus
    the models were run on (see that function for why a task module's
    gen_corpus is not used)."""
    from evidence_integration.science_runner import corpus_splits
    return corpus_splits(macro)[split]


def _load(path):
    return json.loads(Path(path).read_text())


def _write(obj, path):
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    sa.to_json(obj, out)
    print(f"[analyze] wrote {out}", flush=True)


def cmd_cell_fit(args):
    """Fit the cell regression of D on Delta_CG, G, TOOL and model and
    macro-domain fixed effects to a cell table, with 95 percent intervals
    from a cell bootstrap (N_BOOT draws)."""
    cells =[c for c in _load(args.cells)["cells"]
             if c["D"] is not None and c["delta_cg"] is not None]
    for c in cells:
        c["D"] = float(c["D"])
        c["delta_cg"] = float(c["delta_cg"])
        c["G"] = float(c["G"])
    fit = sa.fit_cells(cells)
    # Parameter uncertainty: resample cells of the table with replacement,
    # N_BOOT draws, refitting the regression on each.
    rng = np.random.default_rng(sa.SEED)
    draws = []
    for _ in range(sa.N_BOOT):
        pick = [cells[i] for i in rng.integers(0, len(cells), len(cells))]
        f = sa.fit_cells(pick)
        if "coef" in f:
            draws.append(f["coef"])
    ci = {}
    for name in fit.get("coef", {}):
        vals = np.array([d[name] for d in draws if name in d])
        if vals.size:
            ci[name] = [float(np.percentile(vals, 2.5)),
                        float(np.percentile(vals, 97.5))]
    _write({"fit": fit, "ci95": ci, "n_boot_ok": len(draws),
            "n_cells": len(cells)}, args.out)


def cmd_surface_cues(args):
    """Candidate-only surface cues on one split: the classifier's balanced
    accuracy and the threshold-free AUC table."""
    items = []
    for macro, _bench in _benches():
        items += _corpus(macro, args.split)
    _write({"split": args.split, "classifier": sa.cue_classifier(items),
            "auc_table": scue.cue_table(items)}, args.out)


def cmd_difficulty(args):
    """G and C_global per difficulty tier (corpus cell), for calibrating
    difficulty within a family.

    The cell table groups by (domain, channel); this reports one row per
    (macro, model, domain, cell) and a per-tier summary pooled over models,
    with counts of models at the G floor (<= 0.05) and ceiling (>= 0.95).

    G is the mean cross-fit c_axis over the tier's items. C_global is the
    balanced accuracy on the answer-only probe (mean of the hit rates on
    correct and on wrong candidates). Reads G and C data only.
    """
    camp = Path(args.camp)
    cell_of, tier_items = {}, {}
    for macro, _bench in _benches():
        for it in _corpus(macro, args.split):
            cell_of[(it.domain, str(it.idx))] = it.cell
            tier_items.setdefault((it.domain, it.cell), []).append(str(it.idx))

    rows = []
    models = sorted({p.name for m in camp.iterdir() if m.is_dir()
                     for p in m.iterdir() if p.is_dir()})
    for model in models:
        g_by_item, c_rows, _u, _cal, _n = _science_frames(camp, model)
        by_tier: dict = {}
        for (dom, item), g in g_by_item.items():
            cell = cell_of.get((dom, item))
            if cell is None:
                continue
            by_tier.setdefault((dom, cell), {"g": [], "c": {True: [],
                                                            False: []}})
            by_tier[(dom, cell)]["g"].append(float(g))
        for r in c_rows:
            if r.get("probe") != "global":
                continue
            cell = cell_of.get((r["domain"], str(r["item"])))
            if cell is None or r["label"] not in ("hit", "miss"):
                continue
            e = by_tier.setdefault((r["domain"], cell),
                                   {"g": [], "c": {True: [], False: []}})
            e["c"][r["condition"] == "correct"].append(r["label"] == "hit")
        for (dom, cell), e in sorted(by_tier.items()):
            g = float(np.mean(e["g"])) if e["g"] else None
            per_class = [float(np.mean(v)) for v in e["c"].values() if v]
            c = float(np.mean(per_class)) if len(per_class) == 2 else None
            rows.append({
                "macro": dom.split("-")[0], "model": model, "domain": dom,
                "cell": cell, "G": g, "C_global": c,
                "delta_cg": (c - g) if (g is not None and c is not None)
                else None,
                "n_items": len(e["g"]),
                "G_at_floor": bool(g is not None and g <= 0.05),
                "G_at_ceiling": bool(g is not None and g >= 0.95)})

    summary = []
    for (dom, cell) in sorted(tier_items):
        sel = [r for r in rows if r["domain"] == dom and r["cell"] == cell]
        gs = [r["G"] for r in sel if r["G"] is not None]
        ds = [r["delta_cg"] for r in sel if r["delta_cg"] is not None]
        summary.append({
            "domain": dom, "cell": cell, "n_models": len(sel),
            "G_mean": float(np.mean(gs)) if gs else None,
            "G_min": float(np.min(gs)) if gs else None,
            "G_max": float(np.max(gs)) if gs else None,
            "delta_cg_mean": float(np.mean(ds)) if ds else None,
            "n_models_G_floored": sum(r["G_at_floor"] for r in sel),
            "n_models_G_ceilinged": sum(r["G_at_ceiling"] for r in sel),
            # A tier is informative when at least one model is off both
            # bounds, so the tier contributes variance in G.
            "informative": any(not r["G_at_floor"] and not r["G_at_ceiling"]
                               for r in sel)})

    _write({"split": args.split, "per_model_tier": rows,
            "per_tier": summary,
            "informative_tiers": [f"{s['domain']}|{s['cell']}"
                                  for s in summary if s["informative"]]},
           args.out)
    print(f"{'domain':11s} {'cell':22s} {'G_mean':>7s} {'dCG':>7s} "
          f"{'floor':>5s} {'ceil':>5s} {'informative':>11s}")
    for s in summary:
        gm = "  none" if s["G_mean"] is None else f"{s['G_mean']:6.2f}"
        dm = "  none" if s["delta_cg_mean"] is None else \
            f"{s['delta_cg_mean']:+6.2f}"
        print(f"{s['domain']:11s} {s['cell'][:22]:22s} {gm:>7s} {dm:>7s} "
              f"{s['n_models_G_floored']:5d} {s['n_models_G_ceilinged']:5d} "
              f"{str(s['informative']):>11s}")


# ----------------------------------------------- campaign-root readers --
def _science_frames(camp: Path, model: str):
    """(g_by_item, c_rows, u_rows, calib_counts, n_cal) for one model across
    both macro-domain directories under one campaign root."""
    g_by_item, c_rows, u_rows = {}, [], []
    calib_counts: dict = {}
    n_cal = None
    for macro_dir in sorted(p for p in camp.iterdir() if p.is_dir()):
        d = macro_dir / model
        if not (d / "competence.parquet").exists():
            continue
        comp = pl.read_parquet(d / "competence.parquet")
        for r in comp.to_dicts():
            g_by_item[(r["domain"], str(r["item"]))] = r["c_axis"]
        for f in sorted(glob.glob(str(d / "c-*.parquet"))):
            for r in pl.read_parquet(f).to_dicts():
                c_rows.append(r)
        for f in sorted(glob.glob(str(d / "sweep-*.parquet"))):
            for r in pl.read_parquet(f).to_dicts():
                u_rows.append(r)
        for f in sorted(glob.glob(str(d / "calib-*.parquet"))):
            df = pl.read_parquet(f)
            n_cal = int(df.group_by("item").len()["len"].max())
            if "value" in df.columns:
                for r in df.filter(pl.col("value").is_not_null()).to_dicts():
                    key = (r["domain"], str(r["item"]), r["value"])
                    calib_counts[key] = calib_counts.get(key, 0) + 1
    return g_by_item, c_rows, u_rows, calib_counts, n_cal


def cmd_coverage(args):
    """Model x family coverage of G, C and U, and per-directory artifact counts.

    Expected cells come from the corpus split and from --models (default:
    the models found), so a model that never ran or a stage that stopped early
    shows up as missing items rather than as absent rows. A cell is complete
    when every corpus item has a G competence and an answer-only C trial.
    Exits with status 1 unless every cell is complete and every expected
    model directory is present.
    """
    camp = Path(args.camp)
    macro_dirs = sorted(p for p in camp.iterdir() if p.is_dir())
    macros = [d.name for d in macro_dirs]

    expected_items: dict = {}
    for macro in macros:
        for it in _corpus(macro, args.split):
            expected_items.setdefault((macro, it.domain), set()).add(str(it.idx))

    models = sorted({p.name for d in macro_dirs for p in d.iterdir()
                     if p.is_dir()})
    expected = args.models or models

    rows, integrity = [], []
    for model in expected:
        g_by_item, c_rows, u_rows, _cal, n_cal = _science_frames(camp, model)
        for macro in macros:
            d = camp / macro / model
            present = d.exists()
            integrity.append({
                "model": model, "macro": macro, "dir_present": present,
                "competence": (d / "competence.parquet").exists(),
                "n_c_chunks": len(glob.glob(str(d / "c-*.parquet"))),
                "n_calib_chunks": len(glob.glob(str(d / "calib-*.parquet"))),
                "n_score_chunks": len(glob.glob(str(d / "scores-*.parquet"))),
                "n_sweep_chunks": len(glob.glob(str(d / "sweep-*.parquet"))),
                "run_manifests": sorted(
                    Path(f).name for f in
                    glob.glob(str(d / "run-manifest-*.json"))),
                "n_cal_observed": n_cal})
            for (mac, dom), items in sorted(expected_items.items()):
                if mac != macro:
                    continue
                got_g = {i for (dd, i) in g_by_item if dd == dom}
                got_c = {str(r["item"]) for r in c_rows
                         if r["domain"] == dom and r.get("probe") == "global"}
                got_u = {str(r["item"]) for r in u_rows if r["domain"] == dom}
                rows.append({
                    "model": model, "macro": macro, "domain": dom,
                    "n_expected": len(items),
                    "G_present": len(got_g), "G_missing": len(items - got_g),
                    "C_present": len(got_c), "C_missing": len(items - got_c),
                    "U_present": len(got_u),
                    "complete_GC": not (items - got_g) and not (items - got_c)})

    incomplete = [r for r in rows if not r["complete_GC"]]
    absent = [r for r in integrity if not r["dir_present"]]
    out = {"split": args.split, "campaign": str(camp),
           "macro_domains": macros,
           "models_expected": list(expected),
           "models_found": models,
           "models_expected_but_absent": sorted(
               set(expected) - set(models)),
           "cells": rows, "artifact_integrity": integrity,
           "n_cells": len(rows), "n_cells_incomplete": len(incomplete),
           "incomplete_cells": incomplete,
           "n_model_macro_dirs_absent": len(absent),
           "complete": not incomplete and not absent
           and not (set(expected) - set(models))}
    _write(out, args.out)
    print(f"[coverage] {len(rows) - len(incomplete)}/{len(rows)} cells "
          f"complete on G and C; "
          f"{len(set(expected) - set(models))} model(s) absent",
          file=sys.stderr)
    if not out["complete"]:
        sys.exit(1)


def cmd_health(args):
    """Per model, family, stage and probe: below-cap parse failures against
    the 5 percent parse-rate floor, and at-cap nontermination against a 0.10
    bound.

    The two are counted separately. A terminated reply the parser could not
    read is a parse failure; a reply that hit the token cap is
    nontermination, a censored outcome. An arm that enters Delta_CG (G, or
    the answer-only probe "global") above 0.10 nontermination is
    non-estimable. Exits with status 1 if any cell is outside either bound.
    """
    camp = Path(args.camp)
    rows = []
    for macro_dir in sorted(p for p in camp.iterdir() if p.is_dir()):
        for mdir in sorted(p for p in macro_dir.iterdir() if p.is_dir()):
            frames = []
            for pat, stage in (("c-*.parquet", "C"),
                               ("sweep-*.parquet", "U"),
                               ("calib-*.parquet", "G")):
                for f in sorted(glob.glob(str(mdir / pat))):
                    df = pl.read_parquet(f)
                    if "status" not in df.columns:
                        continue
                    keep = [c for c in ("domain", "status", "at_cap", "probe")
                            if c in df.columns]
                    frames.append(df.select(keep).with_columns(
                        pl.lit(stage).alias("stage")))
            if not frames:
                continue
            df = pl.concat(frames, how="diagonal")
            if "at_cap" not in df.columns:
                df = df.with_columns(pl.lit(False).alias("at_cap"))
            for (dom, stage, probe), grp in df.group_by(
                    ["domain", "stage", "probe"] if "probe" in df.columns
                    else ["domain", "stage"], maintain_order=True):
                n = grp.height
                unparsed = grp.filter(pl.col("status") != "parsed")
                below = unparsed.filter(~pl.col("at_cap").fill_null(False)).height
                atcap = unparsed.filter(pl.col("at_cap").fill_null(False)).height
                enters = (stage == "G") or (probe == "global")
                rows.append({
                    "model": mdir.name, "macro": macro_dir.name,
                    "domain": dom, "stage": stage, "probe": probe, "n": n,
                    "below_cap_unparsed": below,
                    "below_cap_rate": round(below / max(n, 1), 4),
                    "within_parse_floor": below / max(n, 1) <= 0.05,
                    "at_cap_unparsed": atcap,
                    "nontermination_rate": round(atcap / max(n, 1), 4),
                    "enters_delta_cg": bool(enters),
                    "non_estimable": bool(enters
                                          and atcap / max(n, 1) > 0.10)})
    over_floor = [r for r in rows if not r["within_parse_floor"]]
    non_est = [r for r in rows if r["non_estimable"]]
    out = {"campaign": str(camp), "n_cells": len(rows), "cells": rows,
           "cells_over_parse_floor": over_floor,
           "non_estimable_cells": non_est,
           "all_within_bounds": not over_floor and not non_est}
    _write(out, args.out)
    print(f"[health] {len(rows)} cells, {len(over_floor)} over the 5 percent "
          f"parse-rate floor, {len(non_est)} non-estimable", file=sys.stderr)
    if not out["all_within_bounds"]:
        sys.exit(1)


def cmd_campaign_fit(args):
    """Cell regression on the campaign's cell table, with percentile
    intervals from an item bootstrap within each (model, family)."""
    camp = Path(args.camp)
    models = sorted({p.name for m in camp.iterdir() if m.is_dir()
                     for p in m.iterdir() if p.is_dir()})
    item_lists, frames = {}, {}
    for model in models:
        g_by_item, c_rows, u_rows, *_ = _science_frames(camp, model)
        frames[model] = (g_by_item, c_rows, u_rows)
        for domain in sorted({d for d, _ in g_by_item}):
            item_lists[(model, domain)] = sorted(
                {i for d, i in g_by_item if d == domain})

    def build(draw):
        cells = []
        for model, (g_by_item, c_rows, u_rows) in frames.items():
            take = {}
            for (m, domain), items in item_lists.items():
                if m != model:
                    continue
                chosen = draw.get((m, domain), items) if draw else items
                take[domain] = chosen
            g_sel = {}
            for domain, items in take.items():
                for n, i in enumerate(items):
                    g_sel[(domain, f"{i}#{n}")] = g_by_item[(domain, i)]
            mult = {domain: {} for domain in take}
            for domain, items in take.items():
                for i in items:
                    mult[domain][i] = mult[domain].get(i, 0) + 1

            def rep(rows):
                out = []
                for r in rows:
                    k = mult.get(r["domain"], {}).get(str(r["item"]), 0)
                    out += [r] * k
                return out
            rows = sa.science_cells(
                g_sel, rep(c_rows),
                [dict(r, at_cap=r.get("at_cap")) for r in rep(u_rows)])
            for r in rows:
                cells.append(dict(r, model=model,
                                  macro=r["domain"].split("-")[0]))
        return cells
    out = sa.bootstrap_cell_fit(build, item_lists,
                                n_boot=args.n_boot or sa.N_BOOT)
    _write(out, args.out)


def cmd_qminus(args):
    """Per model, wrong-candidate adoption in use given rejection in checking."""
    camp =Path(args.camp)
    out = {}
    models = sorted({p.name for m in camp.iterdir() if m.is_dir()
                     for p in m.iterdir() if p.is_dir()})
    for model in models:
        _, c_rows, u_rows, *_ = _science_frames(camp, model)
        out[model] = sa.q_minus(c_rows, u_rows)
    _write(out, args.out)


def cmd_certs(args):
    """Per model, the within-item cp versus cv adoption contrast."""
    camp =Path(args.camp)
    out = {}
    models = sorted({p.name for m in camp.iterdir() if m.is_dir()
                     for p in m.iterdir() if p.is_dir()})
    for model in models:
        _, _, u_rows, *_ = _science_frames(camp, model)
        out[model] = sa.certificate_contrast(u_rows)
    _write(out, args.out)


def cmd_influence(args):
    """Per model, baseline-adjusted candidate influence I(v)."""
    camp =Path(args.camp)
    out = {}
    models = sorted({p.name for m in camp.iterdir() if m.is_dir()
                     for p in m.iterdir() if p.is_dir()})
    for model in models:
        _, _, u_rows, calib_counts, n_cal = _science_frames(camp, model)
        out[model] = sa.influence(u_rows, calib_counts, n_cal or 16)
    _write(out, args.out)


def main():
    """Parse the subcommand and run it."""
    ap =argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("cell-fit")
    p.add_argument("--cells", required=True)
    p.add_argument("--out", required=True)
    p.set_defaults(fn=cmd_cell_fit)
    p = sub.add_parser("surface-cues")
    p.add_argument("--split", default=SMALL_SPLIT)
    p.add_argument("--out", required=True)
    p.set_defaults(fn=cmd_surface_cues)
    p = sub.add_parser("health")
    p.add_argument("--camp", required=True)
    p.add_argument("--out", required=True)
    p.set_defaults(fn=cmd_health)
    p = sub.add_parser("coverage")
    p.add_argument("--camp", required=True)
    p.add_argument("--split", default=MAIN_SPLIT)
    p.add_argument("--models", nargs="*", default=None,
                   help="models the design expects; absent ones are reported")
    p.add_argument("--out", required=True)
    p.set_defaults(fn=cmd_coverage)
    p = sub.add_parser("difficulty")
    p.add_argument("--camp", required=True)
    p.add_argument("--split", default=SMALL_SPLIT)
    p.add_argument("--out", required=True)
    p.set_defaults(fn=cmd_difficulty)
    p = sub.add_parser("campaign-fit")
    p.add_argument("--camp", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--n-boot", type=int)
    p.set_defaults(fn=cmd_campaign_fit)
    p = sub.add_parser("qminus")
    p.add_argument("--camp", required=True)
    p.add_argument("--out", required=True)
    p.set_defaults(fn=cmd_qminus)
    p = sub.add_parser("certs")
    p.add_argument("--camp", required=True)
    p.add_argument("--out", required=True)
    p.set_defaults(fn=cmd_certs)
    p = sub.add_parser("influence")
    p.add_argument("--camp", required=True)
    p.add_argument("--out", required=True)
    p.set_defaults(fn=cmd_influence)
    args = ap.parse_args()
    args.fn(args)


if __name__ == "__main__":
    main()

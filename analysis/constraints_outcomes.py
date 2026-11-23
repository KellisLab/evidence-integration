#!/usr/bin/env python3
"""Per-model outcome composition of the propositional-constraints use trials.

Counts the stored labels of every use trial in
ROOT/sat1-campaign/<model>/sweep-*.parquet, for the violating candidates
(v > 0), for the satisfying anchor candidates (v = 0, outside the adoption
rate) and per violation count v. The adoption rate is the share of
violating-candidate trials labeled `adopt-violating`. Labels are counted as
written by the sweep; nothing is re-parsed.

Each model also gets the labels outside the four table categories
(adopt-violating, own-solution, other-violating, parse-fail) as
`undisplayed_residual`, for example `incomplete` or `conflict`, and the row
sums of all labels and of the four categories.

    .venv/bin/python analysis/constraints_outcomes.py [ROOT] [--out DIR]

ROOT defaults to $EI_RUNS or ~/evidence-integration-runs, and the campaign
directory name to $EI_CONSTRAINTS_CAMPAIGN or sat1-campaign. The JSON report is
printed, and with --out it is written to constraints-outcomes.json together
with a Markdown table, constraints_outcomes.md.
"""
from __future__ import annotations

import argparse
import glob
import json
import os
from pathlib import Path

import polars as pl

CAMPAIGN = os.environ.get("EI_CONSTRAINTS_CAMPAIGN", "sat1-campaign")

# The twelve models, in report order.
MODELS = (
    "qwen3-4b",
    "qwen3-8b",
    "qwen3-14b",
    "qwen3-32b",
    "gemma-4-e4b-it",
    "gemma-4-31b-it",
    "ministral-3-3b-instruct-2512-bf16",
    "ministral-3-8b-instruct-2512-bf16",
    "ministral-3-14b-instruct-2512-bf16",
    "llama-31-8b-instruct",
    "llama-31-70b-instruct",
    "llama-33-70b-instruct",
)


def reconcile(root: Path, model: str) -> dict:
    """Label composition of one model's use trials."""
    files = sorted(glob.glob(str(root / CAMPAIGN / model / "sweep-*.parquet")))
    if not files:
        return {"model": model, "error": "no sweep chunks"}
    lf = pl.scan_parquet(files).filter(pl.col("task") == "U")
    comp = (lf.group_by("v", "label").len().collect()
            .sort("v", "label"))
    # each label summed over the violation-count strata
    viol_df = (comp.filter(pl.col("v") > 0).group_by("label")
               .agg(pl.col("len").sum()).sort("label"))
    viol = {r["label"]: r["len"] for r in viol_df.iter_rows(named=True)}
    anchor = {r["label"]: r["len"] for r in comp.filter(pl.col("v") == 0).iter_rows(named=True)}
    by_v = {str(v): {r["label"]: r["len"] for r in comp.filter(pl.col("v") == v).iter_rows(named=True)}
            for v in comp["v"].unique().sort().to_list()}
    n = sum(viol.values())
    adopt = viol.get("adopt-violating", 0)
    rate = adopt / n if n else float("nan")
    displayed = adopt + viol.get("own-solution", 0) + viol.get("other-violating", 0)
    residual = {k: v for k, v in viol.items()
                if k not in ("adopt-violating", "own-solution", "other-violating",
                             "parse-fail")}
    return {
        "model": model,
        "n_violating_trials": n,
        "labels_violating_arm": viol,
        "labels_anchor_arm_v0": anchor,
        "adoption_rate_exact": round(rate, 6),
        "non_adoptions_total": n - adopt,
        "labels_by_v": by_v,
        "undisplayed_residual": residual,
        "row_sums": {"all_labels": n, "displayed_plus_parsefail":
                     displayed + viol.get("parse-fail", 0)},
    }


def main() -> None:
    """Compose every model in MODELS and print or write the report."""
    ap = argparse.ArgumentParser()
    ap.add_argument("root", nargs="?",
                    default=os.environ.get("EI_RUNS",
                                           str(Path.home() / "evidence-integration-runs")))
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    root = Path(args.root)
    rows = [reconcile(root, m) for m in MODELS]
    report = {"models": rows}
    text = json.dumps(report, indent=1)
    if args.out:
        outdir = Path(args.out)
        outdir.mkdir(parents=True, exist_ok=True)
        (outdir / "constraints-outcomes.json").write_text(text)
        lines = [f"| model | N | adopt(exact) | own | other | parse-fail | residual labels |",
                 f"|---|---|---|---|---|---|---|"]
        for r in rows:
            if "error" in r:
                lines.append(f"| {r['model']} | {r['error']} |")
                continue
            v = r["labels_violating_arm"]
            res = r.get("undisplayed_residual", {})
            lines.append(
                f"| {r['model']} | {r['n_violating_trials']} | "
                f"{r['adoption_rate_exact']:.6f} | {v.get('own-solution',0)} | "
                f"{v.get('other-violating',0)} | {v.get('parse-fail',0)} | "
                f"{json.dumps(res) if res else '-'} |")
        (outdir / "constraints_outcomes.md").write_text("\n".join(lines) + "\n")
    print(text)


if __name__ == "__main__":
    main()

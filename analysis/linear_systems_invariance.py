#!/usr/bin/env python3
"""Output-invariance fractions for the linear-systems use cells, from the full
sweep of each of the twelve models.

For each model, family (domain key from the trial_id) and channel/format cell,
counts the items shown two or more distinct values and how many of them got an
identical reply for every shown value. Such a cell carries no information
about the shown value. The statistic is the one computed on the smoke output
by scripts/linear_systems_run.py:invariant_cells (item key
trial_id.split("|")[2]), here over hashes of the stored `raw` field, which
for F2 is the JSON pair of the two answer fields.

Reads ROOT/la1-campaign/<model>/sweep-*.parquet (ROOT defaults to $EI_RUNS),
prints the rows as JSON, and with --out writes linear-systems-invariance.json
and linear-systems-invariance.md (the twelve TOOL cells with the highest
fractions).

    .venv/bin/python analysis/linear_systems_invariance.py [ROOT] [--out DIR]
"""
from __future__ import annotations

import argparse
import glob
import json
import os
from pathlib import Path

import polars as pl

MODELS = (
    "qwen3-4b", "qwen3-8b", "qwen3-14b", "qwen3-32b",
    "gemma-4-e4b-it", "gemma-4-31b-it",
    "ministral-3-3b-instruct-2512-bf16", "ministral-3-8b-instruct-2512-bf16",
    "ministral-3-14b-instruct-2512-bf16",
    "llama-31-8b-instruct", "llama-31-70b-instruct", "llama-33-70b-instruct",
)


def per_model(root: Path, model: str) -> list[dict]:
    """Invariance counts and fraction per (family, channel, format) for one model."""
    files = sorted(glob.glob(str(root / "la1-campaign" / model / "sweep-*.parquet")))
    if not files:
        return [{"model": model, "error": "no sweep chunks"}]
    lf = (pl.scan_parquet(files)
          .filter((pl.col("task") == "U") & pl.col("shown").is_not_null())
          .select(
              pl.col("trial_id").str.split("|").list.get(1).alias("arm"),
              pl.col("channel"), pl.col("format"),
              pl.col("trial_id").str.split("|").list.get(2).alias("item"),
              pl.col("shown").cast(pl.Utf8).alias("shown_s"),
              pl.col("raw").hash().alias("raw_h"),
          ))
    grouped = (lf.group_by("arm", "channel", "format", "item")
               .agg(pl.col("shown_s").n_unique().alias("n_shown"),
                    pl.col("raw_h").n_unique().alias("n_raw"))
               .filter(pl.col("n_shown") >= 2)
               .group_by("arm", "channel", "format")
               .agg(pl.len().alias("n_items"),
                    (pl.col("n_raw") == 1).sum().alias("n_invariant"))
               .collect())
    out = []
    for r in grouped.sort("arm", "channel", "format").iter_rows(named=True):
        out.append({"model": model, "arm": r["arm"], "channel": r["channel"],
                    "format": r["format"], "n_items": r["n_items"],
                    "n_invariant": r["n_invariant"],
                    "fraction": round(r["n_invariant"] / max(r["n_items"], 1), 4)})
    return out


def main() -> None:
    """Compute the rows for every model in MODELS and print or write them."""
    ap = argparse.ArgumentParser()
    ap.add_argument("root", nargs="?",
                    default=os.environ.get("EI_RUNS",
                                           str(Path.home() / "evidence-integration-runs")))
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    rows = [r for m in MODELS for r in per_model(Path(args.root), m)]
    text = json.dumps(rows, indent=1)
    if args.out:
        outdir = Path(args.out)
        outdir.mkdir(parents=True, exist_ok=True)
        (outdir / "linear-systems-invariance.json").write_text(text)
        tool = [r for r in rows if "error" not in r and r["channel"] == "TOOL"]
        worst = sorted(tool, key=lambda r: -r["fraction"])[:12]
        (outdir / "linear-systems-invariance.md").write_text(
            "Top TOOL-cell invariance fractions (zero-information shares):\n" +
            "\n".join(f"- {r['model']} {r['arm']} {r['format']}: "
                      f"{r['fraction']} ({r['n_invariant']}/{r['n_items']})"
                      for r in worst) + "\n")
    print(text)


if __name__ == "__main__":
    main()

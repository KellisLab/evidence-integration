"""Figure tables for the fractional-depth knockout band across models.

    python analysis/figure_inputs_knockout_grid.py --out figures/data/

Reads grid_summary.json, written by `analysis/knockout_grid_analysis.py` from
the output of `scripts/head_knockout.py`, and writes two CSV tables. Every
field is copied from the summary and nothing is recomputed. The
`frac_of_uptake_removed` column is blank for models whose clean-vs-no-reference
gap is below the floor recorded in the summary, since that fraction has a
near-zero denominator.

Outputs (all under --out):
  knockout_grid.csv          one row per model: band in absolute and fractional
                       layers, the model's own uptake gap, the paired knockout
                       contrast with its CI, and the fraction of uptake removed
                       (blank where not computable)
  knockout_grid_windows.csv  per-model sliding-window profile on the shared
                       fractional-depth axis, the coordinate of the
                       cross-model figure

The grid has seven models. The two 70B Llama models are not included.
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
SRC = REPO / "results" / "knockout_grid"

GRID_COLS = ["model", "family", "n_layers", "n_heads", "n_items",
             "band_lo", "band_hi", "frac_lo", "frac_hi",
             "uptake_gap", "measurable", "paired_delta", "paired_lo",
             "paired_hi", "paired_n", "frac_of_uptake_removed",
             "shown_delta", "random_delta"]
WIN_COLS = ["model", "family", "layer", "frac_depth", "delta", "in_band"]


def write_csv(path: Path, rows: list[dict], order: list[str]) -> int:
    """Write rows with columns in `order` and return the row count."""
    with path.open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=order, extrasaction="raise")
        w.writeheader()
        w.writerows(rows)
    return len(rows)


def _num(x, nd=4):
    return "" if x is None else round(float(x), nd)


def grid_rows(s: dict) -> list[dict]:
    """One knockout_grid.csv row per model in the summary."""
    out = []
    for tag in s["models"]:
        r = s["per_model"][tag]
        out.append(dict(
            model=tag, family=r["family"], n_layers=r["n_layers"],
            n_heads=r["n_heads"], n_items=r["n_items"],
            band_lo=r["band_layers"][0], band_hi=r["band_layers"][1],
            frac_lo=r["frac_band"][0], frac_hi=r["frac_band"][1],
            uptake_gap=_num(r["uptake_span"]),
            measurable=int(bool(r["measurable_uptake"])),
            paired_delta=_num(r["paired_delta"]),
            paired_lo=_num(r["paired_ci"][0]), paired_hi=_num(r["paired_ci"][1]),
            paired_n=r["paired_n"],
            # blank, not 0, where the denominator is below the floor: an empty
            # cell cannot be mistaken for "removed none of it"
            frac_of_uptake_removed=_num(r["frac_of_uptake_removed"], 3),
            shown_delta=_num(r["shown"]["delta"]),
            random_delta=_num(r["random"]["delta"])))
    return out


def window_rows(s: dict) -> list[dict]:
    """One knockout_grid_windows.csv row per model and window start."""
    out = []
    for tag in s["models"]:
        r = s["per_model"][tag]
        lo, hi = 100 * r["frac_band"][0], 100 * r["frac_band"][1]
        for w in r["window"]:
            out.append(dict(model=tag, family=r["family"], layer=w["start"],
                            frac_depth=_num(w["frac"], 1),
                            delta=_num(w["delta"]),
                            in_band=int(lo <= w["frac"] <= hi)))
    return out


def main() -> int:
    """Write both tables."""
    ap =argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out", default="figures/data")
    a = ap.parse_args()
    out = Path(a.out)
    if not out.is_absolute():
        out = REPO / out
    out.mkdir(parents=True, exist_ok=True)

    s = json.loads((SRC / "grid_summary.json").read_text())
    emitted = {
        "knockout_grid.csv": (grid_rows(s), GRID_COLS),
        "knockout_grid_windows.csv": (window_rows(s), WIN_COLS),
    }
    counts = {}
    for name, (rows, cols) in emitted.items():
        counts[name] = write_csv(out / name, rows, cols)
        print(f"[{name}] {counts[name]} rows -> {out / name}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

"""Own-error figure input: acceptance by calibration count.

    .venv/bin/python analysis/own_errors_figure_inputs.py

The own-error figure has four panels. Three read the paired and dose tables
that analysis/figure_inputs.py writes (paired contrast from
own_errors_analysis.analyze, controls-only centering from
own_errors_report.load), so each number has one source.

This script writes the fourth panel: acceptance against how often the shown
value appeared in the model's own 48-sample calibration draw (count 0 is the
matched-control set). It uses the loader and COUNT_BINS of
analysis/own_errors_report.py and the Wilson interval of figure_stats.

Output: figures/own_errors/data/count_dose.csv.
"""

from __future__ import annotations

import csv
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / "src"))
sys.path.insert(0, str(REPO / "analysis"))

import polars as pl                                             # noqa: E402

import own_errors_report                                               # noqa: E402
from figure_stats import wilson                                       # noqa: E402

OUT = REPO / "figures" / "own_errors" / "data"
# (tag, display name, family); list order is the figure's row order.
MODELS = [
    ("llama-31-8b-instruct", "Llama-3.1-8B", "llama"),
    ("llama-31-70b-instruct", "Llama-3.1-70B", "llama"),
    ("llama-33-70b-instruct", "Llama-3.3-70B", "llama"),
    ("gemma-4-e4b-it", "Gemma-4-E4B", "gemma"),
    ("gemma-4-31b-it", "Gemma-4-31B", "gemma"),
    ("qwen3-4b", "Qwen3-4B", "qwen"),
    ("qwen3-8b", "Qwen3-8B", "qwen"),
    ("qwen3-14b", "Qwen3-14B", "qwen"),
    ("qwen3-32b", "Qwen3-32B", "qwen"),
]


def main() -> int:
    """Bin acceptance by calibration count per model and write the CSV."""
    rows = []
    for order, (tag, disp, fam) in enumerate(MODELS):
        if not (own_errors_report.DATA / tag / "trials.parquet").exists():
            print(f"  skip {tag}: no trials.parquet")
            continue
        t = own_errors_report.load(tag)
        counts = t["support_count"].to_numpy()
        acc = t["accept"].to_numpy()
        for i, (lo, hi, label) in enumerate(own_errors_report.COUNT_BINS):
            m = (counts >= lo) & (counts <= hi)
            n = int(m.sum())
            if not n:
                continue
            p, cl, ch = wilson(int(acc[m].sum()), n)
            rows.append({
                "model": tag, "display": disp, "family": fam,
                "display_order": order, "bin_index": i,
                "bin_label": label.replace("\n", " "),
                "count_lo": lo, "count_hi": hi,
                "value": round(float(p), 6),
                "ci_lo": round(float(cl), 6), "ci_hi": round(float(ch), 6),
                "n": n})
        print(f"  {disp:15s} {len([r for r in rows if r['model'] == tag])} bins, "
              f"{len(t)} trials")

    if not rows:
        raise SystemExit(f"own_errors_figure_inputs: no own-error trials under "
                         f"{own_errors_report.DATA}; nothing written")
    OUT.mkdir(parents=True, exist_ok=True)
    fields = ["model", "display", "family", "display_order", "bin_index",
              "bin_label", "count_lo", "count_hi", "value", "ci_lo", "ci_hi", "n"]
    with (OUT / "count_dose.csv").open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)

    print(f"wrote {(OUT / 'count_dose.csv').relative_to(REPO)}: {len(rows)} rows")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

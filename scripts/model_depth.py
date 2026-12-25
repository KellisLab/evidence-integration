#!/usr/bin/env python3
"""Write the model-depth table into a figure's data directory.

    .venv/bin/python scripts/model_depth.py steering_battery

Fractional depth is layer / model depth, with layers indexed from 0. The
depth is taken from the head-sweep results, which enumerate every (layer,
head) cell, so max(layer) + 1 is the model depth. The script requires the
grid to be complete and to agree with an independent field where one exists,
and writes figures/<name>/data/model_depth.json with the source of each
value. Figures read that file for the denominator.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd

REPO = Path(__file__).resolve().parent.parent

# Head sweeps enumerate every (layer, head) cell of the model, so max(layer) + 1
# is the depth. "agree_with" names an independent field that must agree, where
# one exists. A disagreement stops the script.
SOURCES = {
    "llama-31-8b-instruct": {
        "parquet": "results/head_sweep/causal_heads.parquet",
        "agree_with": ("results/patching/summary.json", "n_layers"),
    },
    "gemma-4-e4b-it": {
        "parquet": "results/head_sweep/gemma_causal_heads.parquet",
        "agree_with": None,
    },
}

CONVENTION = ("fractional depth = layer / n_model_layers, layers indexed from 0; "
              "the last layer sits at (n_model_layers - 1) / n_model_layers, not at 1.0")


def derive() -> dict:
    """Depth table for every model in SOURCES, with the convention and sources."""
    models = {}
    for tag, spec in SOURCES.items():
        pq = REPO / spec["parquet"]
        df = pd.read_parquet(pq)
        depth = int(df["layer"].max()) + 1
        n_heads = int(df["head"].max()) + 1
        if depth * n_heads != len(df):
            raise SystemExit(
                f"{tag}: {pq.name} has {len(df)} rows but {depth} layers x {n_heads} heads "
                f"= {depth * n_heads}; the sweep is not a full grid, so max(layer)+1 "
                f"cannot be trusted as the model depth")
        entry = {"n_model_layers": depth,
                 "derived_from": spec["parquet"],
                 "rule": "max(layer) + 1 over a full (layer, head) enumeration"}
        if spec["agree_with"]:
            path, key = spec["agree_with"]
            other = json.loads((REPO / path).read_text())[key]
            if other != depth:
                raise SystemExit(f"{tag}: derived depth {depth} but {path}:{key} says {other}")
        models[tag] = entry
    return {"convention": CONVENTION,
            "generated_by": "scripts/model_depth.py",
            "models": models}


def main() -> int:
    """Write model_depth.json for each figure named on the command line."""
    names = sys.argv[1:]
    if not names:
        print(__doc__.strip().splitlines()[2].strip(), file=sys.stderr)
        return 1
    table = derive()
    for name in names:
        out = REPO / "figures" / name / "data" / "model_depth.json"
        if not out.parent.exists():
            print(f"no data dir for figure {name}: {out.parent}", file=sys.stderr)
            return 1
        out.write_text(json.dumps(table, indent=2) + "\n")
        print(f"wrote {out.relative_to(REPO)}: " +
              ", ".join(f"{k} = {v['n_model_layers']}" for k, v in table["models"].items()))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

"""Shared names, model order, paths and small helpers for the scripts in scripts/law.

The model order (family by family, small to large) and the display names are
the ones scripts/constraint_checking_table.py uses, so these tables list the
models in the same rows. Campaign directories are read from $EI_RUNS (default
~/evidence-integration-runs), and intermediate output goes to $EI_RUNS/theory.
"""
from __future__ import annotations

import glob
import os
from pathlib import Path

import polars as pl

NAMES = {
    "llama-31-8b-instruct": "Llama-3.1-8B", "llama-31-70b-instruct": "Llama-3.1-70B",
    "llama-33-70b-instruct": "Llama-3.3-70B", "gemma-4-e4b-it": "Gemma-4-E4B",
    "gemma-4-31b-it": "Gemma-4-31B", "qwen3-4b": "Qwen3-4B", "qwen3-8b": "Qwen3-8B",
    "qwen3-14b": "Qwen3-14B", "qwen3-32b": "Qwen3-32B",
    "ministral-3-3b-instruct-2512-bf16": "Ministral-3B",
    "ministral-3-8b-instruct-2512-bf16": "Ministral-8B",
    "ministral-3-14b-instruct-2512-bf16": "Ministral-14B",
}
ORDER = ["llama-31-8b-instruct", "llama-31-70b-instruct", "llama-33-70b-instruct",
         "gemma-4-e4b-it", "gemma-4-31b-it", "qwen3-4b", "qwen3-8b", "qwen3-14b",
         "qwen3-32b", "ministral-3-3b-instruct-2512-bf16",
         "ministral-3-8b-instruct-2512-bf16", "ministral-3-14b-instruct-2512-bf16"]
ARITH9 = ORDER[:9]

SCRATCH = Path(os.environ.get("EI_RUNS", Path.home() / "evidence-integration-runs"))
THEORY_OUT = SCRATCH / "theory"


def model_dirs(root: Path, models=None):
    """(tag, path) pairs for the model directories under a campaign root, in
    ORDER (or the given models), skipping any model not in the list."""
    have = {p.name for p in root.iterdir() if p.is_dir()}
    tags = [t for t in (models or ORDER) if t in have]
    return [(t, root / t) for t in tags]


def read_all(pattern: str, columns=None) -> pl.DataFrame | None:
    """Concatenate every parquet shard matching a glob, or return None if none
    match. When columns are given, only those present in each shard are read,
    which keeps long raw-text columns (as in the linear-systems shards) out
    of memory."""
    files = sorted(glob.glob(pattern))
    if not files:
        return None
    frames = []
    for f in files:
        lf = pl.scan_parquet(f)
        if columns:
            have = lf.collect_schema().names()
            lf = lf.select([c for c in columns if c in have])
        frames.append(lf.collect())
    return pl.concat(frames, how="diagonal_relaxed")


def tex_num(x, fmt="{:.3f}", na="{n/a}"):
    """A siunitx-safe table cell: a number formatted with fmt, or `na` for
    None, NaN and non-numbers."""
    if x is None:
        return na
    try:
        if x != x:  # NaN
            return na
    except TypeError:
        return na
    return fmt.format(x)


def write(path, text):
    """Write text to path, creating parent directories, and print the path."""
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path, "w") as f:
        f.write(text)
    print(f"wrote {path}")

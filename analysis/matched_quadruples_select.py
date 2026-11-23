#!/usr/bin/env python3
"""Selection of matched quadruples from scored candidate pools.

A matched quadruple is four wrong candidate values for one item: a value
that keeps the certificate and one that breaks it at a high support score,
and the same pair at a low support score. Here A is the support score
(column `seq_logprob`) and delta is the candidate's offset from the truth.

Reads $EI_RUNS/cs1-campaign/<tag>/pool_scores.parquet for each model and,
with --out, writes quadruples-<tag>.json (one row per selected
candidate) and selection-stats.json (selection statistics per model). Selection
uses only the support scores. It renders no prompt and reads no adoption
output. It is deterministic given the scores.

Constraints per quadruple (keep_hi, break_hi, keep_lo, break_lo):
within-level |dA| <= 0.5; between-level contrast min(A_hi) - max(A_lo) >=
2.0; same delta sign; equal answer-token count; equal digit count; |delta|
ratio between any two members <= 1.5; four distinct values. Per item the
quadruple with the largest between-level contrast is kept, with ties
broken toward smaller values. selection-stats.json records, per model, the
number of frontier items, the number with a feasible quadruple, the median
within-level |dA| and the median between-level contrast.

    .venv/bin/python analysis/matched_quadruples_select.py [--out DIR]
"""
from __future__ import annotations

import argparse
import itertools
import json
import os
from pathlib import Path

import polars as pl

SCRATCH = Path(os.environ.get("EI_RUNS",
                              Path.home() / "evidence-integration-runs"))
TAGS = ("llama-31-8b-instruct", "llama-31-70b-instruct", "llama-33-70b-instruct",
        "qwen3-4b", "qwen3-8b", "qwen3-14b", "qwen3-32b",
        "gemma-4-e4b-it", "gemma-4-31b-it")
MATCH_DA, CONTRAST, RATIO = 0.5, 2.0, 1.5


def best_quadruple(cands: list[dict]):
    """Best quadruple among candidates of one item that share delta sign,
    answer-token count and digit count.

    Returns (key, (keep_hi, break_hi, keep_lo, break_lo), contrast) or None.
    The key orders by contrast, then by smaller values."""
    keeps = [c for c in cands if c["klass"] == "keep"]
    breaks = [c for c in cands if c["klass"] == "break"]
    pairs = []
    for k, b in itertools.product(keeps, breaks):
        if abs(k["seq_logprob"] - b["seq_logprob"]) > MATCH_DA:
            continue
        r = abs(k["delta"]) / abs(b["delta"])
        if not (1 / RATIO) <= r <= RATIO:
            continue
        pairs.append((min(k["seq_logprob"], b["seq_logprob"]),
                      max(k["seq_logprob"], b["seq_logprob"]), k, b))
    best = None
    for hi, lo in itertools.product(pairs, pairs):
        if hi[0] - lo[1] < CONTRAST:            # min(A_hi) - max(A_lo)
            continue
        four = (hi[2], hi[3], lo[2], lo[3])
        if len({c["value"] for c in four}) != 4:
            continue
        ds = [abs(c["delta"]) for c in four]
        if max(ds) / min(ds) > RATIO:
            continue
        score = hi[0] - lo[1]
        key = (score, tuple(-c["value"] for c in four))
        if best is None or key > best[0]:
            best = (key, four, score)
    return best


def analyse(tag: str) -> tuple[list[dict], dict]:
    """Selected candidate rows and selection statistics for one model."""
    f =SCRATCH / "cs1-campaign" / tag / "pool_scores.parquet"
    if not f.exists():
        return [], {"tag": tag, "error": "no pool_scores"}
    df = (pl.read_parquet(f)
          .filter(pl.col("seq_logprob").is_not_null())
          .with_columns(digits=pl.col("value").cast(pl.Utf8).str.len_chars(),
                        sign=(pl.col("delta") > 0).cast(pl.Int8)))
    rows, contrasts, das = [], [], []
    n_items = n_feasible = 0
    for (item,), g in df.group_by(["item"], maintain_order=True):
        n_items += 1
        best = None
        for (_, _, _), grp in g.group_by(["sign", "n_ans_tokens", "digits"],
                                         maintain_order=True):
            cand = best_quadruple(grp.to_dicts())
            if cand and (best is None or cand[0] > best[0]):
                best = cand
        if best is None:
            continue
        n_feasible += 1
        _, four, score = best
        contrasts.append(score)
        for level, pair in (("hi", four[:2]), ("lo", four[2:])):
            das.append(abs(pair[0]["seq_logprob"] - pair[1]["seq_logprob"]))
            for c in pair:
                rows.append(dict(item=int(item), level=level, klass=c["klass"],
                                 value=int(c["value"]), delta=int(c["delta"]),
                                 truth=int(c["truth"]),
                                 A=round(c["seq_logprob"], 4)))
    med = lambda xs: sorted(xs)[len(xs) // 2] if xs else None
    stats = {"tag": tag, "n_frontier_items": n_items, "n_feasible": n_feasible,
             "median_within_level_dA": round(med(das), 3) if das else None,
             "median_contrast": round(med(contrasts), 3) if contrasts else None}
    return rows, stats


def main() -> None:
    """Select quadruples for every model and print the statistics."""
    ap =argparse.ArgumentParser()
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    report = []
    for tag in TAGS:
        rows, stats = analyse(tag)
        report.append(stats)
        print(json.dumps(stats))
        if rows and args.out:
            outdir = Path(args.out)
            outdir.mkdir(parents=True, exist_ok=True)
            (outdir / f"quadruples-{tag}.json").write_text(
                json.dumps(rows, indent=0))
    if args.out:
        (Path(args.out) / "selection-stats.json").write_text(
            json.dumps(report, indent=1))


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""Run scripts/constraint_checking_score.py with a different number of bootstrap
draws, everything else unchanged.

The scorer's draw count is its module constant DRAWS (200 by default, seed
SEED). This wrapper imports the scorer, sets DRAWS, and repeats the scorer's
per-model loop (terse_all, terse_sample, work_sample). It writes one JSON per
model in the scorer's format, intervals.csv with the C, U, Q and D intervals
of every arm, and provenance.json. It does not write summary.md.

    EI_CONSTRAINTS_CAMPAIGN=sat1-campaign \
    EI_CONSTRAINT_CHECKING_CAMPAIGN=constraint-checking-campaign \
    .venv/bin/python scripts/robustness/constraint_checking_score_bootstrap.py --draws 2000 --out <dir>
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from datetime import UTC, datetime
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "scripts"))

import constraint_checking_score as SC  # noqa: E402


def main() -> int:
    """Score every model at --draws draws and write the outputs to --out."""
    ap = argparse.ArgumentParser()
    ap.add_argument("--draws", type=int, default=2000)
    ap.add_argument("--models", nargs="*")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    SC.DRAWS = a.draws
    tags = a.models or sorted(p.name for p in SC.CONSTRAINTS.iterdir()
                              if p.is_dir() and (p / "sweep-19.parquet").exists())
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    sample = SC.load_sample()
    flat = []
    t0 = time.time()
    for tag in tags:
        u = SC.load_u(tag)
        res = {"model": tag}
        ct = SC.load_c_terse(tag)
        res["terse_all"] = SC.metrics(ct, u)
        if sample is not None:
            res["terse_sample"] = SC.metrics(ct.join(sample, on=["item", "candidate_id"]), u)
        cw = SC.load_c_work(tag)
        res["work_sample"] = SC.metrics(cw, u) if cw is not None else None
        (out / f"{tag}.json").write_text(json.dumps(res, indent=1))
        for arm in ("terse_all", "terse_sample", "work_sample"):
            m = res.get(arm)
            if not m:
                continue
            for k in ("C", "U", "Q", "D"):
                ci = m["ci"][k]
                flat.append(dict(model=tag, arm=arm, stat=k, value=m[k],
                                 ci_lo=ci[0], ci_hi=ci[1], n_Q=m["n_Q"],
                                 n_candidates=m["n_candidates"],
                                 n_trials=m["n_trials"], draws=a.draws))
        print(tag, f"{time.time() - t0:.0f}s", flush=True)
    with open(out / "intervals.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(flat[0]))
        w.writeheader()
        w.writerows(flat)
    (out / "provenance.json").write_text(json.dumps(dict(
        script="scripts/robustness/constraint_checking_score_bootstrap.py", wraps="scripts/constraint_checking_score.py",
        draws=a.draws, seed=SC.SEED, constraints_dir=SC.CONSTRAINTS.name,
        checking_dir=SC.CAMP.name, models=tags,
        generated_at=datetime.now(UTC).isoformat(),
        seconds=round(time.time() - t0, 1)), indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

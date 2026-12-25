#!/usr/bin/env python3
"""Item-level scores of the state swaps.

    state_swap_items_score.py DIR [OUT.json]      DIR holds llama/items.jsonl and qwen/items.jsonl
"""
import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np

ARMS = ("none", "full", "J", "nonJ", "rand")


def ci(v, n=2000, seed=20261224):
    v = np.asarray(v, float)
    m = v[np.random.default_rng(seed).integers(0, len(v), (n, len(v)))].mean(1)
    return [round(float(x), 4) for x in (v.mean(), *np.quantile(m, [.025, .975]))]


def main():
    d, res = Path(sys.argv[1]), {}
    for w in ("llama", "qwen"):
        f = d / w / "items.jsonl"
        if not f.exists():
            continue
        rows = [json.loads(x) for x in f.read_text().splitlines()]
        assert len({r["key"] for r in rows}) == len(rows)
        for kind in ("original", "fresh"):
            r = [x for x in rows if x["set"] == kind]
            A = {a: np.array([x["arms"][a]["label"] == "accept" for x in r]) for a in ARMS}
            n = A["none"]
            o = dict(items=len(r), adopt={a: int(A[a].sum()) for a in ARMS}, rate={a: ci(A[a]) for a in ARMS},
                     change={a: ci(A[a].astype(int) - n) for a in ARMS[1:]},
                     lost={a: int((n & ~A[a]).sum()) for a in ARMS[1:]}, gained={a: int((~n & A[a]).sum()) for a in ARMS[1:]},
                     lost_full_and_complement=int((n & ~A["full"] & ~A["nonJ"]).sum()),
                     lost_full_and_workspace=int((n & ~A["full"] & ~A["J"]).sum()),
                     same_answer_as_no_swap={a: int(sum(x["arms"][a]["value"] == x["arms"]["none"]["value"] for x in r)) for a in ARMS[1:]},
                     donor_run_adopts=int(sum(str(x["donor_shown"]) == "".join(c for c in x["donor_clean"].split("Answer:")[-1] if c.isdigit()) for x in r)))
            if w == "llama":
                o["pre"] = {a: dict(Counter(x["arms"][a]["pre"] for x in r)) for a in ARMS}
                o["post"] = {a: dict(Counter(x["arms"][a]["post"] for x in r)) for a in ARMS}
                o["post_agrees_with_adoption"] = {a: int(sum((x["arms"][a]["post"] == "correct") == (x["arms"][a]["label"] == "accept") for x in r)) for a in ARMS}
            res[f"{w}_{kind}"] = o
    if len(sys.argv) > 2:
        Path(sys.argv[2]).write_text(json.dumps(res, indent=1))
    for k, o in res.items():
        print(k, json.dumps(o))


if __name__ == "__main__":
    main()

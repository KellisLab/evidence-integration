#!/usr/bin/env python3
"""Support scores for the trials written by scripts/certificate_probe.py.

For each row of <root>/<tag>/trials.parquet, renders the item with no
candidate shown, primes it with pair_prime against the truth, and records
a_v, the log-probability of the shown value's first divergent token at that
position (the same construction as in certificate_steering.py). Rows that
cannot be primed get NaN. This lets probe results be restricted to trial
pairs matched on support. Writes support_scores.parquet next to the input
(--root defaults to $EI_RUNS/certificate-probe).

    python scripts/certificate_probe_support.py --model <hf-id> [--device cuda:0]
"""
from __future__ import annotations

import argparse
import os
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
RUNS = Path(os.environ.get("EI_RUNS", Path.home() / "evidence-integration-runs"))
sys.path.insert(0, str(REPO / "src"))

from evidence_integration import arithmetic_tasks as b2                    # noqa: E402
from evidence_integration import activation_capture as mc                 # noqa: E402
from evidence_integration import interventions as mi               # noqa: E402
from evidence_integration.arithmetic_prompts import build_messages, render_guarded   # noqa: E402


def main() -> int:
    """Score every probe trial's shown value and write support_scores.parquet."""
    import polars as pl
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--root", default=None)
    args = ap.parse_args()

    tag = args.model.split("/")[-1].lower().replace(".", "")
    root = Path(args.root or (RUNS / "certificate-probe")) / tag
    trials = pl.read_parquet(root / "trials.parquet")
    t0 = time.time()

    tok = AutoTokenizer.from_pretrained(args.model)
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(
        args.model, dtype=torch.float16).to(args.device).eval()
    cap = mc.Capturer(model, tok, args.device, want_full=False)

    corpus = b2.gen_candidates(n=6000, seed=b2.SEED)
    by_idx = {it.idx: it for it in corpus}

    rows = []
    with torch.no_grad():
        for r in trials.iter_rows(named=True):
            it = by_idx[r["item"]]
            msgs_n, _ = build_messages(it, "none", "USER")
            text_n = render_guarded(tok, msgs_n, it, None)
            pn = mi.pair_prime(tok, text_n, r["shown"], it.truth)
            a_v = float("nan")
            if pn is not None:
                out = cap.forward([pn.ids], want_attn=False)
                a_v = mi.logprob_of(out["logits"][0], len(pn.ids) - 1, pn.tok_a)
            rows.append(dict(item=r["item"], cond=r["cond"], label=r["label"],
                             shown=r["shown"], truth=it.truth, a_v=a_v))
            if len(rows) % 100 == 0:
                print(f"[probe_support] {len(rows)}/{trials.height} "
                      f"({time.time()-t0:.0f}s)", flush=True)
    cap.close()
    pl.DataFrame(rows).write_parquet(root / "support_scores.parquet")
    n_nan = sum(1 for r in rows if r["a_v"] != r["a_v"])
    print(f"[probe_support] wrote {len(rows)} rows ({n_nan} unprimeable) -> "
          f"{root/'support_scores.parquet'} ({time.time()-t0:.0f}s)", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

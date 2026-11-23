#!/usr/bin/env python3
"""Support scores over the candidate pool for the matched quadruples.

The support score of a value v is the teacher-forced log-probability of
"Answer: {v}" when no candidate is shown. For each frontier item (c_select
in [0.1, 0.9] in the model's arithmetic competence.parquet) the pool holds
last-digit-keeping values truth +/- {10, 20, ..., 120} and last-digit-breaking
values truth +/- (d + {-2, -1, 1, 2}) for each keep magnitude d, restricted
to 6 <= |delta| <= 120, v > 0 and v != truth. Scoring follows
scripts/support_scores.py: the sum of the continuation's token
log-probabilities under the no-candidate USER u1 prompt, read with vLLM
prompt_logprobs. Each row also records the answer's token count, which the
quadruple selection (analysis/matched_quadruples_select.py) needs. Only
support is computed here; no evidence prompt is run.

EI_MODEL is the Hugging Face model id, EI_TENSOR_PARALLEL the number of GPUs
the model is split across. Reads $EI_RUNS/ac2-campaign/<tag>/competence.parquet
and writes $EI_RUNS/cs1-campaign/<tag>/pool_scores.parquet.
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / "src"))

from evidence_integration.arithmetic_tasks import SEED, gen_candidates              # noqa: E402
from evidence_integration.arithmetic_prompts import build_messages, render_guarded   # noqa: E402

MODEL = os.environ["EI_MODEL"]
TP = int(os.environ.get("EI_TENSOR_PARALLEL", "1"))
TAG = MODEL.split("/")[-1].lower().replace(".", "")
SCRATCH = Path(os.environ.get("EI_RUNS",
                              Path.home() / "evidence-integration-runs"))
OUT = SCRATCH / "cs1-campaign" / TAG
KEEP_D = tuple(range(10, 121, 10))
BREAK_OFF = (-2, -1, 1, 2)
FRONTIER = (0.1, 0.9)


def pool_values(truth: int) -> list[tuple[int, str, int]]:
    """Pool for one item as sorted (value, klass, signed_delta) tuples.

    klass is "keep" or "break". A value reachable both ways is labeled
    "keep"."""
    out = {}
    for d in KEEP_D:
        for s in (1, -1):
            v = truth + s * d
            if v > 0 and v != truth:
                out[v] = ("keep", s * d)
            for off in BREAK_OFF:
                db = d + off
                if not 6 <= db <= 120:
                    continue
                vb = truth + s * db
                if vb > 0 and vb != truth and vb % 10 != truth % 10:
                    out.setdefault(vb, ("break", s * db))
    return [(v, k, sd) for v, (k, sd) in sorted(out.items())]


def main() -> None:
    """Score every pool value of every frontier item and write pool_scores.parquet."""
    import polars as pl
    from vllm import LLM, SamplingParams

    OUT.mkdir(parents=True, exist_ok=True)
    comp = pl.read_parquet(SCRATCH / "ac2-campaign" / TAG / "competence.parquet")
    eligible = set(comp.filter(pl.col("c_select").is_between(*FRONTIER))
                   ["item"].to_list())
    by_idx = {it.idx: it for it in gen_candidates(n=6000, seed=SEED)}
    items = sorted(i for i in eligible if i in by_idx)
    print(f"[matched_quadruples_mine] {TAG}: {len(items)} frontier items", flush=True)

    llm = LLM(model=MODEL, dtype="bfloat16", max_model_len=4096,
              gpu_memory_utilization=0.9, tensor_parallel_size=TP)
    tok = llm.get_tokenizer()

    sprompts, smeta = [], []
    for item in items:
        it = by_idx[item]
        msgs, _ = build_messages(it, "none", "USER")
        base = render_guarded(tok, msgs, it, None)
        plen = len(tok.encode(base, add_special_tokens=False))
        for v, klass, sd in pool_values(it.truth):
            ids = tok.encode(base + f"Answer: {v}", add_special_tokens=False)
            sprompts.append({"prompt_token_ids": ids})
            smeta.append((item, v, klass, sd, it.truth, plen, len(ids)))
    print(f"[matched_quadruples_mine] {TAG}: scoring {len(sprompts)} (item,value) targets",
          flush=True)

    souts = llm.generate(sprompts, SamplingParams(
        temperature=0.0, max_tokens=1, prompt_logprobs=0))
    rows = []
    for (item, v, klass, sd, truth, plen, tot), o in zip(smeta, souts):
        plps = o.prompt_logprobs or []
        lps = []
        for pos in range(plen, tot):
            tid = o.prompt_token_ids[pos]
            lp = plps[pos]
            lps.append(float(lp[tid].logprob) if lp and tid in lp else None)
        rows.append(dict(item=item, value=v, klass=klass, delta=sd,
                         truth=truth, n_ans_tokens=tot - plen,
                         seq_logprob=(sum(x for x in lps if x is not None)
                                      if lps else None)))
    pl.DataFrame(rows).write_parquet(OUT / "pool_scores.parquet")
    print(f"[matched_quadruples_mine] {TAG}: wrote {len(rows)} scores -> {OUT}", flush=True)


if __name__ == "__main__":
    main()

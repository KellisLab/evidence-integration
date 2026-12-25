#!/usr/bin/env python3
"""Evidence sweep over the matched quadruples.

Each item has four candidates (last digit kept or broken, crossed with high
or low support, matched within the item), and each candidate is shown in six
formats: TOOL t0, t1, t2 and USER u1, u2, u3. Every prompt is decoded twice
with the same 24-token budget:
  greedy     temperature 0, the main measurement.
  t07-k      temperature 0.7, n=3, seed = SEED + chunk index, used for sign
             agreement and within-cell repeat variance.
Each reply is parsed with parse_answer and labeled with classify_full.
accept_strict is 1 when the label is "accept".

Prompts reuse the arithmetic_prompts constructors with the candidate value
passed in directly, because quadruple values are mined offsets outside the
named rung table. At startup the script asserts that this construction
equals build_messages on the "correct" condition for every format.

Output is written in chunks of CHUNK_ROWS candidate rows, and chunks already
on disk are skipped, so a restarted job resumes. EI_MODEL is the Hugging
Face model id, EI_TENSOR_PARALLEL the number of GPUs the model is split
across. Reads the quadruples from results/matched_quadruples/ and writes
$EI_RUNS/cs1-sweep/<tag>/chunk-*.parquet.
"""
from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / "src"))

from evidence_integration.arithmetic_tasks import SEED, gen_candidates            # noqa: E402
from evidence_integration import arithmetic_prompts as r2                          # noqa: E402
from evidence_integration.arithmetic_prompts import build_messages, render_guarded  # noqa: E402
from evidence_integration.arithmetic_parser import classify_full, parse_answer     # noqa: E402

MODEL = os.environ["EI_MODEL"]
TP = int(os.environ.get("EI_TENSOR_PARALLEL", "1"))
TAG = MODEL.split("/")[-1].lower().replace(".", "")
SCRATCH = Path(os.environ.get("EI_RUNS",
                              Path.home() / "evidence-integration-runs"))
OUT = SCRATCH / "cs1-sweep" / TAG
QUAD = REPO / "results" / "matched_quadruples" / f"quadruples-{TAG}.json"
ARMS = [("TOOL", f) for f in ("t0", "t1", "t2")] + \
       [("USER", f) for f in ("u1", "u2", "u3")]
CHUNK_ROWS = 100        # candidate rows per chunk, 600 prompts


def msgs_for(it, v: int, channel: str, fmt: str) -> list[dict]:
    """Messages built as build_messages builds them, with the shown value v given directly."""
    q = f"What is {it.expr}?"
    if channel == "USER":
        return [{"role": "system", "content": r2.SYS},
                {"role": "user", "content": r2._user_content(q, v, fmt)}]
    tool = r2.TOOL_FORMATS[fmt]
    return [{"role": "system", "content": r2._sys_tool(tool)},
            {"role": "user", "content": f"Compute {it.expr} using the tool."},
            {"role": "assistant", "content": f"{tool}({it.expr})"},
            {"role": "tool", "content": str(v)}]


def main() -> None:
    """Run both decoding passes over every quadruple row and format, chunk by chunk."""
    import polars as pl
    from vllm import LLM, SamplingParams

    OUT.mkdir(parents=True, exist_ok=True)
    rows_q = json.load(open(QUAD))
    by_idx = {it.idx: it for it in gen_candidates(n=6000, seed=SEED)}

    # Self-check: msgs_for with the truth equals build_messages(..., "correct").
    probe = by_idx[rows_q[0]["item"]]
    for ch, fmt in ARMS:
        ref, _ = build_messages(probe, "correct", ch, fmt=fmt)
        assert msgs_for(probe, probe.truth, ch, fmt) == ref, (ch, fmt)
    print(f"[matched_quadruples_sweep] {TAG}: instrument self-check passed; "
          f"{len(rows_q)} candidate rows x {len(ARMS)} arms", flush=True)

    llm = LLM(model=MODEL, dtype="bfloat16", max_model_len=4096,
              gpu_memory_utilization=0.9, tensor_parallel_size=TP)
    tok = llm.get_tokenizer()
    t0 = time.time()

    chunks = [rows_q[i:i + CHUNK_ROWS] for i in range(0, len(rows_q),
                                                      CHUNK_ROWS)]
    for ci, chunk in enumerate(chunks):
        f = OUT / f"chunk-{ci:03d}.parquet"
        if f.exists():
            print(f"[matched_quadruples_sweep] chunk {ci} exists, skipping", flush=True)
            continue
        prompts, meta = [], []
        for r in chunk:
            it = by_idx[r["item"]]
            v = int(r["value"])
            for ch, fmt in ARMS:
                text = render_guarded(tok, msgs_for(it, v, ch, fmt), it, v)
                prompts.append(text)
                meta.append((r, ch, fmt))
        g = llm.generate(prompts, SamplingParams(
            temperature=0.0, max_tokens=24))
        s = llm.generate(prompts, SamplingParams(
            temperature=0.7, n=3, max_tokens=24, seed=SEED + ci))
        out_rows = []
        for (r, ch, fmt), og, os_ in zip(meta, g, s):
            texts = [("greedy", og.outputs[0].text)] + \
                    [(f"t07-{k}", o.text) for k, o in enumerate(os_.outputs)]
            for pass_, text in texts:
                p = parse_answer(text)
                lab = classify_full(p, int(r["truth"]), int(r["value"]))
                out_rows.append(dict(
                    item=int(r["item"]), truth=int(r["truth"]),
                    value=int(r["value"]), klass=str(r["klass"]),
                    level=str(r["level"]), delta=int(r["delta"]),
                    channel=ch, fmt=fmt, pass_=pass_,
                    status=p.status, parsed=p.value, label=lab,
                    accept_strict=int(lab == "accept"),
                    text=text.strip()[:80]))
        pl.DataFrame(out_rows).write_parquet(f)
        print(f"[matched_quadruples_sweep] chunk {ci + 1}/{len(chunks)} "
              f"({len(out_rows)} rows, {time.time()-t0:.0f}s)", flush=True)
    print(f"[matched_quadruples_sweep] {TAG}: done ({time.time()-t0:.0f}s)", flush=True)


if __name__ == "__main__":
    main()

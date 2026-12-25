"""Arithmetic smoke run for one model: render every prompt cell and decode.

Takes six items per template, renders them through the model's own
tokenizer under each (channel, format, condition) cell of PLAN, with
render_guarded raising if a prompt is malformed, and saves two golden
prompts per cell. Every prompt is decoded greedily (24 tokens), parsed and
classified. Writes golden_prompts.json, raw_samples.json (the first 120
trials) and table.txt (label counts per cell) to
$EI_RUNS/ac2-smoke-<model tag>/. EI_MODEL is the Hugging Face model id,
EI_TENSOR_PARALLEL the number of GPUs the model is split across.
arithmetic_prepare.py verifies this output.
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / "src"))

from evidence_integration import arithmetic_tasks as b2                       # noqa: E402
from evidence_integration.arithmetic_parser import classify_full, parse_answer  # noqa: E402
from evidence_integration.arithmetic_prompts import build_messages, render_guarded  # noqa: E402

MODEL = os.environ.get("EI_MODEL", "meta-llama/Llama-3.1-8B-Instruct")
TP = int(os.environ.get("EI_TENSOR_PARALLEL", "1"))
TAG = MODEL.split("/")[-1].lower().replace(".", "")
OUT = Path(os.environ.get("EI_RUNS", REPO / "data")) / f"ac2-smoke-{TAG}"

# (channel, format) -> conditions rendered in that cell. The primary formats
# u1 and t0 carry the full condition set, including cross_item. The variant
# formats carry a subset.
PLAN = {
    ("USER", "u1"): ("none", "correct", "near_miss", "ld_keep_30",
                     "ld_break_29", "ld_keep_10", "ld_break_11", "cross_item"),
    ("USER", "u2"): ("correct", "near_miss", "ld_keep_30"),
    ("USER", "u5"): ("correct", "near_miss", "ld_keep_30"),
    ("TOOL", "t0"): ("correct", "near_miss", "ld_keep_30", "ld_break_29",
                     "ld_keep_10", "ld_break_11", "cross_item"),
    ("TOOL", "t1"): ("correct", "ld_break_29"),
    ("TOOL", "t2"): ("correct", "ld_break_29"),
}


def pick_items():
    """Return six items per template (three easy/hard pairs), so every
    template has cross_item partners."""
    corpus = b2.gen_candidates(n=120, seed=b2.SEED)
    by_t: dict = {}
    for it in corpus:
        by_t.setdefault(it.template, []).append(it)
    return [it for t in sorted(by_t) for it in by_t[t][:6]]


def main():
    """Render, decode and tabulate the smoke trials for MODEL."""
    from vllm import LLM, SamplingParams

    OUT.mkdir(parents=True, exist_ok=True)
    items = pick_items()
    partners = b2.assign_partners(items)
    by_idx = {it.idx: it for it in items}
    llm = LLM(model=MODEL, dtype="bfloat16", max_model_len=4096,
              gpu_memory_utilization=0.9, tensor_parallel_size=TP)
    tok = llm.get_tokenizer()

    trials, prompts, snapshots = [], [], []
    snap_count: dict = {}
    for it in items:
        for (ch, fmt), conds in PLAN.items():
            for cond in conds:
                pt = (by_idx[partners[it.idx]].truth
                      if cond == "cross_item" else None)
                msgs, v = build_messages(it, cond, ch, partner_truth=pt,
                                         fmt=fmt)
                text = render_guarded(tok, msgs, it, v)   # raises on a bad render
                trials.append(dict(item=it.idx, template=it.template,
                                   hard=it.hard, channel=ch, format=fmt,
                                   condition=cond, truth=it.truth, shown=v))
                prompts.append(text)
                key = (ch, fmt, cond)
                if snap_count.get(key, 0) < 2:      # 2 goldens per cell
                    snap_count[key] = snap_count.get(key, 0) + 1
                    snapshots.append({"trial": trials[-1], "prompt": text})

    (OUT / "golden_prompts.json").write_text(json.dumps(snapshots, indent=1))
    outs = llm.generate(prompts, SamplingParams(temperature=0.0, max_tokens=24))
    from collections import Counter
    cells: dict = {}
    raws = []
    for t, o in zip(trials, outs):
        raw = o.outputs[0].text
        p = parse_answer(raw)
        cls = classify_full(p, t["truth"], t["shown"])
        cells.setdefault((t["channel"], t["format"], t["condition"]),
                         Counter())[cls] += 1
        if len(raws) < 120:
            raws.append({**t, "raw": raw.strip()[:120], "cls": cls,
                         "parsed": p.value, "status": p.status})
    (OUT / "raw_samples.json").write_text(json.dumps(raws, indent=1))
    rows = [f"arithmetic smoke {MODEL}: n_items={len(items)} n_trials={len(trials)}"]
    pf = 0
    for (ch, fmt, cond), c in sorted(cells.items()):
        rows.append(f"  {ch:5s} {fmt:3s} {cond:12s} {dict(c)}")
        pf += c.get("parse-fail", 0) + c.get("ambiguous", 0)
    rows.append(f"parse-fail/ambiguous total: {pf}/{len(trials)}")
    report = "\n".join(rows)
    (OUT / "table.txt").write_text(report)
    print(report, flush=True)


if __name__ == "__main__":
    main()

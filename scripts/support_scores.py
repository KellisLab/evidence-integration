"""Support scores for the extended arithmetic sweeps of one model.

The support score A(v) is the log-probability of the continuation
`Answer: v` after the item's prompt with no candidate shown, summed over its
tokens. It is computed for every distinct shown value in the model's sweeps
of the extended arithmetic set and its densified corpora, and for each swept
item's truth. analysis/adoption_law.py uses it as a regressor next to the
certificate and channel variables of the sweep design.

EI_MODEL is the Hugging Face model id, EI_TENSOR_PARALLEL the number of GPUs
the model is split across. Reads corpus.json and <model tag>/sweep-*.parquet
from $EI_RUNS/{ac2h-campaign, ac2h-d1-campaign, ac2h-d2-campaign,
ac2h-d3-campaign} and writes $EI_RUNS/support-score-campaign/<model tag>/
support_score.parquet with per-token logprobs and their sum.
"""
from __future__ import annotations

import glob
import os
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / "src"))
sys.path.insert(0, str(REPO / "scripts"))

import json                                                    # noqa: E402

from evidence_integration.arithmetic_extended_tasks import AC2HItem                         # noqa: E402
from evidence_integration.arithmetic_prompts import build_messages, render_guarded   # noqa: E402

MODEL = os.environ["EI_MODEL"]
TP = int(os.environ.get("EI_TENSOR_PARALLEL", "1"))
TAG = MODEL.split("/")[-1].lower().replace(".", "")
SCRATCH = Path(os.environ.get("EI_RUNS",
                              Path.home() / "evidence-integration-runs"))
CORPORA = ["ac2h-campaign", "ac2h-d1-campaign", "ac2h-d2-campaign",
           "ac2h-d3-campaign"]
OUT = SCRATCH / "support-score-campaign" / TAG


def full_item_index():
    """Return idx -> item over the corpus.json of every corpus in CORPORA.
    Item indices are disjoint across the corpora (each densified corpus
    starts at its own base_idx)."""
    by_idx = {}
    for corp in CORPORA:
        f = SCRATCH / corp / "corpus.json"
        if not f.exists():
            continue
        for d in json.loads(f.read_text()):
            it = AC2HItem(**d)
            it = AC2HItem(**{**it.to_dict(), "ops": tuple(it.ops),
                             "intermediates": tuple(it.intermediates)})
            by_idx[it.idx] = it
    if not by_idx:
        raise RuntimeError("no corpus.json snapshots found")
    return by_idx


def collect_targets():
    """Return the (item, shown value) pairs and the item ids in the sweeps."""
    import polars as pl
    pairs = set()                              # (item, value)
    items = set()
    for corp in CORPORA:
        for f in sorted(glob.glob(str(SCRATCH / corp / TAG
                                      / "sweep-*.parquet"))):
            df = pl.read_parquet(f, columns=["item", "shown"])
            for item, shown in df.iter_rows():
                items.add(item)
                if shown is not None:
                    pairs.add((item, int(shown)))
    return pairs, items


def main():
    """Score every target pair and write support_score.parquet."""
    import polars as pl
    from vllm import LLM, SamplingParams

    OUT.mkdir(parents=True, exist_ok=True)
    by_idx = full_item_index()
    pairs, items = collect_targets()
    for item in items:                          # the truth of every swept item
        it = by_idx.get(item)
        if it is not None:
            pairs.add((item, it.truth))
    pairs = sorted(p for p in pairs if p[0] in by_idx)
    print(f"[support] {TAG}: {len(pairs)} (item,value) targets "
          f"over {len(items)} items", flush=True)
    if not pairs:
        raise RuntimeError("no (item, value) targets; are the sweep files missing?")

    llm = LLM(model=MODEL, dtype="bfloat16", max_model_len=4096,
              gpu_memory_utilization=0.9, tensor_parallel_size=TP)
    tok = llm.get_tokenizer()

    base_cache: dict = {}
    sprompts, smeta = [], []
    for item, v in pairs:
        it = by_idx[item]
        if item not in base_cache:
            msgs, _ = build_messages(it, "none", "USER")
            base = render_guarded(tok, msgs, it, None)
            base_cache[item] = (base,
                                tok.encode(base, add_special_tokens=False))
        base, ids_a = base_cache[item]
        ids_b = tok.encode(base + f"Answer: {v}", add_special_tokens=False)
        sprompts.append({"prompt_token_ids": ids_b})
        smeta.append((item, v, it.truth == v, len(ids_a), len(ids_b)))

    souts = llm.generate(sprompts, SamplingParams(
        temperature=0.0, max_tokens=1, prompt_logprobs=0))
    rows = []
    for (item, v, is_truth, plen, tot), o in zip(smeta, souts):
        plps = o.prompt_logprobs or []
        lps = []
        for pos in range(plen, tot):
            tid = o.prompt_token_ids[pos]
            lp = plps[pos]
            lps.append(float(lp[tid].logprob) if lp and tid in lp else None)
        rows.append(dict(item=item, value=str(v), is_truth=is_truth,
                         token_logprobs=lps,
                         seq_logprob=(sum(x for x in lps if x is not None)
                                      if lps else None)))
    pl.DataFrame(rows).write_parquet(OUT / "support_score.parquet")
    print(f"[support] {len(rows)} scored; done", flush=True)


if __name__ == "__main__":
    main()

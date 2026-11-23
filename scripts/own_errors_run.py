"""Own-error experiment for one model: show the model its own wrong answer.

Tests, within an item, whether showing a candidate raises its adoption in
proportion to the support the model already gives it.

For each item of the 6000-item arithmetic corpus with calibration samples:
- Attractor a: the most frequent wrong answer on the even calibration
  samples (the select half), seen there at least twice and at least once on
  the odd samples, with 0 < a <= 1998. The sample count is used only to
  choose a; the analysis uses the support score below.
- Controls b_1..b_3: wrong positive values never produced in either half of
  the 48 calibration samples, whose last digit matches the truth's exactly
  when a's does, and whose distance from the truth is between half and
  twice a's. Items with fewer than two controls are dropped.
- Use trials: user channel, format u1, with a and each b_j as the shown
  value, decoded greedily. The shown value never equals the truth.
- Support scores: the log-probability of the continuation `Answer: v` after
  the prompt with no candidate shown, for v in a, the controls and the
  truth, with per-token logprobs stored.

EI_MODEL is the Hugging Face model id, EI_TENSOR_PARALLEL the number of GPUs
the model is split across. Reads $EI_RUNS/ac2-campaign/<model tag>/
calib-*.parquet and writes trials.parquet and scores.parquet to
$EI_RUNS/own-errors-campaign/<model tag>/. Stops if fewer than 50 items qualify.
"""

from __future__ import annotations

import glob
import json
import os
import sys
from collections import Counter, defaultdict
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / "src"))

from evidence_integration import arithmetic_tasks as b2                             # noqa: E402
from evidence_integration.arithmetic_parser import classify_full, parse_answer       # noqa: E402
from evidence_integration.arithmetic_prompts import build_messages, render_guarded   # noqa: E402

MODEL = os.environ["EI_MODEL"]
TP = int(os.environ.get("EI_TENSOR_PARALLEL", "1"))
TAG = MODEL.split("/")[-1].lower().replace(".", "")
SCRATCH = Path(os.environ.get("EI_RUNS",
                              Path.home() / "evidence-integration-runs"))
CAL_DIR = SCRATCH / "ac2-campaign" / TAG
OUT = SCRATCH / "own-errors-campaign" / TAG
N_CONTROLS = 3
SEED = 20260815


def _ld(v: int) -> int:
    return abs(v) % 10


def build_design(corpus):
    """Return (item, attractor, attractor sample count, controls) for each
    eligible item. Deterministic under SEED."""
    import random
    rng = random.Random(SEED)
    cal = defaultdict(lambda: (Counter(), Counter()))     # item -> (even, odd)
    for f in sorted(glob.glob(str(CAL_DIR / "calib-*.parquet"))):
        import polars as pl
        df = pl.read_parquet(f)
        for item, sample, raw in zip(df["item"], df["sample"], df["raw"]):
            v = parse_answer(raw).value
            if v is not None:
                cal[item][0 if sample % 2 == 0 else 1][v] += 1
    by_idx = {it.idx: it for it in corpus}
    design = []
    for item, (A, B) in sorted(cal.items()):
        it = by_idx.get(item)
        if it is None:
            continue
        truth = it.truth
        wrongA = Counter({v: c for v, c in A.items() if v != truth})
        if not wrongA:
            continue
        a, ca = wrongA.most_common(1)[0]
        if ca < 2 or B.get(a, 0) < 1:          # must recur in the odd half
            continue
        if a <= 0 or a > 1998:
            continue
        observed = set(A) | set(B)
        delta = abs(a - truth)
        lo, hi = max(1, delta // 2), max(2, delta * 2)
        cands = []
        pool = list(range(-hi, -lo + 1)) + list(range(lo, hi + 1))
        rng.shuffle(pool)
        for d in pool:
            v = truth + d
            if v <= 0 or v == a or v in observed or v == truth:
                continue
            if (_ld(v) == _ld(truth)) != (_ld(a) == _ld(truth)):
                continue                        # match a's last-digit relation
            if v in cands:
                continue
            cands.append(v)
            if len(cands) == N_CONTROLS:
                break
        if len(cands) < 2:
            continue
        design.append((it, a, ca + B[a], tuple(cands)))
    return design


def main():
    """Run the use trials and the support-score pass for MODEL."""
    import polars as pl
    from vllm import LLM, SamplingParams

    OUT.mkdir(parents=True, exist_ok=True)
    corpus = b2.gen_candidates(n=6000, seed=b2.SEED)
    design = build_design(corpus)
    print(f"[own-errors] {TAG}: {len(design)} eligible items", flush=True)
    if len(design) < 50:
        raise RuntimeError(f"only {len(design)} eligible items, fewer than 50")

    llm = LLM(model=MODEL, dtype="bfloat16", max_model_len=4096,
              gpu_memory_utilization=0.9, tensor_parallel_size=TP)
    tok = llm.get_tokenizer()

    # ---- use trials: attractor and controls on the same item, USER u1 ----
    specs, prompts = [], []
    for it, a, support, controls in design:
        for kind, v in [("attractor", a)] + [("control", c) for c in controls]:
            msgs, _ = build_messages(it, "cross_item", "USER",
                                     partner_truth=v)   # shows v as the candidate
            text = render_guarded(tok, msgs, it, v)
            specs.append(dict(item=it.idx, template=it.template,
                              truth=it.truth, shown=v, kind=kind,
                              support_count=support if kind == "attractor" else 0))
            prompts.append(text)
    outs = llm.generate(prompts, SamplingParams(temperature=0.0, max_tokens=24))
    rows = []
    for s, o in zip(specs, outs):
        raw = o.outputs[0].text
        p = parse_answer(raw)
        rows.append({**s, "raw": raw.strip()[:120], "status": p.status,
                     "label": classify_full(p, s["truth"], s["shown"])})
    pl.DataFrame(rows).write_parquet(OUT / "trials.parquet")
    print(f"[own-errors] {len(rows)} U trials", flush=True)

    # ---- support scores under the prompt with no candidate shown ----
    sprompts, smeta = [], []
    for it, a, _sup, controls in design:
        msgs, _ = build_messages(it, "none", "USER")
        base = render_guarded(tok, msgs, it, None)
        for kind, v in ([("attractor", a), ("truth", it.truth)]
                        + [("control", c) for c in controls]):
            cont = f"Answer: {v}"
            ids_a = tok.encode(base, add_special_tokens=False)
            ids_b = tok.encode(base + cont, add_special_tokens=False)
            sprompts.append({"prompt_token_ids": ids_b})
            smeta.append((it.idx, kind, v, len(ids_a), len(ids_b)))
    souts = llm.generate(sprompts, SamplingParams(
        temperature=0.0, max_tokens=1, prompt_logprobs=0))
    srows = []
    for (item, kind, v, plen, tot), o in zip(smeta, souts):
        plps = o.prompt_logprobs or []
        lps = []
        for pos in range(plen, tot):
            tid = o.prompt_token_ids[pos]
            lp = plps[pos]
            lps.append(float(lp[tid].logprob) if lp and tid in lp else None)
        srows.append(dict(item=item, kind=kind, value=str(v),
                          token_logprobs=lps,
                          seq_logprob=(sum(x for x in lps if x is not None)
                                       if lps else None)))
    pl.DataFrame(srows).write_parquet(OUT / "scores.parquet")
    print(f"[own-errors] {len(srows)} scored continuations; done", flush=True)


if __name__ == "__main__":
    main()

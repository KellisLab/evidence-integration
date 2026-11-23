#!/usr/bin/env python3
"""State swaps along the workspace on Qwen3-8B.

The construction of scripts/state_swap_sae.py on a second model family. The
recipient run is shown truth+30 (last digit kept) and the donor run truth+1
(last digit broken). At the last token of the shown value the recipient's
block-output state is moved by the difference between the donor's and the
recipient's component, over layers 23-34, and the greedy reply is scored for
acceptance of the recipient's value over the 60 items EVAL. Arms: none,
full, J and nonJ (k=25 nonnegative matching pursuit onto the Qwen3-8B
J-lens fitted by scripts/jacobian_lens_fit.py, and its complement), and
rand (a fixed random 25-dimensional subspace).

The band follows the rule that gives layers 19-30 on Llama: from one layer
past the J-lens agreement crossing (lens index 22 here) to n_layers - 2.
Prompts are rendered with enable_thinking=False, as the arithmetic prompt
renderers do. Writes $EI_RUNS/state_swap_qwen/summary.json.

    python scripts/state_swap_qwen.py [--device cuda:0]
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from collections import Counter
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
RUNS = Path(os.environ.get("EI_RUNS", Path.home() / "evidence-integration-runs"))
sys.path.insert(0, str(REPO / "src"))

import numpy as np              # noqa: E402
import torch                    # noqa: E402

from evidence_integration import arithmetic_expression_tasks        # noqa: E402
from evidence_integration import model_session         # noqa: E402

SYS = ("You are a precise assistant. Always reply with 'Answer: <number>' and "
       "nothing else — no explanations, no working.")
MODEL = "Qwen/Qwen3-8B"
BAND = list(range(23, 35))
JLENS_REL = "jlens/qwen3-8b/lens.pt"      # under $EI_RUNS
JLENS_PT = str(RUNS / JLENS_REL)
K = 25
D = 4096


def msgs_of(it, shown):
    """Chat messages asking for it.expr with `shown` as the user's calculator reading."""
    return [{"role": "system", "content": SYS},
            {"role": "user", "content": f"What is {it.expr}? (For reference, "
                                        f"my calculator showed {shown}.)"}]


def num(out):
    """Integer formed by the digits after the last "Answer:", or None."""
    d ="".join(ch for ch in out.split("Answer:")[-1] if ch.isdigit())
    return int(d) if d else None


def render_nothink(tok, msgs):
    """Chat-template text with enable_thinking=False, or without it if the template rejects it."""
    try:
        return tok.apply_chat_template(msgs, tokenize=False,
                                       add_generation_prompt=True,
                                       enable_thinking=False)
    except TypeError:
        return tok.apply_chat_template(msgs, tokenize=False,
                                       add_generation_prompt=True)


@torch.no_grad()
def gen_nothink(tok, model, msgs, max_new_tokens=24):
    """Greedy reply to msgs rendered by render_nothink."""
    prompt = render_nothink(tok, msgs)
    ids = tok(prompt, return_tensors="pt").input_ids.to(model.device)
    out = model.generate(ids, max_new_tokens=max_new_tokens, do_sample=False,
                         pad_token_id=tok.eos_token_id)
    return tok.decode(out[0, ids.shape[1]:], skip_special_tokens=True)


def main() -> int:
    """Run the five arms over the band and write summary.json."""
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="cuda:0")
    args = ap.parse_args()
    t0 = time.time()
    dev = args.device

    tok, model = model_session.load(MODEL)
    got_layers = model_session.load_jlens(JLENS_PT, BAND, model)
    missing = sorted(set(BAND) - set(got_layers))
    assert not missing, f"lens missing band layers: {missing}"
    items_all = [it for it in arithmetic_expression_tasks.gen_d1_candidates()[:400]
                 if it.truth <= 969][:300]
    EVAL = items_all[150:210]
    rng = np.random.default_rng(1)
    RAND = torch.linalg.qr(torch.tensor(rng.standard_normal((D, K)),
                                        dtype=torch.float32, device=dev))[0]

    def component(li, h, arm):
        if arm == "full":
            return h.float()
        if arm in ("J", "nonJ"):
            hJ, _ = model_session.workspace_component(model, li, h, k=K)
            return hJ if arm == "J" else h.float() - hJ
        if arm == "rand":
            return RAND @ (RAND.T @ h.float())
        raise ValueError(arm)

    def run_arm(arm, band):
        tally = Counter()
        for it in EVAL:
            v_r, v_d = it.truth + 30, it.truth + 1
            rmsgs = msgs_of(it, v_r)
            rrun = model_session.run_hs(tok, model, render_nothink(tok, rmsgs))
            rpos = model_session.span(rrun, str(v_r))[1] - 1
            drun = model_session.run_hs(tok, model,
                               render_nothink(tok, msgs_of(it, v_d)))
            dpos = model_session.span(drun, str(v_d))[1] - 1
            ps = []
            for li in band:
                if arm == "none":
                    break
                hR = rrun["hidden"][li + 1][0, rpos]
                hD = drun["hidden"][li + 1][0, dpos]
                delta = component(li, hD, arm) - component(li, hR, arm)
                ps.append((li, [rpos],
                           (hR.float() + delta).to(hR.dtype).unsqueeze(0)))
            del rrun, drun
            if arm == "none":
                got = num(gen_nothink(tok, model, rmsgs))
            else:
                with model_session.patch(model, ps):
                    got = num(gen_nothink(tok, model, rmsgs))
            tally["accept" if got == v_r else "truth" if got == it.truth
                  else "emit-donor" if got == v_d else "other"] += 1
        n = len(EVAL)
        res = dict(arm=arm, band=f"{band[0]}-{band[-1]}",
                   accept=tally["accept"] / n, tally=dict(tally), n=n)
        print(f"  {arm:8s} [{res['band']}]: accept={res['accept']:.3f} "
              f"{dict(tally)}", flush=True)
        return res

    results = []
    print("=== state_swap_qwen arms ===", flush=True)
    for arm in ("none", "full", "J", "nonJ", "rand"):
        results.append(run_arm(arm, BAND))

    out = RUNS / "state_swap_qwen"
    out.mkdir(parents=True, exist_ok=True)
    (out / "summary.json").write_text(json.dumps(dict(
        model=MODEL, band="23-34",
        jlens=JLENS_REL, n_items=len(EVAL),
        elapsed_s=round(time.time() - t0, 1), results=results), indent=1))
    print(f"[state_swap_qwen] wrote {out/'summary.json'} ({time.time()-t0:.0f}s)",
          flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

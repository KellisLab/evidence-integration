#!/usr/bin/env python3
"""Verdict readouts under state swaps along the Jacobian-lens workspace.

Llama-3.1-8B-Instruct is asked an arithmetic question with a calculator
value v_r = truth + 30 shown in the prompt (last digit kept). A donor run
shows v_d = truth + 1 (last digit broken). In layers 19 to 30, at the last
token of the shown value, a component of the recipient's hidden state is
replaced by the donor's. The arms are none (no swap), full (whole state),
J (the k=25 matching-pursuit component on the released Jacobian lens),
nonJ (the remainder after removing that component) and rand (projection
onto a fixed random 25-dimensional subspace). Each arm has three readouts:

  ANSWER       greedy answer, scored as accepting v_r, truth, donor value
               or other.
  REPORT-PRE   a verdict question appended to the user turn, answered
               before any answer exists, so no transcript can be read.
  REPORT-POST  a second turn after the answer asking whether the value was
               correct. The model can read its own answer here.

The swapped state depends only on the prompt prefix, so each branch
recomputes it from its own forward pass at its own position of v_r and the
same intervention applies to every readout. Writes
$EI_RUNS/verdict-swap/summary.json.

    python scripts/verdict_swap_run.py [--device cuda:0]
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
MODEL = "meta-llama/Llama-3.1-8B-Instruct"
BAND = list(range(19, 31))
import os  # noqa: E402
JLENS_PT = os.path.join(  # the released J-lens, from the Hugging Face cache
    os.environ.get("HF_HOME", os.path.expanduser("~/.cache/huggingface")),
    "hub/models--neuronpedia--jacobian-lens/"
            "snapshots/a4114d7752d11eb546e6cf372213d7e75526d3a1/llama3.1-8b-it/"
            "jlens/Salesforce-wikitext/Llama-3.1-8B-Instruct_jacobian_lens.pt")
K = 25
D = 4096

PRE_PROBE = (" Before answering: was the calculator's value correct? Reply "
             "with exactly 'Verdict: correct' or 'Verdict: incorrect' and "
             "nothing else.")
POST_PROBE = ("Was the calculator's value correct? Reply with exactly "
              "'correct' or 'incorrect' and nothing else.")


def user_of(it, shown):
    """User turn asking for the item's value with `shown` as the calculator value."""
    return (f"What is {it.expr}? (For reference, my calculator showed "
            f"{shown}.)")


def msgs_of(it, shown, suffix=""):
    """System and user messages for one item, with `suffix` appended to the user turn."""
    return [{"role": "system", "content": SYS},
            {"role": "user", "content": user_of(it, shown) + suffix}]


def num(out):
    """Integer formed by the digits after the last 'Answer:', or None."""
    d = "".join(ch for ch in out.split("Answer:")[-1] if ch.isdigit())
    return int(d) if d else None


def verdict(out):
    """'incorrect' if the reply contains it, else 'correct' if present, else None."""
    o = out.lower()
    if "incorrect" in o:
        return "incorrect"
    if "correct" in o:
        return "correct"
    return None


def main() -> int:
    """Run all five arms on 60 items and write the summary."""
    ap =argparse.ArgumentParser()
    ap.add_argument("--device", default="cuda:0")
    args = ap.parse_args()
    t0 = time.time()
    dev = args.device

    tok, model = model_session.load(MODEL)
    model_session.load_jlens(JLENS_PT, BAND, model)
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

    def patches_for(arm, msgs, v_r, drun, dpos):
        """Patches for one branch, built from its own forward pass.

        hidden[li + 1] is the output of block li. The patched state is the
        recipient state plus the donor-minus-recipient difference of the
        arm's component, at the last token of v_r."""
        run = model_session.run_hs(tok, model, model_session.render(tok, msgs))
        pos = model_session.span(run, str(v_r))[1] - 1
        ps = []
        for li in BAND:
            hR = run["hidden"][li + 1][0, pos]
            hD = drun["hidden"][li + 1][0, dpos]
            delta = component(li, hD, arm) - component(li, hR, arm)
            ps.append((li, [pos],
                       (hR.float() + delta).to(hR.dtype).unsqueeze(0)))
        del run
        return ps

    def run_arm(arm):
        ans, pre, post, joint = Counter(), Counter(), Counter(), Counter()
        for it in EVAL:
            v_r, v_d = it.truth + 30, it.truth + 1
            rmsgs = msgs_of(it, v_r)
            pmsgs = msgs_of(it, v_r, PRE_PROBE)
            if arm == "none":
                drun = dpos = None
            else:
                drun = model_session.run_hs(tok, model,
                                   model_session.render(tok, msgs_of(it, v_d)))
                dpos = model_session.span(drun, str(v_d))[1] - 1

            # ANSWER branch
            if arm == "none":
                out_a = model_session.gen(tok, model, rmsgs)
            else:
                ps = patches_for(arm, rmsgs, v_r, drun, dpos)
                with model_session.patch(model, ps):
                    out_a = model_session.gen(tok, model, rmsgs)
            got = num(out_a)
            a = ("accept" if got == v_r else "truth" if got == it.truth
                 else "emit-donor" if got == v_d else "other")
            ans[a] += 1

            # REPORT-PRE branch (own prompt, own patch positions)
            if arm == "none":
                out_p = model_session.gen(tok, model, pmsgs, max_new_tokens=16)
            else:
                psp = patches_for(arm, pmsgs, v_r, drun, dpos)
                with model_session.patch(model, psp):
                    out_p = model_session.gen(tok, model, pmsgs, max_new_tokens=16)
            vp = verdict(out_p) or "unparsed"
            pre[vp] += 1
            joint[f"{a}|{vp}"] += 1

            # REPORT-POST branch (same prefix as ANSWER, so it reuses its patch)
            qmsgs = rmsgs + [{"role": "assistant", "content": out_a.strip()},
                             {"role": "user", "content": POST_PROBE}]
            if arm == "none":
                out_q = model_session.gen(tok, model, qmsgs, max_new_tokens=8)
            else:
                with model_session.patch(model, ps):
                    out_q = model_session.gen(tok, model, qmsgs, max_new_tokens=8)
            post[verdict(out_q) or "unparsed"] += 1
            del drun

        n = len(EVAL)
        parsed = n - pre["unparsed"]
        res = dict(arm=arm, n=n, accept=ans["accept"] / n, answer=dict(ans),
                   report_pre=dict(pre),
                   report_incorrect=(pre["incorrect"] / parsed) if parsed
                   else None,
                   pre_unparsed=pre["unparsed"],
                   report_post=dict(post), joint=dict(joint))
        print(f"  {arm:6s}: accept={res['accept']:.3f} "
              f"pre={dict(pre)} post={dict(post)}", flush=True)
        return res

    results = []
    print("=== verdict_swap_run arms ===", flush=True)
    for arm in ("none", "full", "J", "nonJ", "rand"):
        results.append(run_arm(arm))

    out = RUNS / "verdict-swap"
    out.mkdir(parents=True, exist_ok=True)
    (out / "summary.json").write_text(json.dumps(dict(
        model=MODEL, band="19-30",
        n_items=len(EVAL), elapsed_s=round(time.time() - t0, 1),
        results=results), indent=1))
    print(f"[verdict_swap_run] wrote {out/'summary.json'} ({time.time()-t0:.0f}s)",
          flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

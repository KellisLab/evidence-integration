#!/usr/bin/env python3
"""Selectivity of the J-lens workspace swaps, measured on the swapped states.

The J-lens component P_l(h) is a state-dependent sparse reconstruction, so a
swap that adds P_l(h_D) - P_l(h_R) to h_R need not leave a state whose own
decomposition is the intended mixture. For the items, band and k of
scripts/state_swap_sae.py this script builds each swapped state as that
script does and decomposes it again:

  workspace swap   h_W  = h_R + P(h_D) - P(h_R)      intended: P(h_W) = P(h_D),
                                                     complement = that of h_R
  complement swap  h_Wc = h_D - P(h_D) + P(h_R)      intended: P(h_Wc) = P(h_R),
                                                     complement = that of h_D

Per layer and pooled over the band it reports, over items, the median and
percentiles of the cosine and relative error of the re-decomposed components
against their intended values, and the Jaccard overlap of the top-10 J-lens
readout tokens of the swapped state with those of the run whose workspace it
should carry. Writes $EI_RUNS/state-swap-selectivity/summary.json.

    python scripts/state_swap_selectivity.py [--device cuda:0]
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
RUNS = Path(os.environ.get("EI_RUNS", Path.home() / "evidence-integration-runs"))
sys.path.insert(0, str(REPO / "src"))
sys.path.insert(0, str(REPO / "scripts"))

import numpy as np              # noqa: E402
import torch                    # noqa: E402

from evidence_integration import arithmetic_expression_tasks        # noqa: E402
from evidence_integration import model_session         # noqa: E402
from state_swap_sae import BAND, JLENS_PT, K, msgs_of   # noqa: E402


def cos(a, b):
    """Cosine similarity of two vectors."""
    return float(torch.nn.functional.cosine_similarity(a.float(), b.float(), dim=0))


def relerr(a, b):
    """Relative error ||a - b|| / ||b||."""
    return float((a.float() - b.float()).norm() / b.float().norm().clamp_min(1e-8))


def topk_ids(model, li, h, k=10):
    """Ids of the k tokens with the largest J-lens readout of h at layer li."""
    J =model_session._JLENS["J"][li]
    W = model.lm_head.weight.detach().float()
    return set((W @ (J @ h.float())).topk(k).indices.tolist())


def main() -> int:
    """Decompose the swapped states for every item and layer and write summary.json."""
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="cuda:0")
    args = ap.parse_args()
    t0 = time.time()
    tok, model = model_session.load("meta-llama/Llama-3.1-8B-Instruct")
    model_session.load_jlens(JLENS_PT, BAND, model)
    items_all = [it for it in arithmetic_expression_tasks.gen_d1_candidates()[:400] if it.truth <= 969][:300]
    EVAL = items_all[150:210]
    P = lambda li, h: model_session.workspace_component(model, li, h, k=K)[0]
    rows = {li: {k: [] for k in ("W_ws_cos", "W_ws_err", "W_cp_cos", "W_cp_err",
                                 "Wc_ws_cos", "Wc_ws_err", "Wc_cp_cos", "Wc_cp_err",
                                 "W_read_jacc", "Wc_read_jacc", "base_ws_cos_RD")}
            for li in BAND}
    for n, it in enumerate(EVAL):
        v_r, v_d = it.truth + 30, it.truth + 1
        rrun = model_session.run_hs(tok, model, model_session.render(tok, msgs_of(it, v_r)))
        rpos = model_session.span(rrun, str(v_r))[1] - 1
        drun = model_session.run_hs(tok, model, model_session.render(tok, msgs_of(it, v_d)))
        dpos = model_session.span(drun, str(v_d))[1] - 1
        for li in BAND:
            hR = rrun["hidden"][li + 1][0, rpos].float()
            hD = drun["hidden"][li + 1][0, dpos].float()
            pR, pD = P(li, hR), P(li, hD)
            cR, cD = hR - pR, hD - pD
            hW = hR + pD - pR
            hWc = cD + pR
            pW, pWc = P(li, hW), P(li, hWc)
            r = rows[li]
            r["W_ws_cos"].append(cos(pW, pD)); r["W_ws_err"].append(relerr(pW, pD))
            r["W_cp_cos"].append(cos(hW - pW, cR)); r["W_cp_err"].append(relerr(hW - pW, cR))
            r["Wc_ws_cos"].append(cos(pWc, pR)); r["Wc_ws_err"].append(relerr(pWc, pR))
            r["Wc_cp_cos"].append(cos(hWc - pWc, cD)); r["Wc_cp_err"].append(relerr(hWc - pWc, cD))
            tD, tR = topk_ids(model, li, hD), topk_ids(model, li, hR)
            tW, tWc = topk_ids(model, li, hW), topk_ids(model, li, hWc)
            r["W_read_jacc"].append(len(tW & tD) / len(tW | tD))
            r["Wc_read_jacc"].append(len(tWc & tR) / len(tWc | tR))
            r["base_ws_cos_RD"].append(cos(pR, pD))
        del rrun, drun
        if n % 10 == 0:
            print(f"[state_swap_selectivity] {n + 1}/{len(EVAL)} items ({time.time() - t0:.0f}s)", flush=True)
    summ = {str(li): {k: {"median": float(np.median(v)), "p10": float(np.percentile(v, 10)),
                          "p90": float(np.percentile(v, 90))} for k, v in r.items()}
            for li, r in rows.items()}
    pooled = {k: {"median": float(np.median(sum((rows[li][k] for li in BAND), []))),
                  "p10": float(np.percentile(sum((rows[li][k] for li in BAND), []), 10))}
              for k in rows[BAND[0]]}
    out = RUNS / "state-swap-selectivity"
    out.mkdir(parents=True, exist_ok=True)
    (out / "summary.json").write_text(json.dumps(dict(
        n_items=len(EVAL), band=[BAND[0], BAND[-1]], k=K, pooled=pooled, per_layer=summ,
        elapsed_s=round(time.time() - t0, 1)), indent=1))
    print(json.dumps(pooled, indent=1), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

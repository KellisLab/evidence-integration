#!/usr/bin/env python3
"""Random-direction panel for the steering dose-response.

Reads the output of scripts/certificate_steering.py for one model
(steer.parquet, direction.npy) and steers the same (item, label) records at
the same site layer with eleven directions: the certificate direction
(dir_seed 0) and ten random unit directions (numpy default_rng(seed),
seeds 1..10). Records are matched by item id from steer.parquet, so the rows
join exactly onto the certificate-steering rows. Labels are "keep" (value
truth+10) and "break" (truth+11), shown in the USER u1 format.

Each direction is added at the site layer and the pair-primed answer slot
with magnitude alpha * kb for every alpha in ALPHAS_DOSE. The dose unit kb
is the absolute difference between the mean projections of keep and break
site states onto the certificate direction, divided by EI_STEER_DOSE_DIV
(default 1). All directions are injected at the same magnitude, so the
random panel is norm-matched at every alpha. The readout is the margin
logit(shown value) - logit(truth) at the answer slot, from
interventions.margin and certificate_steering.steer.

EI_STEER_MODEL is the Hugging Face model id and EI_STEER_DEVICE the torch
device (default cuda:0). Writes
$EI_RUNS/steering/<tag>/random_panel.parquet.

    python scripts/steering_random_panel.py
"""
from __future__ import annotations

import os
import sys
import time
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parent.parent
RUNS = Path(os.environ.get("EI_RUNS", Path.home() / "evidence-integration-runs"))
sys.path.insert(0, str(REPO / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from evidence_integration import arithmetic_tasks as b2                    # noqa: E402
from evidence_integration import activation_capture as mc                 # noqa: E402
from evidence_integration import interventions as mi               # noqa: E402
from evidence_integration.arithmetic_prompts import build_messages, render_guarded   # noqa: E402
from certificate_steering import steer                         # noqa: E402

PAIR_P10 = {"keep": "ld_keep_10", "break": "ld_break_11"}
PANEL_SEEDS = tuple(range(1, 11))
# Includes low doses (|alpha| <= 0.5) so slopes can be fitted where the
# margin responds linearly.
ALPHAS_DOSE = (-3.0, -2.0, -1.0, -0.5, -0.25, 0.0, 0.25, 0.5, 1.0, 2.0, 3.0)


def main() -> int:
    """Capture the site states, steer along every panel direction and write the panel."""
    import polars as pl
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    model_id = os.environ["EI_STEER_MODEL"]
    device = os.environ.get("EI_STEER_DEVICE", "cuda:0")
    tag = model_id.split("/")[-1].lower().replace(".", "")
    root = RUNS / "steering" / tag
    sp = pl.read_parquet(root / "steer.parquet")
    site = int(sp["site_layer"][0])
    targets = {(int(i), str(lb)) for i, lb in
               sp.select("item", "label").unique().iter_rows()}
    t_items = {i for i, _ in targets}
    print(f"[panel] {model_id}: site L{site}, {len(t_items)} items, "
          f"{len(targets)} records", flush=True)

    tok = AutoTokenizer.from_pretrained(model_id)
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(
        model_id, dtype=torch.float16).to(device).eval()
    D = model.config.get_text_config().hidden_size
    cap = mc.Capturer(model, tok, device, want_full=False)
    iv = mi.Intervener(model, device)

    t0 = time.time()
    recs = []
    for it in b2.gen_candidates(n=6000, seed=b2.SEED):
        if it.idx not in t_items:
            continue
        for label, cond in PAIR_P10.items():
            if (it.idx, label) not in targets:
                continue
            msgs, v = build_messages(it, cond, "USER")
            text = render_guarded(tok, msgs, it, v)
            pr = mi.pair_prime(tok, text, v, it.truth)
            assert pr is not None, (it.idx, label)
            out = cap.forward([pr.ids], want_attn=False)
            n = len(pr.ids)
            recs.append(dict(
                item=it.idx, label=label, ids=pr.ids,
                tok_a=pr.tok_a, tok_b=pr.tok_b,
                h=out["resid"][0][:, n - 1].to(torch.float16).cpu().numpy()))
    cap.close()
    assert len(recs) == len(targets), (len(recs), len(targets))
    print(f"[panel] captured {len(recs)} records ({time.time()-t0:.0f}s)",
          flush=True)

    # Direction 0 is the model's certificate direction (direction.npy),
    # measured on the same alpha grid so certificate and panel slopes come
    # from one estimator. Directions 1..10 are the seeded random panel.
    d_hat = np.load(root / "direction.npy").astype(np.float32)
    d_hat = d_hat / (np.linalg.norm(d_hat) + 1e-9)
    dirs = [(0, d_hat)] + [
        (sd, (lambda v: v / np.linalg.norm(v))(
            np.random.default_rng(sd).standard_normal(D)))
        for sd in PANEL_SEEDS]

    # Dose unit: the keep-versus-break separation of the site states projected
    # onto the certificate direction, which sets the scale per model from the
    # direction's own signal. A unit tied to the residual norm would depend on
    # the architecture's residual scale. Every panel direction is injected at
    # the same magnitude, so the random arms stay norm-matched at every alpha.
    proj = np.array([float(r["h"][site].astype(np.float32) @ d_hat)
                     for r in recs])
    labs = np.array([r["label"] for r in recs])
    kb = float(abs(proj[labs == "keep"].mean() - proj[labs == "break"].mean()))
    assert kb > 0, "certificate direction does not separate keep/break here"
    div = float(os.environ.get("EI_STEER_DOSE_DIV", "1"))
    kb = kb / div          # div > 1 gives a reduced-dose run
    hbar = float(np.mean([np.linalg.norm(r["h"][site].astype(np.float32))
                          for r in recs]))
    print(f"[panel] dose unit kb={kb:.4f} (div={div:g})  (residual RMS rule "
          f"||h||/sqrt(D)={hbar/np.sqrt(D):.4f})", flush=True)

    rows = []
    for sd, vec in dirs:
        rt = torch.tensor(vec, device=device, dtype=torch.float32)
        for r in recs:
            n = len(r["ids"])
            for a in ALPHAS_DOSE:
                lg = steer(iv, r["ids"], site, n - 1,
                           rt * (a * kb), device)
                rows.append(dict(
                    dir_seed=sd, item=r["item"], label=r["label"],
                    alpha=float(a), site_layer=site, dose_unit=kb,
                    m=mi.margin(lg, n - 1, r["tok_a"], r["tok_b"])))
        print(f"[panel] dir {sd} done ({time.time()-t0:.0f}s)", flush=True)

    pl.DataFrame(rows).write_parquet(root / "random_panel.parquet")
    print(f"[panel] wrote {root/'random_panel.parquet'} ({len(rows)} rows, "
          f"{time.time()-t0:.0f}s)", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

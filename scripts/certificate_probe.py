"""Residual-stream features for a certificate probe on arithmetic items.

  python scripts/certificate_probe.py --model <hf-id> [--n-items 250]

For each sampled arithmetic item the user turn shows either truth+10
(condition key `ld_keep_10`: same last digit as the truth, so the last-digit
certificate is kept) or truth+11 (`ld_break_11`: different last digit,
certificate broken). The two values differ by one in magnitude, so a
difference between the arms reflects the certificate rather than size.

Each prompt is primed with pair_prime against the truth, so the readout is
at the first token where the shown value and the truth diverge. Items whose
two arms do not prime to the same length are skipped, which keeps the arms
position-aligned. Per trial the script stores the residual stream over the
last WINDOW positions and, at the answer slot, the margin logit(shown) -
logit(truth) and both log-probabilities.

Within an item the keep and break prompts differ in the shown-value token,
so a probe on these features must be trained and tested on disjoint items
(cross-validation grouped by item) to measure the certificate rather than
token identity.

Writes feats.npy [N, L+1, WINDOW, D], trials.parquet and run_manifest.json
under --out-root/<tag> (default $EI_RUNS/certificate-probe).
"""

from __future__ import annotations

import argparse
import os
import sys
import time
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parent.parent
RUNS = Path(os.environ.get("EI_RUNS", Path.home() / "evidence-integration-runs"))
sys.path.insert(0, str(REPO / "src"))

from evidence_integration import arithmetic_tasks as b2                    # noqa: E402
from evidence_integration import activation_capture as mc                 # noqa: E402
from evidence_integration import interventions as mi               # noqa: E402
from evidence_integration.arithmetic_prompts import build_messages, render_guarded   # noqa: E402

WINDOW = 24          # right-aligned positions kept per trial
CONDS = (("keep", "ld_keep_10"), ("break", "ld_break_11"))


def main() -> int:
    """Capture keep and break trials for the sampled items and write them."""
    import polars as pl
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--n-items", type=int, default=250)
    ap.add_argument("--seed", type=int, default=20260811)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--out-root", default=None)
    args = ap.parse_args()

    tag = args.model.split("/")[-1].lower().replace(".", "")
    root = (Path(args.out_root or (RUNS / "certificate-probe")) / tag)
    root.mkdir(parents=True, exist_ok=True)
    t0 = time.time()

    tok = AutoTokenizer.from_pretrained(args.model)
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(
        args.model, dtype=torch.float16).to(args.device).eval()
    cfg = model.config.get_text_config()
    L, D = cfg.num_hidden_layers, cfg.hidden_size
    cap = mc.Capturer(model, tok, args.device, want_full=False)
    print(f"[probe] {args.model}: L={L} D={D}", flush=True)

    corpus = b2.gen_candidates(n=6000, seed=b2.SEED)
    rng = np.random.default_rng(args.seed)
    idx = rng.permutation(len(corpus))
    rows, feats = [], []
    n_used = 0
    for i in idx:
        if n_used >= args.n_items:
            break
        it = corpus[int(i)]
        pair = []
        for label, cond in CONDS:
            try:
                msgs, v = build_messages(it, cond, "USER")
                text = render_guarded(tok, msgs, it, v)
            except Exception:
                pair = []
                break
            pr = mi.pair_prime(tok, text, v, it.truth)
            if pr is None:
                pair = []
                break
            pair.append((label, cond, v, text, pr))
        if len(pair) != 2:
            continue
        if len({len(p[4].ids) for p in pair}) != 1:
            continue                    # keep the two arms position-aligned
        for label, cond, v, text, pr in pair:
            out = cap.forward([pr.ids], want_attn=False)
            r = out["resid"][0]                              # [L+1, T, D]
            n = len(pr.ids)
            feats.append(r[:, n - WINDOW: n].to(torch.float16).cpu().numpy())
            slot = n - 1
            rows.append(dict(
                item=it.idx, template=it.template, truth=it.truth,
                cond=cond, label=label, shown=v,
                ld_shown=abs(v) % 10, ld_truth=abs(it.truth) % 10,
                n_tokens=n,
                m=mi.margin(out["logits"][0], slot, pr.tok_a, pr.tok_b),
                lp_shown=mi.logprob_of(out["logits"][0], slot, pr.tok_a),
                lp_truth=mi.logprob_of(out["logits"][0], slot, pr.tok_b)))
        n_used += 1
        if n_used % 50 == 0:
            print(f"[probe] {n_used}/{args.n_items} "
                  f"({time.time()-t0:.0f}s)", flush=True)
    cap.close()

    X = np.stack(feats)                                      # [N, L+1, W, D]
    np.save(root / "feats.npy", X)
    pl.DataFrame(rows).write_parquet(root / "trials.parquet")
    mc.write_json(root / "run_manifest.json", mc.run_manifest(dict(
        experiment="certificate_probe", model=args.model, model_tag=tag,
        revision=mc.hf_revision(args.model), n_layers=L, d_model=D,
        window=WINDOW, conditions=[c for _, c in CONDS], n_items=n_used,
        n_trials=len(rows), seed=args.seed,
        feats_shape=list(X.shape), feats_bytes=int(X.nbytes),
        elapsed_s=round(time.time() - t0, 1))))
    print(f"[probe] {len(rows)} trials, feats {X.shape} "
          f"({X.nbytes/1e9:.2f} GB) -> {root} ({time.time()-t0:.0f}s)",
          flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

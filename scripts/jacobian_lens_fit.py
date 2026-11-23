"""Fit the Jacobian lens for one model and write label-free diagnostics.

The lens reads an intermediate residual through the model's average
Jacobian to the final layer:

    lens_l(h) = unembed(J_l @ h),   J_l = E[d h_final / d h_l]

Nothing is learned or tuned: J_l is an expectation of the model's own
Jacobian over a text corpus. The estimator, position masking and readout come
from the `jlens` package (github.com/anthropics/jacobian-lens, Apache-2.0).
This script supplies the corpus (a seeded WikiText-103 sample), the driver and
the diagnostics.

Layer conventions: a jlens layer l is the output of block l, while an
activation_capture layer l is the input to block l (index 0 = embeddings), so
jlens layer l equals activation_capture layer l + 1 (`LAYER_OFFSET`).

Diagnostics written to validation.json, per fitted layer and summarized:
  V1  relative distance of the last fitted J to the identity
  V2  effective rank of J_l (participation ratio of its singular values) as
      a fraction of d_model
  V3  mean cosine between J-lens and logit-lens unembedding vectors over a
      fixed vocabulary sample, and the first layer where it reaches 0.5,
      reported in both layer conventions and as percent of depth

Writes lens.pt (or lens.shard<k>.pt with --n-shards) and validation.json to
--out (default $EI_RUNS/jlens/<model tag>).

Usage: jacobian_lens_fit.py --model <hf id> [--n-prompts 100]
           [--shard k --n-shards n | --merge <lens.pt> ... | --validate-only]
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parent.parent
RUNS = Path(os.environ.get("EI_RUNS", Path.home() / "evidence-integration-runs"))
sys.path.insert(0, str(REPO / "src"))

LAYER_OFFSET = 1          # activation_capture layer = jlens layer + 1


def corpus(n: int, min_chars: int, seed: int) -> list[str]:
    """Return n WikiText-103 documents of at least min_chars, in seeded order."""
    from datasets import load_dataset
    ds = load_dataset("Salesforce/wikitext", "wikitext-103-raw-v1",
                      split="train")
    rng = np.random.default_rng(seed)
    out: list[str] = []
    for i in rng.permutation(len(ds)):
        t = ds[int(i)]["text"]
        if len(t) >= min_chars:
            out.append(t)
            if len(out) == n:
                break
    return out


def main() -> int:
    """Fit, merge or load the lens, then write validation.json."""
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    import jlens

    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--n-prompts", type=int, default=100)
    ap.add_argument("--dim-batch", type=int, default=8)
    ap.add_argument("--max-seq-len", type=int, default=128)
    ap.add_argument("--seed", type=int, default=20260810)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--out", default=None)
    ap.add_argument("--validate-only", action="store_true")
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--n-shards", type=int, default=1,
                    help="fit disjoint prompt slices in parallel, then "
                         "combine with --merge (JacobianLens.merge)")
    ap.add_argument("--merge", nargs="*", default=None,
                    help="lens .pt files to merge into --out/lens.pt")
    args = ap.parse_args()

    tag = args.model.split("/")[-1].lower().replace(".", "")
    out = Path(args.out or (RUNS / "jlens" / tag))
    out.mkdir(parents=True, exist_ok=True)
    lens_path = out / "lens.pt"
    t0 = time.time()

    tok = AutoTokenizer.from_pretrained(args.model)
    hf = AutoModelForCausalLM.from_pretrained(
        args.model, dtype=torch.float16).to(args.device).eval()
    model = jlens.from_hf(hf, tok)
    print(f"[jlens] {args.model}: n_layers={model.n_layers} "
          f"d_model={model.d_model}", flush=True)

    if args.merge:
        parts = [jlens.JacobianLens.load(p) for p in args.merge]
        lens = jlens.JacobianLens.merge(parts)   # n_prompts-weighted mean
        lens.save(str(lens_path))
        print(f"[jlens] merged {len(parts)} shards "
              f"({sum(p.n_prompts for p in parts)} prompts) -> {lens_path}",
              flush=True)
    elif not args.validate_only:
        prompts = corpus(args.n_prompts, 600, args.seed)
        prompts = prompts[args.shard::args.n_shards]
        lens_path = (out / f"lens.shard{args.shard}.pt"
                     if args.n_shards > 1 else lens_path)
        print(f"[jlens] corpus: {len(prompts)} wikitext docs "
              f"(shard {args.shard}/{args.n_shards}), median "
              f"{int(np.median([len(p) for p in prompts]))} chars", flush=True)
        lens = jlens.fit(model, prompts, dim_batch=args.dim_batch,
                         max_seq_len=args.max_seq_len,
                         checkpoint_path=str(out / f"ckpt{args.shard}.pt"),
                         checkpoint_every=5, resume=True)
        lens.save(str(lens_path))
        print(f"[jlens] fitted and saved -> {lens_path} "
              f"({time.time()-t0:.0f}s)", flush=True)
    else:
        lens = jlens.JacobianLens.load(str(lens_path))
    print(f"[jlens] {lens}", flush=True)

    report = validate(lens, model, hf, tok, args)
    (out / "validation.json").write_text(json.dumps(report, indent=2))
    print(json.dumps({k: v for k, v in report.items() if k != "per_layer"},
                     indent=2))
    print(f"[jlens] done ({time.time()-t0:.0f}s)", flush=True)
    return 0


def validate(lens, model, hf, tok, args) -> dict:
    """Return the V1 to V3 diagnostics of a fitted lens as a JSON-ready dict."""
    import torch
    W_U = hf.lm_head.weight.detach().float()            # [V, D]
    rep: dict = dict(model=args.model, n_prompts=lens.n_prompts,
                     d_model=lens.d_model, layers=lens.source_layers,
                     layer_offset_note="activation_capture layer = jlens layer + 1",
                     per_layer={})
    logit_dirs = W_U                                     # J = I  <=> logit lens
    ln = torch.linalg.norm
    for ly in lens.source_layers:
        J = lens.jacobians[ly].float().to(W_U.device)
        # V2 effective rank: participation ratio of the singular values,
        # a scale-free count of the directions J uses
        sv = torch.linalg.svdvals(J)
        eff = float((sv.sum() ** 2) / (sv ** 2).sum())
        # V3 cosine between J-lens vectors (rows of W_U J) and logit-lens
        # vectors (rows of W_U), on a fixed random vocabulary sample
        g = torch.Generator(device="cpu").manual_seed(0)
        idx = torch.randperm(W_U.shape[0], generator=g)[:2048].to(W_U.device)
        a = (W_U[idx] @ J)
        b = logit_dirs[idx]
        cos = float((torch.nn.functional.cosine_similarity(a, b, dim=-1)).mean())
        rep["per_layer"][str(ly)] = dict(
            eff_rank=eff, eff_rank_frac=eff / lens.d_model,
            cos_to_logit_lens=cos, fro_norm=float(ln(J)),
            diag_mean=float(J.diagonal().mean()))
    # Top layer: relative distance of the last fitted J to the identity
    top = lens.source_layers[-1]
    Jt = lens.jacobians[top].float()
    eye = torch.eye(lens.d_model)
    rep["top_layer"] = dict(
        layer=top, rel_dist_to_identity=float(ln(Jt - eye) / ln(eye)),
        cos_to_logit_lens=rep["per_layer"][str(top)]["cos_to_logit_lens"])
    cs = [rep["per_layer"][str(ly)]["cos_to_logit_lens"]
          for ly in lens.source_layers]
    er = [rep["per_layer"][str(ly)]["eff_rank_frac"]
          for ly in lens.source_layers]
    rep["eff_rank_frac"] = dict(first=er[0], min=min(er), max=max(er),
                                   last=er[-1], argmin=int(np.argmin(er)))
    rep["cos_curve"] = dict(first=cs[0], last=cs[-1], monotone_frac=float(
        np.mean(np.diff(cs) > 0)))
    # First layer where the cosine reaches 0.5 (the workspace onset)
    cross = next((ly for ly, c in zip(lens.source_layers, cs) if c >= 0.5),
                 None)
    # `lens.source_layers` are jlens indices. Layers quoted elsewhere use
    # activation_capture indices, and the depth fraction is that index over
    # n_layers, so the onset is reported in both conventions.
    rep["cos_cross_0p5_layer_jlens"] = cross
    rep["cos_cross_0p5_layer_activation_capture"] = (
        None if cross is None else cross + LAYER_OFFSET)
    rep["cos_cross_0p5_pct_depth"] = (
        None if cross is None else
        round(100 * (cross + LAYER_OFFSET) / model.n_layers, 1))
    rep["depth_fraction_convention"] = "activation_capture layer / n_layers"
    return rep


if __name__ == "__main__":
    raise SystemExit(main())

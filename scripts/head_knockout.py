"""Attention knockouts by named head, sliding window and fractional depth.

Items are own-error items drawn by `interventions.disagreement_items`. For
each item the prompt that shows the model's attractor is primed with
`pair_prime`, so the readout sits at the first token where attractor and truth
diverge. Every knockout blocks attention from the positions after the shown
value (through the answer slot) to the shown-value tokens, and records the
log-probability and rank of the attractor token and the attractor-minus-truth
logit margin at the answer slot.

heads (--heads)  Seven heads that attend selectively to the shown value in
    the activation-capture attention maps of the model they were named on:
    four spreaders in layers 17 to 22 that read it from all downstream
    positions, and three answer-slot readers in layers 24 to 28. Each head is
    knocked out alone, and each group together, alongside random (layer,
    head) groups of the same sizes.
window  A width-4 knockout window slid across the stack in steps of 2.
frac_band  The band at 62 to 88 percent of depth (Llama's layers 20 to 28 as
    a fraction of its depth), with a control that blocks the same number of
    random key positions before the shown value instead.

Writes head_knockout.parquet and run_manifest.json to
<out-root>/<model tag>/ (default $EI_RUNS/head-knockout).

Usage: head_knockout.py --model <hf id> [--heads] [--shard] [--n-items 100]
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

# (layer, head) pairs selected from captured attention maps
SPREADERS = [(17, 24), (18, 28), (19, 3), (22, 14)]
READERS = [(24, 27), (26, 15), (28, 15)]
FRAC_BAND = (0.62, 0.88)          # Llama's layers 20-28 as a fraction of depth
WIN = 4                           # sliding transport window width


def main() -> int:
    """Run the knockouts for one model and write the outputs."""
    import polars as pl
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--n-items", type=int, default=100)
    ap.add_argument("--seed", type=int, default=20260810)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--out-root", default=None)
    ap.add_argument("--shard", action="store_true",
                    help="spread the model across all visible GPUs "
                         "(device_map=auto), for models that do not fit on one")
    ap.add_argument("--heads", action="store_true",
                    help="run the named-head knockouts (only meaningful on "
                         "the model the heads were named on)")
    args = ap.parse_args()

    tag = args.model.split("/")[-1].lower().replace(".", "")
    root = (Path(args.out_root or (RUNS / "head-knockout")) / tag)
    root.mkdir(parents=True, exist_ok=True)
    t0 = time.time()

    tok = AutoTokenizer.from_pretrained(args.model)
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    specs, _ = mc.build_design(REPO, tag, 10_000, args.seed, tok=None,
                               n_full=0)
    chosen, sizes = mi.disagreement_items(specs, args.n_items, args.seed)
    corpus = {it.idx: it for it in b2.gen_candidates(n=6000, seed=b2.SEED)}

    model = (AutoModelForCausalLM.from_pretrained(
        args.model, dtype=torch.float16, attn_implementation="eager",
        device_map="auto").eval() if args.shard else
        AutoModelForCausalLM.from_pretrained(
            args.model, dtype=torch.float16,
            attn_implementation="eager").to(args.device).eval())
    # with device_map the blocks live on different GPUs, so the Intervener is
    # given the device of the first parameter (where input ids go)
    dev =(next(model.parameters()).device if args.shard else args.device)
    # multimodal wrappers (Gemma-4) nest the text config and expose no
    # top-level num_hidden_layers
    tcfg = model.config.get_text_config()
    L, H = tcfg.num_hidden_layers, tcfg.num_attention_heads
    iv = mi.Intervener(model, dev)
    band = list(range(int(round(FRAC_BAND[0] * L)),
                      int(round(FRAC_BAND[1] * L))))
    print(f"[head_knockout] {tag}: L={L} H={H}; fractional band {FRAC_BAND} -> "
          f"layers {band[0]}..{band[-1]}; {len(chosen)} items", flush=True)

    rng = np.random.default_rng(args.seed)
    rand_heads = [(int(rng.integers(0, L)), int(rng.integers(0, H)))
                  for _ in range(len(SPREADERS))]
    rand_heads3 = rand_heads[:len(READERS)]

    rows: list[dict] = []
    n_skip = 0
    for n_done, s in enumerate(chosen):
        item = corpus[s.item]
        trials = {t.kind + (str(t.ctrl_idx) if t.kind == "control" else ""): t
                  for t in mc.render_trials(tok, s, item, n_controls=1)}
        if "attractor" not in trials:
            n_skip += 1
            continue
        rec, none_t = trials["attractor"], trials["none"]
        pr = mi.pair_prime(tok, rec.text, s.attractor, s.truth)
        pn = mi.pair_prime(tok, none_t.text, s.attractor, s.truth)
        if pr is None or pn is None:
            n_skip += 1
            continue
        slot = len(pr.ids) - 1
        span = rec.spans["shown_val"]
        keys = list(range(*span))
        qpos = list(range(span[1], len(pr.ids)))
        if not qpos:
            n_skip += 1
            continue
        _r, r_logits = iv.capture(pr.ids)
        _n, n_logits = iv.capture(pn.ids)
        base = dict(item=s.item, truth=s.truth, attractor=s.attractor,
                    n_tokens=len(pr.ids), slot=slot,
                    own_errors_accept_attractor=s.accept_attractor,
                    own_errors_A_attractor=s.a_attractor, own_errors_A_truth=s.a_truth,
                    lp_clean=mi.logprob_of(r_logits, slot, pr.tok_a),
                    lp_none=mi.logprob_of(n_logits, len(pn.ids) - 1, pr.tok_a),
                    m_clean=mi.margin(r_logits, slot, pr.tok_a, pr.tok_b))

        def run(name, arm, layers, heads):
            lg = iv.knockout_run(pr.ids, qpos, keys, layers,
                                 heads=heads, n_heads=H)
            rows.append(dict(base, exp=name, arm=arm, n_layers=len(layers),
                             lp_attr=mi.logprob_of(lg, slot, pr.tok_a),
                             m=mi.margin(lg, slot, pr.tok_a, pr.tok_b),
                             rank_attr=mi.rank_of(lg, slot, pr.tok_a)))

        # ---- heads: single, grouped, random groups of matched size --------
        if args.heads:
            for (ly, hd) in SPREADERS + READERS:
                if ly < L and hd < H:
                    run("heads", f"L{ly}H{hd}", [ly], [hd])
            for gname, grp in (("spreaders", SPREADERS), ("readers", READERS),
                               ("random4", rand_heads),
                               ("random3", rand_heads3)):
                for (ly, hd) in grp:
                    if ly >= L or hd >= H:
                        continue
                    run("heads_group_part", gname, [ly], [hd])
                # whole group in one forward pass, each layer masked for its
                # own head set
                by_layer: dict[int, list[int]] = {}
                for (ly, hd) in grp:
                    if ly < L and hd < H:
                        by_layer.setdefault(ly, []).append(hd)
                lg = _multi_layer_head_knockout(iv, pr.ids, qpos, keys,
                                                by_layer, H)
                rows.append(dict(base, exp="heads_group", arm=gname,
                                 n_layers=len(by_layer),
                                 lp_attr=mi.logprob_of(lg, slot, pr.tok_a),
                                 m=mi.margin(lg, slot, pr.tok_a, pr.tok_b),
                                 rank_attr=mi.rank_of(lg, slot, pr.tok_a)))

        # ---- window: sliding transport window ------------------------------
        for lo in range(0, L - WIN + 1, 2):
            run("window", f"L{lo}_{lo+WIN-1}", list(range(lo, lo + WIN)), None)

        # ---- frac_band: fractional-depth band and its random-key control --
        run("frac_band", "shown_value", band, None)
        rand_keys = [int(rng.choice(list(range(1, span[0])) or [1]))
                     for _ in keys]
        lg = iv.knockout_run(pr.ids, qpos, rand_keys, band)
        rows.append(dict(base, exp="frac_band", arm="random_ctrl",
                         n_layers=len(band),
                         lp_attr=mi.logprob_of(lg, slot, pr.tok_a),
                         m=mi.margin(lg, slot, pr.tok_a, pr.tok_b),
                         rank_attr=mi.rank_of(lg, slot, pr.tok_a)))
        if n_done % 20 == 0:
            print(f"[head_knockout] {n_done}/{len(chosen)} ({time.time()-t0:.0f}s)",
                  flush=True)

    pl.DataFrame(rows).write_parquet(root / "head_knockout.parquet")
    mc.write_json(root / "run_manifest.json", mc.run_manifest(dict(
        experiment="head_knockout", model=args.model, model_tag=tag,
        revision=mc.hf_revision(args.model), n_layers=L, n_heads=H,
        frac_band=FRAC_BAND, band_layers=band, window=WIN,
        spreaders=SPREADERS, readers=READERS, random_heads=rand_heads,
        n_items=len(chosen), n_skipped=n_skip, strata=sizes,
        seed=args.seed, n_rows=len(rows),
        elapsed_s=round(time.time() - t0, 1))))
    print(f"[head_knockout] done: {len(rows)} rows, {n_skip} skipped -> {root} "
          f"({time.time()-t0:.0f}s)", flush=True)
    return 0


def _multi_layer_head_knockout(iv, ids, qpos, keys, by_layer, n_heads):
    """Block a different head set in each of several layers, in one pass."""
    import torch
    T = len(ids)
    handles = []
    masks = {}
    for ly, hds in by_layer.items():
        blk = torch.zeros((1, n_heads, T, T), dtype=torch.float32,
                          device=iv.device)
        for q in qpos:
            for k in keys:
                blk[0, torch.tensor(hds, device=iv.device), q, k] = float("-inf")
        causal = torch.triu(torch.full((1, 1, T, T), float("-inf"),
                                       device=iv.device,
                                       dtype=iv.model.dtype), diagonal=1)
        masks[ly] = (causal.float() + blk).to(iv.model.dtype)

    def mk(ly):
        def pre(_m, a, kw):
            kw["attention_mask"] = masks[ly]
            return a, kw
        return pre

    for ly in by_layer:
        handles.append(iv.layers[ly].register_forward_pre_hook(
            mk(ly), with_kwargs=True))
    try:
        with torch.inference_mode():
            out = iv.model(input_ids=torch.tensor([ids], device=iv.device),
                           use_cache=False)
    finally:
        for h in handles:
            h.remove()
    return out.logits[0]


if __name__ == "__main__":
    raise SystemExit(main())

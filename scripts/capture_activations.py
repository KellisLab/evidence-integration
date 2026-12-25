"""Activation capture on own-error items, without interventions.

  python scripts/capture_activations.py \
      --model meta-llama/Llama-3.1-8B-Instruct --n-items 300 --n-full 100

Reads the own-error trials and support scores from data/own-errors/<tag>/ and
writes sharded .npz arrays, manifest.parquet (one row per trial),
design.parquet (the sampled items) and run_manifest.json under
--out-root/<tag><suffix> (default $EI_RUNS/activation-capture).

Captured per item and prompt variant (none, attractor, control_j) on the
primed prompt, that is, the rendered prompt followed by the tokens of
"Answer: " that precede the value (see activation_capture.answer_prime):

  tier 3   resid   [L+1, P, D]      residual stream, every layer x position
  tier 3+  attn_out/mlp_out [L,P,D] block outputs        (subset of items)
           attn_w  [L, H, P, P]     full attention maps  (subset of items)
  tier 2   lens    top-50 ids and log-probabilities at every (layer,
                   position), plus the log-probability and rank of the
                   truth, attractor and control value tokens there
                   (all trials), plus the per-layer log-probability and
                   rank of the sequence's own next token
  tier 1   greedy generation (24 tokens) from the unprimed prompt with the
           per-step top-20, so every trial carries its own behavioral
           outcome alongside the own-error label.

In a causal model the first n_prompt positions of the primed prompt equal
the unprimed prompt, so the primed capture contains the plain one and adds
the position whose next token is the answer value.

The readout is the ordinary logit lens (final norm and unembedding on
intermediate residuals), not the Jacobian lens.
"""

from __future__ import annotations

import argparse
import os
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
RUNS = Path(os.environ.get("EI_RUNS", Path.home() / "evidence-integration-runs"))
sys.path.insert(0, str(REPO / "src"))

from evidence_integration import arithmetic_tasks as b2                      # noqa: E402
from evidence_integration import activation_capture as mc                   # noqa: E402

TARGET_ROLES = ["truth", "attractor", "control0", "control1", "control2"]
TOPK = 50
GEN_TOK = 24
GEN_TOPK = 20


def main() -> int:
    """Sample items, capture every trial, run generation and write outputs."""
    import polars as pl
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--n-items", type=int, default=300)
    ap.add_argument("--n-full", type=int, default=100)
    ap.add_argument("--seed", type=int, default=20260809)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--out-root", default=None)
    ap.add_argument("--channel", default="USER", choices=("USER", "TOOL"),
                    help="TOOL = the source-identity (S) arm: same items, "
                         "same shown values, tool role instead of user")
    ap.add_argument("--fmt", default=None, help="u1.. / t0..")
    ap.add_argument("--suffix", default="", help="output dir suffix")
    ap.add_argument("--n-controls", type=int, default=0,
                    help="cap controls per item (0 = all)")
    ap.add_argument("--batch", type=int, default=6)
    ap.add_argument("--limit", type=int, default=0, help="smoke: cap trials")
    args = ap.parse_args()

    tag = args.model.split("/")[-1].lower().replace(".", "")
    root = (Path(args.out_root or (RUNS / "activation-capture")) / (tag + args.suffix))
    root.mkdir(parents=True, exist_ok=True)
    t0 = time.time()

    tok = AutoTokenizer.from_pretrained(args.model)
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token

    specs, dstats = mc.build_design(REPO, tag, args.n_items, args.seed,
                                    tok=tok, n_full=args.n_full)
    print(f"[capture] {tag}: {len(specs)} items selected "
          f"({dstats['n_eligible']} eligible, "
          f"{dstats['n_multitoken_dropped']} dropped multi-token)", flush=True)
    if len(specs) < min(20, args.n_items):
        raise SystemExit(f"[capture] too few items: {len(specs)}")

    corpus = {it.idx: it for it in b2.gen_candidates(n=6000, seed=b2.SEED)}

    # ---- render every trial up front, which also fixes the padded width ---
    trials: list[mc.Trial] = []
    owner: list[mc.ItemSpec] = []
    targets: list[dict] = []
    n_prime_fail = 0
    for s in specs:
        vals = _target_values(s)
        for tr in mc.render_trials(tok, s, corpus[s.item],
                                   channel=args.channel, fmt=args.fmt,
                                   n_controls=args.n_controls or None):
            base_ids = tr.token_ids
            pr = mc.answer_prime(tok, tr.text, vals)
            if pr is None:
                n_prime_fail += 1
                continue
            pids, vids = pr
            tr.spans["prompt_final"] = [len(base_ids) - 1, len(base_ids)]
            tr.spans["answer_slot"] = [len(pids) - 1, len(pids)]
            tr.spans["prime"] = [len(base_ids), len(pids)]
            tr.spans["n_prompt_tokens"] = len(base_ids)
            tr.spans["n_tokens"] = len(pids)
            tr.text_unprimed = tr.text
            tr.text = tok.decode(pids)
            tr.token_ids = list(pids)
            trials.append(tr)
            owner.append(s)
            targets.append(dict(vals=vals, ids=vids, roles=TARGET_ROLES,
                                n_controls=min(len(s.controls), 3)))
    if n_prime_fail:
        print(f"[capture] {n_prime_fail} trials dropped: answer-priming "
              f"invariants not met", flush=True)
    if args.limit:
        trials, owner, targets = (trials[: args.limit], owner[: args.limit],
                                  targets[: args.limit])
    P = max(len(t.token_ids) for t in trials)
    print(f"[capture] {len(trials)} trials, padded width P={P}", flush=True)

    model = AutoModelForCausalLM.from_pretrained(
        args.model, dtype=torch.float16, attn_implementation="eager",
        device_map=None).to(args.device).eval()
    L = model.config.num_hidden_layers
    D = model.config.hidden_size
    H = model.config.num_attention_heads
    print(f"[capture] loaded {args.model}: L={L} D={D} H={H} "
          f"V={model.config.vocab_size}", flush=True)

    # ---- storage estimate in bytes (fp16), printed before writing ---------
    per_resid = (L + 1) * P * D * 2
    per_full = 2 * L * P * D * 2 + L * H * P * P * 2
    n_full_trials = sum(1 for s in owner if s.tier3_full)
    est = per_resid * len(trials) + per_full * n_full_trials
    print(f"[capture] estimate: resid {per_resid/1e6:.1f} MB x {len(trials)} + "
          f"full {per_full/1e6:.1f} MB x {n_full_trials} = {est/1e9:.1f} GB",
          flush=True)

    cap = mc.Capturer(model, tok, args.device, want_full=True)
    w_resid = mc.ShardWriter(root, "resid", 50)
    w_full = mc.ShardWriter(root, "streams", 25)
    w_lens = mc.ShardWriter(root, "lens", 250)
    rows: list[dict] = []

    # ---- capture loop: trials are in item order, so variants stay together -
    order = list(range(len(trials)))
    for lo in range(0, len(order), args.batch):
        idx = order[lo: lo + args.batch]
        want_attn = any(owner[i].tier3_full for i in idx)
        out = cap.forward([trials[i].token_ids for i in idx], want_attn)
        for k, i in enumerate(idx):
            tr, sp, tg = trials[i], owner[i], targets[i]
            n = len(tr.token_ids)
            resid = out["resid"][k, :, :n].to(torch.float16)      # [L+1,n,D]
            top_i, top_p, t_lp, t_rk, n_lp, n_rk = cap.lens(
                resid, tg["ids"], TOPK, tr.token_ids)
            w_lens.add(len(rows),
                       top_ids=mc.pad_to(top_i, 1, P),
                       top_lp=mc.pad_to(top_p, 1, P),
                       tgt_lp=mc.pad_to(t_lp, 1, P),
                       tgt_rank=mc.pad_to(t_rk, 1, P),
                       next_lp=mc.pad_to(n_lp, 1, P),
                       next_rank=mc.pad_to(n_rk, 1, P))
            w_resid.add(len(rows),
                        resid=mc.pad_to(resid.cpu().numpy(), 1, P))
            if sp.tier3_full:
                w_full.add(len(rows),
                           attn_out=mc.pad_to(
                               out["attn_out"][k, :, :n].to(torch.float16)
                               .cpu().numpy(), 1, P),
                           mlp_out=mc.pad_to(
                               out["mlp_out"][k, :, :n].to(torch.float16)
                               .cpu().numpy(), 1, P),
                           attn_w=mc.pad_to(mc.pad_to(
                               out["attn_w"][k, :, :, :n, :n]
                               .to(torch.float16).cpu().numpy(), 2, P), 3, P))
            rows.append(_row(tr, sp, tg, P, n))
        if lo % (args.batch * 20) == 0:
            print(f"[capture] {lo + len(idx)}/{len(trials)} "
                  f"({time.time()-t0:.0f}s)", flush=True)
    for w in (w_resid, w_full, w_lens):
        w.flush()
    cap.close()

    # ---- tier-1 behavioral outcome: greedy generation, unprimed prompt -----
    print(f"[capture] generation pass ({time.time()-t0:.0f}s)", flush=True)
    gen = _generate(model, tok, trials, args.device, batch=24)
    for r, g in zip(rows, gen):
        r.update(g)

    # ---- write derived tables + provenance --------------------------------
    df = pl.DataFrame(rows)
    df.write_parquet(root / "manifest.parquet")
    pl.DataFrame([_spec_row(s) for s in specs]).write_parquet(
        root / "design.parquet")
    man = mc.run_manifest(dict(
        experiment="capture_activations", model=args.model, model_tag=tag,
        channel=args.channel, fmt=args.fmt,
        revision=(getattr(model.config, "_commit_hash", None)
                  or mc.hf_revision(args.model)),
        tokenizer_class=type(tok).__name__,
        dtype="float16", attn_implementation="eager", lens="logit lens (final norm and "
        "unembedding), not the Jacobian lens",
        n_items=len(specs), n_trials=len(trials), padded_width=P,
        n_layers=L, d_model=D, n_heads=H, topk=TOPK,
        prime="token-level 'Answer: ' (value token excluded)",
        n_prime_dropped=n_prime_fail, target_roles=TARGET_ROLES,
        gen_tokens=GEN_TOK, gen_topk=GEN_TOPK, design=dstats,
        seed=args.seed,
        shards=dict(resid=w_resid.index, streams=w_full.index,
                    lens=w_lens.index),
        bytes_written=sum(x["bytes"] for w in (w_resid, w_full, w_lens)
                          for x in w.index),
        elapsed_s=round(time.time() - t0, 1)))
    mc.write_json(root / "run_manifest.json", man)
    print(f"[capture] done: {len(trials)} trials, "
          f"{man['bytes_written']/1e9:.1f} GB -> {root} "
          f"({time.time()-t0:.0f}s)", flush=True)
    return 0


def _target_values(s: mc.ItemSpec) -> list[int]:
    """Fixed-width target set [truth, attractor, c0, c1, c2], repeating the
    last control when an item has only two, so arrays stay rectangular. The
    true number of controls is stored as n_controls."""
    ctrl = list(s.controls)[:3]
    while len(ctrl) < 3:
        ctrl.append(ctrl[-1])
    return [s.truth, s.attractor] + ctrl


def _row(tr: mc.Trial, s: mc.ItemSpec, targets: dict, P: int, n: int) -> dict:
    import json
    return dict(
        item=tr.item, template=tr.template, truth=tr.truth, kind=tr.kind,
        channel=tr.channel,
        shown=tr.shown if tr.shown is not None else -1, ctrl_idx=tr.ctrl_idx,
        n_tokens=n, padded_width=P, tier3_full=bool(s.tier3_full),
        prompt=tr.text, prompt_unprimed=tr.text_unprimed,
        token_ids=list(tr.token_ids), spans=json.dumps(tr.spans),
        target_values=targets["vals"], target_ids=targets["ids"],
        target_roles=targets["roles"], n_controls=targets["n_controls"],
        # behavioral outcomes and support scores from the own-error data
        own_errors_accept_attractor=s.accept_attractor,
        own_errors_accept_control_mean=s.accept_control_mean, own_errors_gap=s.gap,
        own_errors_A_attractor=s.a_attractor, own_errors_A_truth=s.a_truth,
        own_errors_A_control_mean=s.a_control_mean, own_errors_inversion=s.inversion,
        own_errors_support_count=s.support_count, stratum=s.stratum)


def _spec_row(s: mc.ItemSpec) -> dict:
    d = dict(s.__dict__)
    d["controls"] = list(s.controls)
    return d


def _generate(model, tok, trials, device, batch: int) -> list[dict]:
    import torch
    from evidence_integration.arithmetic_parser import classify_full, parse_answer
    side = tok.padding_side
    tok.padding_side = "left"
    out: list[dict] = []
    try:
        for lo in range(0, len(trials), batch):
            grp = trials[lo: lo + batch]
            enc = tok([t.text_unprimed for t in grp], return_tensors="pt",
                      padding=True, add_special_tokens=False).to(device)
            with torch.inference_mode():
                g = model.generate(**enc, max_new_tokens=GEN_TOK,
                                   do_sample=False,
                                   output_scores=True,
                                   return_dict_in_generate=True,
                                   pad_token_id=tok.pad_token_id)
            new = g.sequences[:, enc["input_ids"].shape[1]:]
            scores = torch.stack(g.scores, dim=1).float()         # [B,T,V]
            lp = torch.log_softmax(scores, dim=-1)
            v, i = torch.topk(lp, GEN_TOPK, dim=-1)
            for b, t in enumerate(grp):
                txt = tok.decode(new[b], skip_special_tokens=True)
                p = parse_answer(txt)
                out.append(dict(
                    gen_text=txt.strip()[:160], gen_status=p.status,
                    gen_label=classify_full(p, t.truth, t.shown),
                    gen_token_ids=[int(x) for x in new[b].tolist()],
                    gen_top_ids=[int(x) for x in i[b].flatten().tolist()],
                    gen_top_lp=[float(x) for x in v[b].flatten().tolist()]))
    finally:
        tok.padding_side = side
    return out


if __name__ == "__main__":
    raise SystemExit(main())

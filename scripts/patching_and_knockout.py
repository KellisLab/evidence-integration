"""Activation patching and attention knockout in the own-error experiment.

For each item the recipient run shows the attractor (the model's own
characteristic wrong answer) and the donor run shows a control value. The two
prompts are token-identical except for the shown value. The readout is the
decision margin m = logit(attractor) - logit(truth) at the answer slot.

Readout. The prompt is primed with "Answer: " and the longest common token
prefix of the two values (interventions.pair_prime), so the answer slot is
the first token at which attractor and truth differ. This also handles values
that span several tokens.

Patching. The recipient's residual stream at one layer is replaced by the
donor's at a set of positions, for every layer 0..L-1 (step --layer-step).
Position arms: answer_slot, shown_value (all tokens of the shown value) and
pre_shown (up to eight positions just before it). Donor and recipient are
identical before the shown value, so the pre_shown arm leaves the margin
unchanged by construction, a null arm for the patching code. Patching needs
donor and recipient to be token-aligned. Unaligned items skip patching and
keep the knockout.

Knockout. Attention from a set of query positions to a set of key positions
is blocked over a band of layers, with the residual stream untouched. Bands:
layers 20-28 (BAND, the uptake band), 0-19, and all layers. Query sets:
slot_only blocks the direct read by the answer slot, and all_downstream
blocks every position after the shown value, so inside the band the value
cannot be read by any later position. Key sets: shown_value (the first token
of the shown value) and random_ctrl (as many positions as the shown value
has tokens, drawn from the question span), which measures the effect of
blocking unrelated keys.

Items come from interventions.disagreement_items, which over-samples items
whose outcome differs between the attractor and control arms. Writes
patch.parquet, knockout.parquet and run_manifest.json to
$EI_RUNS/patching-knockout/<tag><suffix>/ (or --out-root).

Usage:
  python scripts/patching_and_knockout.py \
      --model meta-llama/Llama-3.1-8B-Instruct --n-items 120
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

from evidence_integration import arithmetic_tasks as b2                    # noqa: E402
from evidence_integration import activation_capture as mc                 # noqa: E402
from evidence_integration import interventions as mi               # noqa: E402

BAND = list(range(20, 29))          # the uptake band, layers 20-28


def main() -> int:
    """Run the patch sweep and the knockout grid over the chosen items."""
    import polars as pl
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--n-items", type=int, default=120)
    ap.add_argument("--seed", type=int, default=20260810)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--out-root", default=None)
    ap.add_argument("--suffix", default="")
    ap.add_argument("--layer-step", type=int, default=1)
    args = ap.parse_args()

    tag = args.model.split("/")[-1].lower().replace(".", "")
    root = (Path(args.out_root or (RUNS / "patching-knockout")) / (tag + args.suffix))
    root.mkdir(parents=True, exist_ok=True)
    t0 = time.time()

    tok = AutoTokenizer.from_pretrained(args.model)
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token

    # No single-token filter: pair priming handles multi-token values.
    specs, dstats = mc.build_design(REPO, tag, 10_000, args.seed, tok=None,
                                    n_full=0)
    chosen, sizes = mi.disagreement_items(specs, args.n_items, args.seed)
    print(f"[patching] {tag}: {len(chosen)} items from {len(specs)} eligible; "
          f"strata {json.dumps(sizes)}", flush=True)

    corpus = {it.idx: it for it in b2.gen_candidates(n=6000, seed=b2.SEED)}
    model = AutoModelForCausalLM.from_pretrained(
        args.model, dtype=torch.float16,
        attn_implementation="eager").to(args.device).eval()
    L = model.config.num_hidden_layers
    iv = mi.Intervener(model, args.device)
    print(f"[patching] loaded {args.model}: L={L}", flush=True)

    layers = list(range(0, L, args.layer_step))
    rows: list[dict] = []
    ko_rows: list[dict] = []
    skips: dict[str, int] = {}
    rng = np.random.default_rng(args.seed)

    for n_done, s in enumerate(chosen):
        item = corpus[s.item]
        trials = {t.kind + (str(t.ctrl_idx) if t.kind == "control" else ""): t
                  for t in mc.render_trials(tok, s, item)}
        if "attractor" not in trials or "control0" not in trials:
            skips["no_control"] = skips.get("no_control", 0) + 1
            continue
        rec, don, none_t = trials["attractor"], trials["control0"], trials["none"]

        # Pair priming: read at the first token where truth and attractor
        # differ (the value token itself for single-token values).
        pr = mi.pair_prime(tok, rec.text, s.attractor, s.truth)
        pd = mi.pair_prime(tok, don.text, s.attractor, s.truth)
        pn = mi.pair_prime(tok, none_t.text, s.attractor, s.truth)
        if pr is None or pd is None or pn is None:
            skips["prime_failed"] = skips.get("prime_failed", 0) + 1
            continue
        slot, n_slot = len(pr.ids) - 1, len(pn.ids) - 1
        shown_span = rec.spans["shown_val"]
        shown_pos = shown_span[0]
        # Patching needs donor and recipient to be token-aligned. The knockout
        # and the readout do not. On a tokenizer that splits numbers into
        # digits the two shown values often differ in length, so an unaligned
        # item skips patching only.
        aligned = (len(pr.ids) == len(pd.ids)
                   and don.spans["shown_val"][0] == shown_pos
                   and [i for i, (x, y) in enumerate(zip(pr.ids, pd.ids))
                        if x != y] == list(range(*shown_span)))
        if not aligned:
            skips["patch_unaligned_readout_kept"] = skips.get(
                "patch_unaligned_readout_kept", 0) + 1

        r_resid, r_logits = iv.capture(pr.ids)
        d_resid, d_logits = iv.capture(pd.ids)
        _n_resid, n_logits = iv.capture(pn.ids)
        d_slot = len(pd.ids) - 1
        base = dict(item=s.item, template=s.template, truth=s.truth,
                    attractor=s.attractor, control=don.shown,
                    n_tokens=len(pr.ids), slot=slot, shown_pos=shown_pos,
                    n_prime=pr.n_prime,
                    n_shared_value=pr.n_shared_value,
                    tok_attr=pr.tok_a, tok_truth=pr.tok_b,
                    own_errors_gap=s.gap, own_errors_accept_attractor=s.accept_attractor,
                    own_errors_accept_control_mean=s.accept_control_mean,
                    own_errors_A_attractor=s.a_attractor, own_errors_A_truth=s.a_truth,
                    # the no-reference prompt is shorter and has its own
                    # answer slot, n_slot
                    m_recipient=mi.margin(r_logits, slot, pr.tok_a, pr.tok_b),
                    m_donor=mi.margin(d_logits, d_slot, pr.tok_a, pr.tok_b),
                    aligned=bool(aligned),
                    m_none=mi.margin(n_logits, n_slot, pr.tok_a, pr.tok_b),
                    lr_attr_none=mi.rank_of(n_logits, n_slot, pr.tok_a),
                    lr_attr_donor=mi.rank_of(d_logits, d_slot, pr.tok_a),
                    lp_attr_none=mi.logprob_of(n_logits, n_slot, pr.tok_a),
                    lp_attr_recipient=mi.logprob_of(r_logits, slot, pr.tok_a),
                    lp_attr_donor=mi.logprob_of(d_logits, d_slot, pr.tok_a))

        # ---- patch sweep, three position arms ----------------------------
        arms = {} if not aligned else {
            "answer_slot": [slot],
            "shown_value": list(range(*shown_span)),
            "pre_shown": list(range(max(0, shown_pos - 8), shown_pos)),
        }
        for arm, pos in arms.items():
            for ly in layers:
                lg = iv.patch_run(pr.ids, d_resid, ly, pos)
                rows.append(dict(base, exp="patch", arm=arm, layer=ly,
                                 m=mi.margin(lg, slot, pr.tok_a, pr.tok_b),
                                 rank_attr=mi.rank_of(lg, slot, pr.tok_a),
                                 rank_truth=mi.rank_of(lg, slot, pr.tok_b)))

        # ---- knockout, 3 layer bands x 2 query sets x 2 key sets ---------
        qspan = item_question_span(rec, shown_pos)
        # random control: as many keys as the shown value has tokens
        n_keys = shown_span[1] - shown_span[0]
        rand_keys = [int(x) for x in rng.choice(
            qspan, size=min(n_keys, len(qspan)), replace=False)]
        qsets = {"slot_only": [slot],
                 "all_downstream": list(range(shown_span[1], len(pr.ids)))}
        for band_name, band in (("band_20_28", [x for x in BAND if x < L]),
                                ("early_0_19", list(range(0, min(20, L)))),
                                ("all", list(range(L)))):
            for q_name, qpos in qsets.items():
                for key_name, keys in (("shown_value", [shown_pos]),
                                       ("random_ctrl", rand_keys)):
                    lg = iv.knockout_run(pr.ids, qpos, keys, band)
                    ko_rows.append(dict(
                        base, exp="knockout", band=band_name, queries=q_name,
                        keys=key_name, n_layers=len(band), key_pos=keys[0],
                        n_queries=len(qpos),
                        m=mi.margin(lg, slot, pr.tok_a, pr.tok_b),
                        rank_attr=mi.rank_of(lg, slot, pr.tok_a),
                        rank_truth=mi.rank_of(lg, slot, pr.tok_b),
                        lp_attr=mi.logprob_of(lg, slot, pr.tok_a)))
        if n_done % 10 == 0:
            print(f"[patching] {n_done}/{len(chosen)} items "
                  f"({time.time()-t0:.0f}s)", flush=True)

    pl.DataFrame(rows).write_parquet(root / "patch.parquet")
    pl.DataFrame(ko_rows).write_parquet(root / "knockout.parquet")
    man = mc.run_manifest(dict(
        experiment="patching_and_knockout", model=args.model, model_tag=tag,
        revision=mc.hf_revision(args.model), dtype="float16",
        attn_implementation="eager", n_items=len(chosen),
        n_skipped=sum(skips.values()), skip_reasons=skips,
        strata=sizes, layers=layers, band=BAND, seed=args.seed,
        readout="first-divergent-token pair priming",
        n_patch_rows=len(rows), n_knockout_rows=len(ko_rows),
        elapsed_s=round(time.time() - t0, 1)))
    mc.write_json(root / "run_manifest.json", man)
    print(f"[patching] done: {len(rows)} patch + {len(ko_rows)} knockout rows, "
          f"{sum(skips.values())} items skipped {skips} -> {root} "
          f"({time.time()-t0:.0f}s)", flush=True)
    return 0


def item_question_span(trial, shown_pos: int) -> list[int]:
    """Key positions for the random knockout control: inside the question and
    before the shown value, so never the value or the trailing chat scaffold."""
    lo, hi = trial.spans.get("question", [1, shown_pos])
    span = [p for p in range(lo, min(hi, shown_pos)) if p != shown_pos]
    return span or [max(1, shown_pos - 3)]


if __name__ == "__main__":
    raise SystemExit(main())

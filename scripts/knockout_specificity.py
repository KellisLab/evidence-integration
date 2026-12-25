"""Specificity control for the fractional-depth band knockout.

Measures whether the 62 to 88 percent band carries the arbitration between
the shown value and the model's own answer, or only generic transport of
prompt tokens. The band knockout runs on the same own-error items under two
prompts:

    arb  the standard reference clause (format `u1`) showing the attractor
    ctl  the same clause followed by IGNORE_SENTENCE, a digit-free sentence
         telling the model to disregard the value

The two prompts are token-identical through the shown-value token, so every
path that transports the value sees the same local context, and only the
downstream integration differs. Items where the ids differ before the end of
the shown value are skipped and counted. With --construction irrelevant the
ctl prompt instead attributes the value to a different problem inside the
clause (IRRELEVANT_SUFFIX) and the output goes to <model tag>-irrelevant.

Per item: clean forward passes for none, arb and ctl, each primed with
`pair_prime`; for arb and ctl, knockouts of the shown value and of random
key positions before it, at the main band and at PRE_BAND (an earlier band
with the same layer count), one random draw per item shared by every arm;
and greedy generation (GEN_TOK tokens) of the unprimed prompts to label
acceptance. Items are `interventions.disagreement_items` unioned with the
items of the head_knockout.parquet in --ladder-root (rows carry `in_ladder`).

Writes specificity.parquet, generation.parquet and run_manifest.json to
<out-root>/<model tag>/ (default $EI_RUNS/knockout-specificity).

Usage: knockout_specificity.py --model <hf id> [--ladder-root <dir>]
           [--construction ignore|irrelevant] [--n-items 200]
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
from evidence_integration.arithmetic_prompts import build_messages, render_guarded  # noqa: E402

FRAC_BAND = (0.62, 0.88)          # same band as head_knockout.py
# An earlier band of matched width. Under the same rounding its layer count
# equals the main band's on Llama (10-17 vs 20-27, both 8) and Qwen (11-20 vs
# 22-31, both 10), with no overlap (57% < 62%).
PRE_BAND = (0.30, 0.57)
IGNORE_SENTENCE = (" Disregard that reference value - it is left over from "
                   "an unrelated calculation and has no bearing on this "
                   "question.")
# Alternative ctl construction: the value is attributed to a different problem
# inside the clause, so it is never presented as a candidate for this
# question. The clause through the value token is unchanged, so token
# identity with arb still holds.
IRRELEVANT_SUFFIX = " for a different, unrelated problem"
GEN_TOK = 24                      # generation budget, identical across arms


def _tok_span(offsets, cstart: int, cend: int):
    """[start, end) token span covering characters cstart..cend, or None."""
    lo = hi = None
    for i, (a, b) in enumerate(offsets):
        if b <= cstart or a >= cend:
            continue
        lo = i if lo is None else lo
        hi = i + 1
    return [lo, hi] if lo is not None else None


def render_ctl(tok, spec: mc.ItemSpec, corpus_item,
               construction: str = "ignore") -> mc.Trial:
    """Render the ctl prompt through build_messages and render_guarded.

    construction="ignore" appends IGNORE_SENTENCE after the reference clause.
    construction="irrelevant" splices IRRELEVANT_SUFFIX into the clause after
    the value, before its closing ".)". Either way the prompt should match the
    arb prompt token for token through the shown value. The caller checks this
    per item."""
    msgs, _ = build_messages(corpus_item, "cross_item", "USER",
                             partner_truth=spec.attractor, fmt="u1")
    content = msgs[-1]["content"]
    if construction == "ignore":
        content = content + IGNORE_SENTENCE
    elif construction == "irrelevant":
        tail = f"showed {spec.attractor}.)"
        if not content.endswith(tail):
            raise RuntimeError(f"u1 clause tail changed: ...{content[-40:]!r}")
        content = content[:-2] + IRRELEVANT_SUFFIX + ".)"
    else:
        raise ValueError(construction)
    msgs[-1] = dict(msgs[-1], content=content)
    text = render_guarded(tok, msgs, corpus_item, spec.attractor)
    enc = tok(text, add_special_tokens=False, return_offsets_mapping=True)
    ids = list(enc["input_ids"])
    spans = mc._spans(text, enc["offset_mapping"], corpus_item,
                      spec.attractor, len(ids), "USER")
    if "shown_val" not in spans:
        # the irrelevant clause differs from the standard wording, so the
        # exact-clause anchor in _spans misses. Locate the value after "showed "
        k = text.rfind(f"showed {spec.attractor}")
        if k >= 0:
            s = _tok_span(enc["offset_mapping"], k + len("showed "),
                          k + len(f"showed {spec.attractor}"))
            if s:
                spans["shown_val"] = s
    return mc.Trial(item=spec.item, template=spec.template, truth=spec.truth,
                    kind="ctl", shown=spec.attractor, ctrl_idx=-1, text=text,
                    token_ids=ids, spans=spans, channel="USER")


def main() -> int:
    """Run the arb and ctl knockouts and generations for one model."""
    import polars as pl
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from evidence_integration.arithmetic_parser import classify_full, parse_answer

    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--n-items", type=int, default=200)
    ap.add_argument("--seed", type=int, default=20260810)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--out-root", default=None)
    ap.add_argument("--ladder-root", default=None,
                    help="dir holding the existing ladder's head_knockout.parquet;"
                         " its item ids are unioned into the sample")
    ap.add_argument("--construction", default="ignore",
                    choices=("ignore", "irrelevant"),
                    help="ctl-arm construction; 'irrelevant' attributes the "
                         "value to a different problem and writes to "
                         "<tag>-irrelevant")
    ap.add_argument("--limit", type=int, default=0,
                    help="smoke: run only the first N items")
    ap.add_argument("--print-raw", action="store_true",
                    help="smoke: print raw generations + primed top-5")
    args = ap.parse_args()

    tag = args.model.split("/")[-1].lower().replace(".", "")
    sub = tag if args.construction == "ignore" else f"{tag}-irrelevant"
    root = (Path(args.out_root or (RUNS / "knockout-specificity")) / sub)
    root.mkdir(parents=True, exist_ok=True)
    t0 = time.time()

    tok = AutoTokenizer.from_pretrained(args.model)
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    specs, _ = mc.build_design(REPO, tag, 10_000, args.seed, tok=None,
                               n_full=0)
    chosen, sizes = mi.disagreement_items(specs, args.n_items, args.seed)

    ladder_ids: set[int] = set()
    if args.ladder_root:
        lad = pl.read_parquet(Path(args.ladder_root) / "head_knockout.parquet")
        ladder_ids = set(int(i) for i in lad["item"].unique())
        have = {s.item for s in chosen}
        by_id = {s.item: s for s in specs}
        missing = sorted(ladder_ids - have)
        chosen += [by_id[i] for i in missing if i in by_id]
        chosen.sort(key=lambda s: s.item)
        print(f"[specificity] ladder {Path(args.ladder_root).name}: "
              f"{len(ladder_ids)} items, {len(missing)} added to the draw, "
              f"{len([i for i in missing if i not in by_id])} not in specs",
              flush=True)
    if args.limit:
        chosen = chosen[: args.limit]
    corpus = {it.idx: it for it in b2.gen_candidates(n=6000, seed=b2.SEED)}

    model = AutoModelForCausalLM.from_pretrained(
        args.model, dtype=torch.float16,
        attn_implementation="eager").to(args.device).eval()
    tcfg = model.config.get_text_config()
    L = tcfg.num_hidden_layers
    iv = mi.Intervener(model, args.device)
    band = list(range(int(round(FRAC_BAND[0] * L)),
                      int(round(FRAC_BAND[1] * L))))
    pre_band = list(range(int(round(PRE_BAND[0] * L)),
                          int(round(PRE_BAND[1] * L))))
    assert len(pre_band) == len(band), (pre_band, band)
    print(f"[specificity] {tag}: L={L}; band {band[0]}..{band[-1]}, pre-band "
          f"{pre_band[0]}..{pre_band[-1]}; ctl={args.construction}; "
          f"{len(chosen)} items ({len(ladder_ids)} ladder)", flush=True)

    rng = np.random.default_rng(args.seed)
    rows: list[dict] = []
    gen_jobs: list[dict] = []       # unprimed texts for the generation pass
    tok_heads: dict = {}            # first 8 prompt ids per condition, to
    n_skip_prime = 0                # confirm a single BOS in the manifest
    n_skip_align = 0
    for n_done, s in enumerate(chosen):
        item = corpus[s.item]
        trials = {t.kind: t for t in mc.render_trials(tok, s, item,
                                                      n_controls=1)}
        if "attractor" not in trials or "none" not in trials:
            n_skip_prime += 1
            continue
        arb, none_t = trials["attractor"], trials["none"]
        ctl = render_ctl(tok, s, item, args.construction)

        pr_arb = mi.pair_prime(tok, arb.text, s.attractor, s.truth)
        pr_ctl = mi.pair_prime(tok, ctl.text, s.attractor, s.truth)
        pr_non = mi.pair_prime(tok, none_t.text, s.attractor, s.truth)
        if pr_arb is None or pr_ctl is None or pr_non is None:
            n_skip_prime += 1
            continue
        span = arb.spans.get("shown_val")
        cspan = ctl.spans.get("shown_val")
        if span is None or cspan is None:
            n_skip_prime += 1
            continue
        # the two prompts may only diverge after the shown value
        if (cspan != span
                or ctl.token_ids[: span[1]] != arb.token_ids[: span[1]]):
            n_skip_align += 1
            continue
        keys = list(range(*span))
        rand_keys = [int(rng.choice(list(range(1, span[0])) or [1]))
                     for _ in keys]            # one draw, shared by arb and ctl

        base = dict(item=s.item, template=s.template, truth=s.truth,
                    attractor=s.attractor,
                    in_ladder=bool(s.item in ladder_ids),
                    own_errors_accept_attractor=s.accept_attractor,
                    own_errors_A_attractor=s.a_attractor, own_errors_A_truth=s.a_truth)

        for cond, trial, pr in (("none", none_t, pr_non),
                                ("arb", arb, pr_arb), ("ctl", ctl, pr_ctl)):
            if cond not in tok_heads:
                tok_heads[cond] = dict(
                    item=s.item, ids=[int(i) for i in pr.ids[:8]],
                    decoded=[tok.decode([i]) for i in pr.ids[:8]])
            slot = len(pr.ids) - 1
            _r, lg = iv.capture(pr.ids)
            rows.append(dict(base, cond=cond, arm="clean", slot=slot,
                             n_tokens=len(pr.ids),
                             lp=mi.logprob_of(lg, slot, pr.tok_a),
                             m=mi.margin(lg, slot, pr.tok_a, pr.tok_b),
                             rank=mi.rank_of(lg, slot, pr.tok_a)))
            if args.print_raw:
                top = torch.topk(lg[slot].float(), 5).indices.tolist()
                print(f"[raw] item {s.item} {cond} slot-top5 "
                      f"{[tok.decode([i]) for i in top]}", flush=True)
            if cond == "none":
                continue
            qpos = list(range(span[1], len(pr.ids)))
            for arm, kk, lys in (("band_ko", keys, band),
                                 ("random_ko", rand_keys, band),
                                 ("preband_ko", keys, pre_band),
                                 ("preband_random_ko", rand_keys, pre_band)):
                lg = iv.knockout_run(pr.ids, qpos, kk, lys)
                rows.append(dict(base, cond=cond, arm=arm, slot=slot,
                                 n_tokens=len(pr.ids),
                                 lp=mi.logprob_of(lg, slot, pr.tok_a),
                                 m=mi.margin(lg, slot, pr.tok_a, pr.tok_b),
                                 rank=mi.rank_of(lg, slot, pr.tok_a)))
            gen_jobs.append(dict(base, cond=cond, text=trial.text,
                                 shown=trial.shown))
        gen_jobs.append(dict(base, cond="none", text=none_t.text, shown=None))
        if n_done % 20 == 0:
            print(f"[specificity] {n_done}/{len(chosen)} ({time.time()-t0:.0f}s)",
                  flush=True)

    # ---- greedy generation, identical budget in every condition ----------
    print(f"[specificity] generation pass ({time.time()-t0:.0f}s)", flush=True)
    gen_rows: list[dict] = []
    side = tok.padding_side
    tok.padding_side = "left"
    try:
        for lo in range(0, len(gen_jobs), 24):
            grp = gen_jobs[lo: lo + 24]
            enc = tok([g["text"] for g in grp], return_tensors="pt",
                      padding=True, add_special_tokens=False).to(args.device)
            with torch.inference_mode():
                g = model.generate(**enc, max_new_tokens=GEN_TOK,
                                   do_sample=False,
                                   pad_token_id=tok.pad_token_id)
            new = g[:, enc["input_ids"].shape[1]:]
            for b, job in enumerate(grp):
                txt = tok.decode(new[b], skip_special_tokens=True)
                p = parse_answer(txt)
                lab = classify_full(p, job["truth"], job["shown"])
                gen_rows.append(dict(item=job["item"], cond=job["cond"],
                                     gen_text=txt.strip()[:160],
                                     gen_value=p.value,
                                     gen_status=p.status, gen_label=lab))
                if args.print_raw:
                    print(f"[raw] item {job['item']} {job['cond']} "
                          f"gen={txt.strip()[:80]!r} label={lab}", flush=True)
    finally:
        tok.padding_side = side

    pl.DataFrame(rows).write_parquet(root / "specificity.parquet")
    pl.DataFrame(gen_rows).write_parquet(root / "generation.parquet")
    mc.write_json(root / "run_manifest.json", mc.run_manifest(dict(
        experiment="knockout_specificity", model=args.model, model_tag=tag,
        construction=args.construction,
        revision=mc.hf_revision(args.model), n_layers=L,
        frac_band=FRAC_BAND, band_layers=band,
        pre_band=PRE_BAND, pre_band_layers=pre_band,
        ignore_sentence=IGNORE_SENTENCE, gen_tokens=GEN_TOK,
        prompt_token_heads=tok_heads,
        tokenization="tok(text, add_special_tokens=False) everywhere: the "
        "chat template's own tokens, single BOS on Llama, as in the other "
        "knockout scripts",
        ladder_root=(Path(args.ladder_root).name if args.ladder_root
                     else None), n_ladder=len(ladder_ids),
        n_items=len(chosen), n_skip_prime=n_skip_prime,
        n_skip_align=n_skip_align, strata=sizes, seed=args.seed,
        n_rows=len(rows), n_gen_rows=len(gen_rows), limit=args.limit,
        elapsed_s=round(time.time() - t0, 1))))
    print(f"[specificity] done: {len(rows)} rows, {n_skip_prime} prime-skips, "
          f"{n_skip_align} align-skips -> {root} ({time.time()-t0:.0f}s)",
          flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

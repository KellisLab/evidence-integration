"""Single-head knockout sweep and a band-by-scope knockout battery.

Items are own-error items drawn by `interventions.disagreement_items` from a
sample that excludes the items the same function selects under
--exclude-seed and --exclude-n. The defaults exclude 120 items drawn under
the default seed of head_knockout.py, so the two scripts run on disjoint
items. Each prompt that shows
the model's attractor is primed with `pair_prime`, and each knockout blocks
attention to the shown-value tokens.

--sweep    Every (layer, head) knocked out alone, with queries at all
           positions after the shown value. Writes headsweep.parquet with the
           attractor log-probability and the attractor-minus-truth margin at
           the answer slot. The PEAKS layer ranges are recorded in the
           manifest for comparing head sets near the two transport peaks.
--battery  Twelve cells: three layer bands (0 to 19, 20 to 28, all layers) by
           two query scopes (the answer slot only, all downstream positions)
           by two key sets (the shown value, and the same number of random
           positions before it). The random keys are drawn once per item and
           shared by every cell, so each shown-value cell pairs with its
           random control item by item. Writes battery_fresh.parquet.

Both write run_manifest.json to <out-root>/<model tag>/ (default
$EI_RUNS/head-sweep).

Usage: head_sweep.py --model <hf id> [--sweep] [--battery] [--n-items 50]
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

BANDS = {"early_0_19": (0, 20), "band_20_28": (20, 29)}
PEAKS = {"peak_a": (14, 19), "peak_b": (20, 25)}


def main() -> int:
    """Run the head sweep and/or the battery for one model."""
    import polars as pl
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--n-items", type=int, default=50)
    ap.add_argument("--seed", type=int, default=20260812,
                    help="sampling seed; must differ from --exclude-seed")
    ap.add_argument("--exclude-seed", type=int, default=20260810,
                    help="items chosen under this seed are excluded")
    ap.add_argument("--exclude-n", type=int, default=120)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--out-root", default=None)
    ap.add_argument("--sweep", action="store_true", help="run the single-head sweep")
    ap.add_argument("--battery", action="store_true", help="run the band-by-scope battery")
    args = ap.parse_args()

    tag = args.model.split("/")[-1].lower().replace(".", "")
    root = (Path(args.out_root or (RUNS / "head-sweep")) / tag)
    root.mkdir(parents=True, exist_ok=True)
    t0 = time.time()

    tok = AutoTokenizer.from_pretrained(args.model)
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    specs, _ = mc.build_design(REPO, tag, 10_000, args.seed, tok=None,
                               n_full=0)
    # reconstruct the selection made under the exclude seed and remove those
    # items before drawing this sample
    used, _= mi.disagreement_items(specs, args.exclude_n, args.exclude_seed)
    used_ids = {s.item for s in used}
    fresh = [s for s in specs if s.item not in used_ids]
    chosen, sizes = mi.disagreement_items(fresh, args.n_items, args.seed)
    assert not ({s.item for s in chosen} & used_ids), "sample not disjoint"
    print(f"[head_sweep] {tag}: {len(chosen)} fresh items "
          f"({len(used_ids)} items of the excluded sample left out)", flush=True)

    corpus = {it.idx: it for it in b2.gen_candidates(n=6000, seed=b2.SEED)}
    model = AutoModelForCausalLM.from_pretrained(
        args.model, dtype=torch.float16,
        attn_implementation="eager").to(args.device).eval()
    # multimodal wrappers (Gemma-4) nest the text config and expose no
    # top-level num_hidden_layers; get_text_config() is the portable accessor
    cfg = model.config.get_text_config()
    L, H = cfg.num_hidden_layers, cfg.num_attention_heads
    iv = mi.Intervener(model, args.device)
    print(f"[head_sweep] L={L} H={H}", flush=True)

    rng = np.random.default_rng(args.seed)
    sweep_rows, batt_rows = [], []
    n_skip = 0
    for n_done, s in enumerate(chosen):
        item = corpus[s.item]
        trials = {t.kind: t for t in mc.render_trials(tok, s, item,
                                                      n_controls=1)}
        pr = mi.pair_prime(tok, trials["attractor"].text, s.attractor, s.truth)
        pn = mi.pair_prime(tok, trials["none"].text, s.attractor, s.truth)
        if pr is None or pn is None:
            n_skip += 1
            continue
        slot = len(pr.ids) - 1
        span = trials["attractor"].spans["shown_val"]
        keys = list(range(*span))
        qpos = list(range(span[1], len(pr.ids)))
        if not qpos:
            n_skip += 1
            continue
        _r, r_logits = iv.capture(pr.ids)
        _n, n_logits = iv.capture(pn.ids)
        base = dict(item=s.item, truth=s.truth, attractor=s.attractor,
                    own_errors_accept_attractor=s.accept_attractor,
                    lp_clean=mi.logprob_of(r_logits, slot, pr.tok_a),
                    lp_none=mi.logprob_of(n_logits, len(pn.ids) - 1, pr.tok_a),
                    m_clean=mi.margin(r_logits, slot, pr.tok_a, pr.tok_b))

        if args.sweep:
            for ly in range(L):
                for hd in range(H):
                    lg = iv.knockout_run(pr.ids, qpos, keys, [ly],
                                         heads=[hd], n_heads=H)
                    sweep_rows.append(dict(
                        base, layer=ly, head=hd,
                        lp_attr=mi.logprob_of(lg, slot, pr.tok_a),
                        m=mi.margin(lg, slot, pr.tok_a, pr.tok_b)))

        if args.battery:
            # the same item contributes both the shown-value and the random
            # cell, so the two can be compared as a paired difference
            qsets = {"slot_only": [slot], "all_downstream": qpos}
            rand_keys = [int(rng.choice(range(1, span[0]) or [1]))
                         for _ in keys]
            for bname, (lo, hi) in list(BANDS.items()) + [("all", (0, L))]:
                band = list(range(lo, min(hi, L)))
                for qname, qq in qsets.items():
                    for kname, kk in (("shown_value", keys),
                                      ("random_ctrl", rand_keys)):
                        lg = iv.knockout_run(pr.ids, qq, kk, band)
                        batt_rows.append(dict(
                            base, band=bname, queries=qname, keys=kname,
                            lp_attr=mi.logprob_of(lg, slot, pr.tok_a),
                            m=mi.margin(lg, slot, pr.tok_a, pr.tok_b)))
        if n_done % 5 == 0:
            print(f"[head_sweep] {n_done}/{len(chosen)} ({time.time()-t0:.0f}s)",
                  flush=True)

    if sweep_rows:
        pl.DataFrame(sweep_rows).write_parquet(root / "headsweep.parquet")
    if batt_rows:
        pl.DataFrame(batt_rows).write_parquet(root / "battery_fresh.parquet")
    mc.write_json(root / "run_manifest.json", mc.run_manifest(dict(
        experiment="head_sweep", model=args.model, model_tag=tag,
        revision=mc.hf_revision(args.model), n_layers=L, n_heads=H,
        n_items=len(chosen), n_skipped=n_skip, strata=sizes,
        seed=args.seed, exclude_seed=args.exclude_seed,
        excluded_items=len(used_ids), disjoint=True,
        peaks=PEAKS, bands=BANDS,
        n_sweep_rows=len(sweep_rows), n_battery_rows=len(batt_rows),
        elapsed_s=round(time.time() - t0, 1))))
    print(f"[head_sweep] done: {len(sweep_rows)} sweep + {len(batt_rows)} battery "
          f"rows, {n_skip} skipped -> {root} ({time.time()-t0:.0f}s)",
          flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

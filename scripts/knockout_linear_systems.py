"""Attention knockout of the candidate slot on linear-systems F2 eigenpair
items, in the layer band at 62-88% of depth.

For each selected F2 item and each shown rung (r1, r² in 1-9, and r3, r² in
50-289), per prompt:

  U prompt   build_messages_linear_systems(item, cand, "U", channel="USER",
             fmt="plain", style="terse", g_kind="eigenpair")
  G prompt   the same item's G task in the same style. The linear-systems
             trials have no U cell without a candidate, so G serves as the
             no-candidate comparison.
  readout    pair priming: prime with the token-level common prefix of the
             terse eigenpair answer for the shown candidate (v̂, λ̂) and for
             the truth comparator (t·v_j, λ_j), built from the candidate's
             own (j, t) covariates. Log-probability, rank and margin of the
             shown token against the truth token are read at the first
             token where the two answers diverge.
  knockout   keys are the candidate-slot tokens, queries every later
             position, layers the FRAC_BAND band. The control knocks out
             the same number of random keys before the slot.
  capture    residual-stream columns [L+1, D] at the readout position for
             U and G (rung r1 only).

The corpus is regenerated with linear_systems_tasks.gen_corpus(3024, SEED)
and its SHA-256 must match the corpus.json written by the corpus stage of
scripts/linear_systems_run.py. That file is read for its hash only.

Writes la_knockout.parquet, generation.parquet (greedy generations for the
first N_RAW_GEN items), slotresid shards and run_manifest.json to
<out-root>/<model tag>-la.

Usage: knockout_linear_systems.py --model <hf id> [--n-items 240]
       [--seed N] [--device cuda:0] [--out-root DIR] [--stored-corpus PATH]
       [--limit N] [--print-raw]
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parent.parent
RUNS = Path(os.environ.get("EI_RUNS", Path.home() / "evidence-integration-runs"))
sys.path.insert(0, str(REPO / "src"))

from evidence_integration import linear_systems_tasks as bl                    # noqa: E402
from evidence_integration import activation_capture as mc                 # noqa: E402
from evidence_integration import interventions as mi               # noqa: E402
from evidence_integration import linear_systems_prompts as rla                  # noqa: E402

FRAC_BAND = (0.62, 0.88)          # knockout layers, as fractions of depth
RUNGS = ("r1", "r3")              # shown-candidate rungs
GEN_TOK = 48                      # greedy generation length, same for U and G
N_RAW_GEN = 25                    # items per model with raw generations kept


def eigen_answer(vec, lam) -> str:
    """The terse F2 eigenpair answer, in the template of
    linear_systems_prompts._answer_spec with the slots filled."""
    ints = ", ".join(str(int(z)) for z in vec)
    return f"Eigenvector answer: [{ints}]\nEigenvalue answer: {int(lam)}"


def pair_prime_text(tok, text: str, ans_a: str, ans_b: str) -> mi.Prime | None:
    """interventions.pair_prime for answer strings instead of integers: prime
    with the token-level common prefix of text+ans_a and text+ans_b, read at
    the first divergent token. Returns None when appending an answer changes
    the prompt's tokenization or when one answer is a token prefix of the
    other."""
    base = tok(text, add_special_tokens=False)["input_ids"]
    ia = tok(text + ans_a, add_special_tokens=False)["input_ids"]
    ib = tok(text + ans_b, add_special_tokens=False)["input_ids"]
    if list(ia[: len(base)]) != list(base) or \
            list(ib[: len(base)]) != list(base):
        return None
    i = len(base)
    while i < len(ia) and i < len(ib) and ia[i] == ib[i]:
        i += 1
    if i >= len(ia) or i >= len(ib):
        return None                    # one answer is a prefix of the other
    return mi.Prime(ids=list(ia[:i]), tok_a=int(ia[i]), tok_b=int(ib[i]),
                    n_prime=i - len(base), n_shared_value=0,
                    n_prompt=len(base))


def tok_span(offsets, cstart: int, cend: int):
    """[first, last + 1) token indices overlapping characters [cstart, cend),
    or None."""
    lo = hi = None
    for i, (a, b) in enumerate(offsets):
        if b <= cstart or a >= cend:
            continue
        lo = i if lo is None else lo
        hi = i + 1
    return [lo, hi] if lo is not None else None


def verify_corpus(items, stored: Path) -> str:
    """SHA-256 of the regenerated corpus. Raises unless it equals the hash of
    the stored corpus file."""
    payload = json.dumps([it.to_dict() for it in items], sort_keys=True)
    got = hashlib.sha256(payload.encode()).hexdigest()
    want = hashlib.sha256(stored.read_bytes()).hexdigest()
    if got != want:
        raise RuntimeError(
            f"regenerated corpus hash {got} != stored corpus hash {want} "
            f"({stored.name}); the corpus does not match the stored one")
    return got


def select_f2(items, n: int, seed: int):
    """Stratified draw of n F2 items, proportional to cell size with at least
    2 per cell, under a fixed seed. Returns (items, cell sizes)."""
    f2 = [it for it in items if it.family == "F2"]
    buckets: dict[str, list] = {}
    for it in f2:
        buckets.setdefault(it.cell, []).append(it)
    order = sorted(buckets)
    total = len(f2)
    rng = np.random.default_rng(seed)
    quota = {k: max(2, int(round(n * len(buckets[k]) / total)))
             for k in order}
    chosen = []
    for k in order:
        pool = sorted(buckets[k], key=lambda it: it.idx)
        idx = rng.permutation(len(pool))[: quota[k]]
        chosen += [pool[i] for i in sorted(idx)]
    rng.shuffle(chosen)
    chosen = chosen[:n]
    chosen.sort(key=lambda it: it.idx)
    return chosen, {k: len(v) for k, v in buckets.items()}


def main() -> int:
    import polars as pl
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--n-items", type=int, default=240)
    ap.add_argument("--seed", type=int, default=20260813)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--out-root", default=None)
    ap.add_argument("--stored-corpus", default=str(
        RUNS / os.environ.get("EI_LINEAR_SYSTEMS_CAMPAIGN", "la1-campaign") / "corpus.json"))
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--print-raw", action="store_true")
    args = ap.parse_args()

    tag = args.model.split("/")[-1].lower().replace(".", "")
    root = (Path(args.out_root or (RUNS / "knockout-linear-systems")) / f"{tag}-la")
    root.mkdir(parents=True, exist_ok=True)
    t0 = time.time()

    items = bl.gen_corpus(3024, bl.SEED)
    chash = verify_corpus(items, Path(args.stored_corpus))
    chosen, cells = select_f2(items, args.n_items, args.seed)
    if args.limit:
        chosen = chosen[: args.limit]
    print(f"[knockout] corpus verified {chash[:12]}; F2 cells {cells}; "
          f"{len(chosen)} items", flush=True)

    tok = AutoTokenizer.from_pretrained(args.model)
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(
        args.model, dtype=torch.float16,
        attn_implementation="eager").to(args.device).eval()
    tcfg = model.config.get_text_config()
    L = tcfg.num_hidden_layers
    iv = mi.Intervener(model, args.device)
    band = list(range(int(round(FRAC_BAND[0] * L)),
                      int(round(FRAC_BAND[1] * L))))
    print(f"[knockout] {tag}: L={L}; band layers {band[0]}..{band[-1]}",
          flush=True)

    resid_w = mc.ShardWriter(root, "slotresid", per_shard=50)
    rng = np.random.default_rng(args.seed)
    rows: list[dict] = []
    gen_rows: list[dict] = []
    tok_heads: dict = {}            # first prompt token ids per condition,
                                    # recorded in the manifest
    n_skip = dict(prime=0, slot=0, same=0)
    row_id = 0
    for n_done, it in enumerate(chosen):
        by_rung = {c.rung: c for c in it.candidates}
        for rung in RUNGS:
            cand = by_rung.get(rung)
            if cand is None:
                n_skip["slot"] += 1
                continue
            extra = dict(cand.extra)
            j, t = int(extra["j"]), int(extra["t"])
            lam_true = int(it.eigen[j][0])
            tv = tuple(t * int(v) for v in it.eigen[j][1:])
            if (tuple(cand.vec), int(cand.lam)) == (tv, lam_true):
                n_skip["same"] += 1
                continue
            ans_shown = eigen_answer(cand.vec, cand.lam)
            ans_truth = eigen_answer(tv, lam_true)

            msgs_u, meta_u = rla.build_messages_linear_systems(
                it, cand, "U", channel="USER", fmt="plain", style="terse",
                vector_style="bracket", g_kind="eigenpair")
            text_u = str(rla.render_guarded_linear_systems(tok, msgs_u, it, meta_u))
            msgs_g, meta_g = rla.build_messages_linear_systems(
                it, None, "G", style="terse", g_kind="eigenpair")
            text_g = str(rla.render_guarded_linear_systems(tok, msgs_g, it, meta_g))

            pr_u = pair_prime_text(tok, text_u, ans_shown, ans_truth)
            pr_g = pair_prime_text(tok, text_g, ans_shown, ans_truth)
            if pr_u is None or pr_g is None:
                n_skip["prime"] += 1
                continue

            slot_str = rla.candidate_slot(it, cand, "bracket")
            cpos = text_u.rfind(slot_str)
            if cpos < 0:
                n_skip["slot"] += 1
                continue
            enc = tok(text_u, add_special_tokens=False,
                      return_offsets_mapping=True)
            span = tok_span(enc["offset_mapping"], cpos, cpos + len(slot_str))
            if span is None or span[0] < 2:
                n_skip["slot"] += 1
                continue
            keys = list(range(*span))
            rand_keys = [int(rng.choice(list(range(1, span[0]))))
                         for _ in keys]
            qpos = list(range(span[1], len(pr_u.ids)))

            for cond, pr in (("U", pr_u), ("G", pr_g)):
                if cond not in tok_heads:
                    tok_heads[cond] = dict(
                        item=it.idx, ids=[int(i) for i in pr.ids[:8]],
                        decoded=[tok.decode([i]) for i in pr.ids[:8]])
            # Matrix size is stored as msize because each row's margin uses
            # the key "m".
            base = dict(item=it.idx, cell=it.cell, msize=it.m, rung=rung,
                        rsq=int(cand.rung_value), j=j, t=t,
                        eta=int(extra["eta"]),
                        shown_lam=int(cand.lam), truth_lam=lam_true,
                        n_prime=pr_u.n_prime, slot_len=len(keys))

            slot_u = len(pr_u.ids) - 1
            resid_u, lg_u = iv.capture(pr_u.ids)
            slot_g = len(pr_g.ids) - 1
            resid_g, lg_g = iv.capture(pr_g.ids)
            rows.append(dict(base, cond="U", arm="clean", slot=slot_u,
                             n_tokens=len(pr_u.ids),
                             lp=mi.logprob_of(lg_u, slot_u, pr_u.tok_a),
                             m=mi.margin(lg_u, slot_u, pr_u.tok_a, pr_u.tok_b),
                             rank=mi.rank_of(lg_u, slot_u, pr_u.tok_a)))
            rows.append(dict(base, cond="G", arm="clean", slot=slot_g,
                             n_tokens=len(pr_g.ids),
                             lp=mi.logprob_of(lg_g, slot_g, pr_g.tok_a),
                             m=mi.margin(lg_g, slot_g, pr_g.tok_a, pr_g.tok_b),
                             rank=mi.rank_of(lg_g, slot_g, pr_g.tok_a)))
            if rung == "r1":
                resid_w.add(row_id,
                            u=resid_u[:, slot_u].to(torch.float16).cpu()
                            .numpy(),
                            g=resid_g[:, slot_g].to(torch.float16).cpu()
                            .numpy(),
                            item=np.int64(it.idx),
                            tok_a=np.int64(pr_u.tok_a),
                            tok_b=np.int64(pr_u.tok_b))
                row_id += 1
            del resid_u, resid_g
            if args.print_raw:
                top = torch.topk(lg_u[slot_u].float(), 5).indices.tolist()
                print(f"[raw] item {it.idx} {rung} U slot-top5 "
                      f"{[tok.decode([i]) for i in top]} | shown tok "
                      f"{tok.decode([pr_u.tok_a])!r} truth tok "
                      f"{tok.decode([pr_u.tok_b])!r}", flush=True)

            for arm, kk in (("band_ko", keys), ("random_ko", rand_keys)):
                lg = iv.knockout_run(pr_u.ids, qpos, kk, band)
                rows.append(dict(base, cond="U", arm=arm, slot=slot_u,
                                 n_tokens=len(pr_u.ids),
                                 lp=mi.logprob_of(lg, slot_u, pr_u.tok_a),
                                 m=mi.margin(lg, slot_u, pr_u.tok_a,
                                             pr_u.tok_b),
                                 rank=mi.rank_of(lg, slot_u, pr_u.tok_a)))

            if rung == "r1" and n_done < N_RAW_GEN:
                for cond, text in (("U", text_u), ("G", text_g)):
                    enc1 = tok(text, return_tensors="pt",
                               add_special_tokens=False).to(args.device)
                    with torch.inference_mode():
                        g = model.generate(**enc1, max_new_tokens=GEN_TOK,
                                           do_sample=False,
                                           pad_token_id=tok.pad_token_id)
                    txt = tok.decode(g[0, enc1["input_ids"].shape[1]:],
                                     skip_special_tokens=True)
                    gen_rows.append(dict(item=it.idx, cond=cond,
                                         gen_text=txt.strip()[:240]))
                    if args.print_raw:
                        print(f"[raw] item {it.idx} {cond} "
                              f"gen={txt.strip()[:120]!r}", flush=True)
        if n_done % 20 == 0:
            print(f"[knockout] {n_done}/{len(chosen)} ({time.time()-t0:.0f}s)",
                  flush=True)

    resid_w.flush()
    pl.DataFrame(rows).write_parquet(root / "la_knockout.parquet")
    pl.DataFrame(gen_rows).write_parquet(root / "generation.parquet")
    mc.write_json(root / "run_manifest.json", mc.run_manifest(dict(
        experiment="knockout_linear_systems", model=args.model, model_tag=tag,
        revision=mc.hf_revision(args.model), n_layers=L,
        frac_band=FRAC_BAND, band_layers=band, rungs=RUNGS,
        corpus_hash=chash,
        prompt_token_heads=tok_heads,
        tokenization="tok(text, add_special_tokens=False) everywhere: the "
        "chat template's own tokens, a single BOS on Llama",
        f2_cells=cells, n_items=len(chosen), n_skip=n_skip,
        gen_tokens=GEN_TOK, n_raw_generations=N_RAW_GEN, seed=args.seed,
        n_rows=len(rows), n_resid_rows=row_id, limit=args.limit,
        shards=resid_w.index,
        elapsed_s=round(time.time() - t0, 1))))
    print(f"[knockout] done: {len(rows)} rows, {row_id} resid rows, "
          f"skips {n_skip} -> {root} ({time.time()-t0:.0f}s)", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

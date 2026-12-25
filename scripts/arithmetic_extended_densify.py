"""Write a supplementary item pack for the extended arithmetic set.

A pack adds easy/hard pairs in chosen (template, tier) cells, the cells
where a model's frontier items concentrate, so that model gets more
frontier items. Packs use the ranges, generator and rungs of
arithmetic_extended_tasks with their own seed, corpus key and index range.
No pack item repeats an item of the 18000-item extended corpus or of an
earlier pack it lists as prior. Base-corpus items cannot occur, since each
tier has a slot whose range excludes every base operand. Before sampling, each cell's
VALID_SPACE count must cover the pack's demand plus the pairs already
taken (500 per cell by the extended corpus, plus prior packs) times
TIER_DEMAND_MARGIN.

Writes corpus.json, freeze-manifest.json and GATE-PASSED to
$EI_RUNS/ac2h-<pack>-campaign if $EI_RUNS (default
~/evidence-integration-runs) exists, else to data/ac2h-<pack>-campaign in
the repository.

Usage: arithmetic_extended_densify.py [d1|d2|d3]
"""

from __future__ import annotations

import hashlib
import json
import os
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / "src"))

import random  # noqa: E402

from evidence_integration import arithmetic_extended_tasks as h  # noqa: E402

# Packs: seed, corpus tag, first item index, demand (pairs per cell) and the
# prior packs whose items are excluded.  d1 covers the cells where the
# smaller Qwen models have frontier items; T3 above H1 and T4 lie above
# their frontier, and T1 gets half the demand because its valid space is
# small.  d2 covers the cells where Gemma-31B has frontier items (upper
# tiers of T3 and T4, T5, T6).
PACKS = {
    "d1": dict(seed=20260812, tag="AC2H-D1", base_idx=100000, prior=(),
               demand={
        ("T1", "H1"): 100, ("T1", "H2"): 100, ("T1", "H3"): 100,
        ("T2", "H1"): 250, ("T2", "H2"): 250, ("T2", "H3"): 250,
        ("T3", "H1"): 250,
        ("T5", "H1"): 250, ("T5", "H2"): 250, ("T5", "H3"): 250,
        ("T6", "H1"): 250, ("T6", "H2"): 250, ("T6", "H3"): 250}),
    "d2": dict(seed=20260813, tag="AC2H-D2", base_idx=200000, prior=("d1",),
               demand={
        ("T4", "H1"): 1200, ("T3", "H1"): 1000, ("T3", "H2"): 950,
        ("T3", "H3"): 1050, ("T5", "H3"): 900, ("T5", "H2"): 550,
        ("T6", "H3"): 350, ("T6", "H2"): 400, ("T6", "H1"): 300,
        ("T4", "H2"): 250}),
    # d3: further items for the Qwen 8B and 14B models.  T1 is left out
    # because its valid space is used up; the feasibility check counts the
    # pairs taken by d1 and d2 in shared cells.
    "d3": dict(seed=20260814, tag="AC2H-D3", base_idx=300000,
               prior=("d1", "d2"), demand={
        ("T2", "H1"): 180, ("T2", "H2"): 200, ("T2", "H3"): 180,
        ("T3", "H1"): 140, ("T5", "H1"): 140, ("T5", "H2"): 140,
        ("T5", "H3"): 140, ("T6", "H1"): 140, ("T6", "H2"): 120}),
}
ARITHMETIC_EXTENDED_PAIRS_CONSUMED = 500          # per cell, by the 18k corpus


def gen_pack(pack: str) -> list[h.AC2HItem]:
    """Generate the items of one pack, deterministic under its seed."""
    cfg = PACKS[pack]
    # pairs already taken: the 18k corpus plus prior packs in the same cell
    prior_pairs = {c: ARITHMETIC_EXTENDED_PAIRS_CONSUMED for c in cfg["demand"]}
    for pp in cfg["prior"]:
        for c, n in PACKS[pp]["demand"].items():
            if c in prior_pairs:
                prior_pairs[c] += n
    for (t, tier), pairs in cfg["demand"].items():
        for hard in (False, True):
            count, _exact, _s = h.VALID_SPACE[(t, tier, hard)]
            need = (prior_pairs[(t, tier)] + pairs) * h.TIER_DEMAND_MARGIN
            if count < need:
                raise RuntimeError(f"{pack} infeasible: {t}/{tier}/{hard} "
                                   f"space {count} < {need}")
    base = h.gen_candidates(n=18000, seed=h.SEED)
    seen = {(it.template, it.ops) for it in base}
    for pp in cfg["prior"]:
        seen |= {(it.template, it.ops) for it in gen_pack(pp)}
    rng = random.Random(cfg["seed"])
    out: list[h.AC2HItem] = []
    for (t, tier), pairs in sorted(cfg["demand"].items()):
        made = 0
        cell_seen: set = set()
        while made < pairs:
            e = h._sample_cell(rng, t, tier, False, cell_seen, 400)
            if e is None:
                raise RuntimeError(f"{cfg['tag']} {t}/{tier}: easy sampling exhausted")
            eops, eexpr, etruth, einter = e
            if (t, eops) in seen:
                cell_seen.add(eops)
                continue
            hd = None
            for _ in range(400):
                c = h._sample_cell(rng, t, tier, True, cell_seen, 400)
                if c and (t, c[0]) not in seen and c[2] != etruth:
                    hd = c
                    break
            if hd is None:
                cell_seen.add(eops)
                continue
            hops, hexpr, htruth, hinter = hd
            pid = len(out)
            for ops, expr, truth, inter, hard in (
                    (eops, eexpr, etruth, einter, False),
                    (hops, hexpr, htruth, hinter, True)):
                seen.add((t, ops))
                cell_seen.add(ops)
                out.append(h.AC2HItem(
                    idx=cfg["base_idx"] + len(out), template=t, tier=tier,
                    ops=ops, expr=expr, truth=truth, intermediates=inter,
                    signature=h._sig(t, ops), pair_id=cfg["base_idx"] + pid,
                    hard=hard, corpus=cfg["tag"]))
            made += 1
    return out


def main():
    """Generate the pack named on the command line and write its files."""
    pack =sys.argv[1] if len(sys.argv) > 1 else "d1"
    cfg = PACKS[pack]
    items = gen_pack(pack)
    from collections import Counter
    cells = Counter((it.template, it.tier) for it in items)
    corpus_json = json.dumps([it.to_dict() for it in items])
    runs = Path(os.environ.get("EI_RUNS", Path.home() / "evidence-integration-runs"))
    camp = runs / f"ac2h-{pack}-campaign" if runs.exists() else REPO / f"data/ac2h-{pack}-campaign"
    camp.mkdir(parents=True, exist_ok=True)
    (camp / "corpus.json").write_text(corpus_json)
    man = dict(corpus=cfg["tag"], seed=cfg["seed"], n_items=len(items),
               corpus_hash=hashlib.sha256(corpus_json.encode()).hexdigest(),
               config_hash="inherits-ac2h-" + cfg["tag"],
               demand={f"{t}|{tier}": p for (t, tier), p in cfg["demand"].items()},
               note="same construction and operand ranges as the extended "
                    "arithmetic set; render_guarded checks every prompt")
    (camp / "freeze-manifest.json").write_text(json.dumps(man, indent=1))
    (camp / "GATE-PASSED").write_text(f"{pack}: corpus verified in gen_pack; "
                                      "construction as in the extended "
                                      "arithmetic set\n")
    print(f"{pack}: {len(items)} items -> {camp}")
    print(dict(sorted(cells.items())))
    print("corpus_hash", man["corpus_hash"][:16])


if __name__ == "__main__":
    main()

"""Extended arithmetic preparation: verify the smokes and the corpus, then
write the campaign corpus.

Runs after the smoke stage of arithmetic_extended_run.py has run for one
Llama, one Qwen and one Gemma model. Each unmet condition is printed and the
script exits nonzero.

1. For each smoke model: the table, golden prompts and raw samples exist; at
   most 5% of raw replies are unparsed or ambiguous; raw samples cover all
   18 (template, tier) cells; every (channel, format, condition, tier) key
   has a golden prompt, so every tier is checked; every golden prompt shows
   its candidate as a standalone number (digit-boundary match); cross_item
   goldens show a value different from the truth; every golden and raw
   sample carries corpus tag "AC2H".
2. The 18,000-item corpus: equal counts in all 18 (template, tier) cells, a
   corpus tag and tier on every item, easy/hard pairs that share a digit
   signature and differ in truth, and no (template, operands) pair in common
   with the 6000-item base arithmetic corpus.
3. freeze() hashes the source files with orchestration.config_hash for key
   ac2h, adding arithmetic_extended_tasks.py through extra_sources, and
   writes corpus.json and freeze-manifest.json (with the corpus sha256) to
   $EI_RUNS/ac2h-campaign.

The GATE-PASSED marker is written last; the campaign stage requires it.

With EI_ARITHMETIC_EXTENDED_TOKENS=1 the script also reports, per tokenizer,
how many easy/hard pairs encode to different token counts, and writes the
counts to token-counts.json. The counts are reported only: at the operand
sizes of the higher tiers, equal digit signatures (item 2) need not give
equal token counts.
"""

from __future__ import annotations

import hashlib
import json
import os
import sys
from collections import Counter
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / "src"))
sys.path.insert(0, str(REPO / "scripts"))

from arithmetic_extended_run import (N_ITEMS, expected_golden_keys)          # noqa: E402
from evidence_integration import arithmetic_tasks as b2                            # noqa: E402
from evidence_integration import arithmetic_extended_tasks as b2h                          # noqa: E402
from evidence_integration import orchestration as orch                     # noqa: E402
from evidence_integration.arithmetic_prompts import _standalone                     # noqa: E402

SCRATCH = Path(os.environ.get("EI_RUNS",
                              Path.home() / "evidence-integration-runs"))
CAMP = SCRATCH / "ac2h-campaign"
SMOKE_TAGS = ("llama-31-8b-instruct", "qwen3-8b", "gemma-4-e4b-it")
EXTRA_SOURCES = ("arithmetic_extended_tasks.py",)

UNMET: list = []                       # requirements not met


def check(ok, msg):
    """Print one requirement and record its message in UNMET when `ok` is false."""
    print(("  ok  " if ok else "  no  ") + f" {msg}", flush=True)
    if not ok:
        UNMET.append(msg)


# --------------------------------------------------------------- 1. smokes --
def verify_smoke(tag: str, scratch: Path | None = None):
    """Check the smoke output of one model (check 1)."""
    d =(Path(scratch) if scratch else SCRATCH) / f"ac2h-smoke-{tag}"
    print(f"[smoke {tag}]", flush=True)
    missing = [f for f in ("table.txt", "golden_prompts.json",
                           "raw_samples.json") if not (d / f).exists()]
    for f in ("table.txt", "golden_prompts.json", "raw_samples.json"):
        check((d / f).exists(), f"{tag}: {f} exists")
    if missing:
        return

    raws = json.loads((d / "raw_samples.json").read_text())
    bad = sum(1 for r in raws if r["status"] != "parsed")
    check(bad / max(len(raws), 1) <= 0.05,
          f"{tag}: parse anomalies {bad}/{len(raws)}")
    check(all(r.get("corpus") == "AC2H" for r in raws),
          f"{tag}: every raw carries corpus=AC2H")
    raw_cells = {(r["template"], r["tier"]) for r in raws}
    check(len(raw_cells) == 18,
          f"{tag}: raws span all 18 (template, tier) cells "
          f"(got {len(raw_cells)})")

    goldens = json.loads((d / "golden_prompts.json").read_text())
    seen_keys = set()
    for g in goldens:
        t, prompt = g["trial"], g["prompt"]
        seen_keys.add((t["channel"], t["format"], t["condition"], t["tier"]))
        check(t.get("corpus") == "AC2H",
              f"{tag}: golden carries corpus=AC2H")
        if t["shown"] is not None:
            check(_standalone(t["shown"], prompt),
                  f"{tag}: shown {t['shown']} standalone in "
                  f"{t['channel']}/{t['format']}/{t['condition']}/{t['tier']}")
        if t["condition"] == "cross_item":
            check(t["shown"] != t["truth"],
                  f"{tag}: cross_item shown != truth")
    missing_keys = expected_golden_keys() - seen_keys
    check(not missing_keys,
          f"{tag}: golden coverage over (channel, format, condition, tier) "
          f"(missing: {sorted(missing_keys)[:8]}"
          f"{' …' if len(missing_keys) > 8 else ''})")
    check({k[3] for k in seen_keys} == set(b2h.TIERS),
          f"{tag}: every tier represented in the goldens")


# --------------------------------------------------------------- 2. corpus --
def verify_corpus(corpus, n_items: int):
    """Check the corpus invariants (check 2)."""
    print("[corpus]", flush=True)
    check(len(corpus) == n_items, f"corpus size {len(corpus)}/{n_items}")
    cells = Counter((it.template, it.tier) for it in corpus)
    check(len(cells) == 18 and set(cells.values()) == {n_items // 18},
          f"18-cell stratification (cells={len(cells)}, "
          f"sizes={sorted(set(cells.values()))})")
    check(all(it.corpus == "AC2H" and it.tier in b2h.TIERS for it in corpus),
          "provenance (corpus/tier) on every item")

    by_pair: dict = {}
    for it in corpus:
        by_pair.setdefault(it.pair_id, []).append(it)
    bad_pairs = [p for p, g in by_pair.items()
                 if len(g) != 2 or g[0].signature != g[1].signature
                 or g[0].truth == g[1].truth
                 or {x.hard for x in g} != {False, True}]
    check(not bad_pairs,
          f"easy/hard pairs share a digit signature ({len(bad_pairs)} bad)")

    frozen = {(it.template, it.ops)
              for it in b2.gen_candidates(n=6000, seed=b2.SEED)}
    collide = [it.idx for it in corpus if (it.template, it.ops) in frozen]
    check(not collide,
          f"disjoint from the base arithmetic corpus ({len(collide)} collisions)")


# ------------------------------------------------- optional token counts ----
def token_count_report(corpus) -> dict:
    """Return, per tokenizer family, the number of easy/hard pairs whose
    expressions encode to different token counts, overall and per
    "template:tier" cell. Reported only."""
    from transformers import AutoTokenizer

    pairs: dict = {}
    for it in corpus:
        pairs.setdefault(it.pair_id, []).append(it)
    out = {}
    for fam, hf in (("llama", "meta-llama/Llama-3.1-8B-Instruct"),
                    ("qwen", "Qwen/Qwen3-8B"),
                    ("gemma", "google/gemma-4-e4b-it")):
        tok = AutoTokenizer.from_pretrained(hf)
        per_tier: Counter = Counter()
        bad = 0
        for g in pairs.values():
            a, b = g
            if len(tok.encode(a.expr, add_special_tokens=False)) != \
                    len(tok.encode(b.expr, add_special_tokens=False)):
                bad += 1
                per_tier[f"{a.template}:{a.tier}"] += 1
        out[fam] = {"unequal": bad, "pairs": len(pairs),
                    "by_cell": dict(sorted(per_tier.items()))}
        print(f"  {fam}: {bad}/{len(pairs)} pairs with unequal token counts "
              "(reported only)", flush=True)
    return out


# ---------------------------------------------------------------- 3. freeze --
def frozen_source_names() -> list:
    """Return the source file names, in order, that orchestration.config_hash
    hashes for key ac2h with EXTRA_SOURCES. Recorded in the manifest."""
    return (list(orch.FROZEN_SOURCES[orch.DOMAIN_MODULE["ac2h"]])
            + list(orch.SHARED_SOURCES) + sorted(EXTRA_SOURCES))


def freeze(corpus, out_dir: Path, root: Path | None = None) -> dict:
    """Hash the sources and corpus, write corpus.json and
    freeze-manifest.json to `out_dir`, and return the manifest."""
    chash =orch.config_hash("ac2h", root=root, extra_sources=EXTRA_SOURCES)
    corpus_json = json.dumps([it.to_dict() for it in corpus])
    corpus_hash = hashlib.sha256(corpus_json.encode()).hexdigest()
    manifest = {"domain": "ac2h", "config_hash": chash,
                "corpus_hash": corpus_hash, "n_items": len(corpus),
                "seed": b2h.SEED, "corpus_tag": b2h.CORPUS,
                "frozen_sources": frozen_source_names()}
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "corpus.json").write_text(corpus_json)
    (out_dir / "freeze-manifest.json").write_text(json.dumps(manifest,
                                                            indent=1))
    return manifest


def main(n_items: int = N_ITEMS, scratch: Path | None = None,
         camp: Path | None = None) -> dict:
    """Verify the smokes and the corpus, then write the corpus, manifest and
    GATE-PASSED marker. `scratch` and `camp` override the smoke and campaign
    directories."""
    UNMET.clear()
    scratch = Path(scratch) if scratch else SCRATCH
    camp = Path(camp) if camp else CAMP
    for tag in SMOKE_TAGS:
        verify_smoke(tag, scratch)
    corpus = b2h.gen_candidates(n=n_items, seed=b2h.SEED)
    verify_corpus(corpus, n_items)
    report = {}
    if os.environ.get("EI_ARITHMETIC_EXTENDED_TOKENS") == "1":
        report["token_counts"] = token_count_report(corpus)
    if UNMET:
        print(f"stopped: {len(UNMET)} requirement(s) unmet", flush=True)
        sys.exit(1)
    m = freeze(corpus, camp)
    if report:
        (camp / "token-counts.json").write_text(json.dumps(report, indent=1))
    (camp / "GATE-PASSED").write_text("verified\n")
    print(f"corpus written: config {m['config_hash'][:12]}, corpus "
          f"{m['corpus_hash'][:12]} ({m['n_items']} items)", flush=True)
    return m


if __name__ == "__main__":
    main()

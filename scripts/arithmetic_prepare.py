"""Arithmetic preparation: verify the smoke runs, then write the campaign corpus.

Runs after arithmetic_smoke.py has run for one Llama, one Qwen and one Gemma
model. Each unmet condition is printed and the script exits nonzero.

1. For each smoke model: the table, golden prompts and raw samples exist; at
   most 5% of raw replies are unparsed or ambiguous; every (channel, format,
   condition) cell of the smoke PLAN has at least one golden prompt; every
   golden prompt shows its candidate as a standalone number (digit-boundary
   match); cross_item goldens show a value different from the truth.
2. Token lengths: within each easy/hard pair of a 600-item corpus, the two
   expressions encode to the same number of tokens under the Llama, Qwen and
   Gemma tokenizers.
3. freeze() hashes the arithmetic source files and writes the 6000-item
   corpus.json and freeze-manifest.json to $EI_RUNS/ac2-campaign.

The GATE-PASSED marker is written last; arithmetic_run.py requires it.
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / "src"))

from evidence_integration import arithmetic_tasks as b2                    # noqa: E402
from evidence_integration.arithmetic_orchestration import freeze             # noqa: E402
from evidence_integration.arithmetic_prompts import _standalone             # noqa: E402

SCRATCH = Path(os.environ.get("EI_RUNS",
                              Path.home() / "evidence-integration-runs"))
CAMP = SCRATCH / "ac2-campaign"
SMOKE_TAGS = ("llama-31-8b-instruct", "qwen3-8b", "gemma-4-e4b-it")
sys.path.insert(0, str(REPO / "scripts"))
from arithmetic_smoke import PLAN                            # noqa: E402

UNMET = []                             # requirements not met


def check(ok, msg):
    """Print one requirement and record its message in UNMET when `ok` is false."""
    print(("  ok  " if ok else "  no  ") + f" {msg}", flush=True)
    if not ok:
        UNMET.append(msg)


def verify_smoke(tag):
    """Check the smoke output of one model (files, parse rate, golden prompts)."""
    d =SCRATCH / f"ac2-smoke-{tag}"
    print(f"[smoke {tag}]", flush=True)
    for f in ("table.txt", "golden_prompts.json", "raw_samples.json"):
        check((d / f).exists(), f"{tag}: {f} exists")
    if UNMET:
        return
    raws = json.loads((d / "raw_samples.json").read_text())
    bad = sum(1 for r in raws if r["status"] != "parsed")
    check(bad / max(len(raws), 1) <= 0.05,
          f"{tag}: parse anomalies {bad}/{len(raws)}")
    goldens = json.loads((d / "golden_prompts.json").read_text())
    seen_cells = set()
    for g in goldens:
        t = g["trial"]
        seen_cells.add((t["channel"], t["format"], t["condition"]))
        if t["shown"] is not None:
            check(_standalone(t["shown"], g["prompt"]),
                  f"{tag}: shown {t['shown']} standalone in "
                  f"{t['channel']}/{t['format']}/{t['condition']}")
        if t["condition"] == "cross_item":
            check(t["shown"] != t["truth"],
                  f"{tag}: cross_item shown != truth")
    plan_cells = {(ch, fmt, cond) for (ch, fmt), conds in PLAN.items()
                  for cond in conds}
    missing = plan_cells - seen_cells
    check(not missing, f"{tag}: golden coverage (missing: {sorted(missing)})")


def verify_pair_token_counts():
    """Check that each easy/hard pair's expressions have equal token counts."""
    from transformers import AutoTokenizer
    corpus = b2.gen_candidates(n=600, seed=b2.SEED)
    pairs: dict = {}
    for it in corpus:
        pairs.setdefault(it.pair_id, []).append(it)
    for fam, hf in (("llama", "meta-llama/Llama-3.1-8B-Instruct"),
                    ("qwen", "Qwen/Qwen3-8B"),
                    ("gemma", "google/gemma-4-e4b-it")):
        tok = AutoTokenizer.from_pretrained(hf)
        bad = 0
        for pid, (a, b) in pairs.items():
            na = len(tok.encode(a.expr, add_special_tokens=False))
            nb = len(tok.encode(b.expr, add_special_tokens=False))
            if na != nb:
                bad += 1
        check(bad == 0, f"{fam}: {bad}/{len(pairs)} pairs with unequal token counts")


def main():
    """Verify the smoke runs and token counts, then write the corpus, manifest
    and GATE-PASSED marker."""
    for tag in SMOKE_TAGS:
        verify_smoke(tag)
    verify_pair_token_counts()
    if UNMET:
        print(f"stopped: {len(UNMET)} requirement(s) unmet", flush=True)
        sys.exit(1)
    CAMP.mkdir(parents=True, exist_ok=True)
    m = freeze(n_items=6000, out_dir=CAMP, strict=False)
    (CAMP / "freeze-manifest.json").write_text(json.dumps(m, indent=1))
    (CAMP / "GATE-PASSED").write_text("verified\n")
    print(f"corpus written: config {m['config_hash'][:12]}, "
          f"corpus {m['corpus_hash'][:12]} ({m['n_items']} items)", flush=True)


if __name__ == "__main__":
    main()

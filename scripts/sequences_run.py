#!/usr/bin/env python3
"""Molecular-sequence campaign (reading frames, reverse complement).

Supplies the sequence generators and prompt builders to heldout_runner.py,
which runs the stages. The files in `sources` are hashed into every
manifest.

  EI_MODEL=Qwen/Qwen3-8B EI_TENSOR_PARALLEL=1 python scripts/sequences_run.py <stage>
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts")]

from evidence_integration import sequences_tasks, sequences_prompts                        # noqa: E402
from heldout_runner import DomainConfig, main                        # noqa: E402

CFG = DomainConfig(
    module="bio3",
    corpus_tag="BIO3",
    gen_all_splits=sequences_tasks.gen_all_splits,
    gen_corpus=sequences_tasks.gen_corpus,
    build_messages=sequences_prompts.build_messages_sequences,
    render_guarded=sequences_prompts.render_guarded_sequences,
    domains=("bio3-orf", "bio3-rc"),
    work_domain="bio3-orf",
    tool_ids=tuple(sequences_prompts.TOOL_FORMATS),
    sources=("scripts/sequences_run.py",
             "scripts/heldout_runner.py", "src/evidence_integration/sequences_tasks.py",
             "src/evidence_integration/sequences_checks.py", "src/evidence_integration/sequences_prompts.py"),
)

if __name__ == "__main__":
    main(CFG)

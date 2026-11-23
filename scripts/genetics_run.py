#!/usr/bin/env python3
"""Genetics campaign (pedigree genotypes).

Supplies the genetics generator and prompt builders to heldout_runner.py,
which runs the stages. The files in `sources` are hashed into every
manifest.

  EI_MODEL=Qwen/Qwen3-8B EI_TENSOR_PARALLEL=1 python scripts/genetics_run.py <stage>
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts")]

from evidence_integration import genetics_tasks, genetics_prompts                          # noqa: E402
from heldout_runner import DomainConfig, main                        # noqa: E402

CFG = DomainConfig(
    module="gen1",
    corpus_tag="GEN1",
    gen_all_splits=genetics_tasks.gen_all_splits,
    gen_corpus=genetics_tasks.gen_corpus,
    build_messages=genetics_prompts.build_messages_genetics,
    render_guarded=genetics_prompts.render_guarded_genetics,
    domains=("gen1-ped",),
    work_domain="gen1-ped",
    tool_ids=tuple(genetics_prompts.TOOL_FORMATS),
    sources=("scripts/genetics_run.py",
             "scripts/heldout_runner.py", "src/evidence_integration/genetics_tasks.py",
             "src/evidence_integration/genetics_checks.py", "src/evidence_integration/genetics_prompts.py"),
)

if __name__ == "__main__":
    main(CFG)

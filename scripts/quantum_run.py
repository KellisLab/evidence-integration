#!/usr/bin/env python3
"""Quantum campaign (stabilizer-state search, second-order perturbation
theory).

Supplies the quantum generators and prompt builders to heldout_runner.py,
which runs the stages. The files in `sources` are hashed into every
manifest.

  EI_MODEL=Qwen/Qwen3-8B EI_TENSOR_PARALLEL=1 python scripts/quantum_run.py <stage>
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts")]

from evidence_integration import quantum_tasks, quantum_prompts                          # noqa: E402
from heldout_runner import DomainConfig, main                        # noqa: E402

CFG = DomainConfig(
    module="qm1",
    corpus_tag="QM1",
    gen_all_splits=quantum_tasks.gen_all_splits,
    gen_corpus=quantum_tasks.gen_corpus,
    build_messages=quantum_prompts.build_messages_quantum,
    render_guarded=quantum_prompts.render_guarded_quantum,
    domains=("qm1-stab", "qm1-pt"),
    work_domain="qm1-stab",
    tool_ids=tuple(quantum_prompts.TOOL_FORMATS),
    sources=("scripts/quantum_run.py",
             "scripts/heldout_runner.py", "src/evidence_integration/quantum_tasks.py",
             "src/evidence_integration/quantum_checks.py", "src/evidence_integration/quantum_prompts.py"),
)

if __name__ == "__main__":
    main(CFG)

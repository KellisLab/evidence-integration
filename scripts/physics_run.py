#!/usr/bin/env python3
"""Held-out physics campaign (circuits, thermal equilibrium, kinematics).

Supplies the physics generators and prompt builders to heldout_runner.py,
which runs the stages. The files in `sources` are hashed into every
manifest, so the hash covers everything that shapes a prompt or a corpus.

  EI_MODEL=Qwen/Qwen3-8B EI_TENSOR_PARALLEL=1 python scripts/physics_run.py <stage>
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts")]

from evidence_integration import physics_tasks, physics_prompts                      # noqa: E402
from heldout_runner import DomainConfig, main                        # noqa: E402

CFG = DomainConfig(
    module="phys2",
    corpus_tag="PHYS2",
    gen_all_splits=physics_tasks.gen_all_splits,
    gen_corpus=physics_tasks.gen_corpus,
    build_messages=physics_prompts.build_messages_physics,
    render_guarded=physics_prompts.render_guarded_physics,
    domains=("phys2-cir", "phys2-cal", "phys2-kin"),
    work_domain="phys2-cir",
    tool_ids=tuple(physics_prompts.TOOL_FORMATS),
    sources=("scripts/physics_run.py",
             "scripts/heldout_runner.py", "src/evidence_integration/physics_tasks.py",
             "src/evidence_integration/physics_checks.py", "src/evidence_integration/physics_prompts.py"),
)

if __name__ == "__main__":
    main(CFG)

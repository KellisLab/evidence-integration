"""Command line for the scalar physics experiment (domain key `phys1`).

All logic lives in evidence_integration.science_runner, which is one of the
files hashed into the phys1 config hash; this file only dispatches a stage.

Usage: physics_scalar_run.py STAGE
STAGE is one of corpus, smoke, gate, calibrate, finish, sweepc, score,
support_score, sweepu, campaign, full.

Environment: EI_MODEL is the Hugging Face model id, EI_TENSOR_PARALLEL the
number of GPUs the model is split across, EI_RUNS the output directory,
EI_PHYSICS_SPLIT the corpus split (the small or the main split of
science_common.SPLITS; use trials run on the main split),
EI_PHYSICS_CAMPAIGN the campaign directory name (default science-<split>).
"""

from __future__ import annotations

import sys
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / "src"))
sys.path.insert(0, str(REPO / "scripts"))

from evidence_integration.science_runner import main  # noqa: E402

if __name__ == "__main__":
    main("phys1", sys.argv[1:])

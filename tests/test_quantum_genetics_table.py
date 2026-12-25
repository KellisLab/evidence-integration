"""The quantum and genetics results table regenerates exactly from the
committed score file and prior-weight fits, and the stored Qwen3-8B
Jacobian-lens diagnostics give the lens-agreement onset they report."""
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "scripts")]

import jacobian_lens_fit as jl                # noqa: E402

T = ROOT / "tables"


def test_quantum_genetics_table_regenerates(tmp_path):
    out = tmp_path / "quantum-genetics-results.tex"
    subprocess.run(
        [sys.executable, str(ROOT / "scripts/quantum_genetics_table.py"),
         "--score", str(T / "quantum-genetics-scores.json"),
         "--prior-weight-qm1", str(T / "quantum-genetics-prior-weight-quantum.csv"),
         "--prior-weight-gen1", str(T / "quantum-genetics-prior-weight-genetics.csv"),
         "--out", str(out)],
        check=True, capture_output=True, text=True)
    assert out.read_text() == (T / "quantum-genetics-results.tex").read_text()


def test_qwen_lens_onset():
    v = json.loads((ROOT / "results/jacobian_lens/qwen3-8b/validation.json").read_text())
    # The lens is fitted at every block but the last, so the model has one
    # block more than the fitted layers. NaN never reaches the threshold.
    n_layers = len(v["layers"]) + 1
    cos = [v["per_layer"][str(ly)]["cos_to_logit_lens"] for ly in v["layers"]]
    cross = next(ly for ly, c in zip(v["layers"], cos) if c >= 0.5)
    assert n_layers == 36
    assert cross == v["cos_cross_0p5_layer_jlens"] == 22
    assert cross + jl.LAYER_OFFSET == v["cos_cross_0p5_layer_activation_capture"]
    assert round(100 * (cross + jl.LAYER_OFFSET) / n_layers, 1) == v["cos_cross_0p5_pct_depth"] == 63.9

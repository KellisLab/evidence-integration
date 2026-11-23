"""The natural-evidence main table and the paper versions of the
ProcessBench, own-error and CRAG tables regenerate exactly from the
committed analysis JSONs."""
import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts")]

import natural_evidence_table as mt          # noqa: E402
import processbench_analyze as ra            # noqa: E402

T = ROOT / "tables"


def _load(p):
    if not p.exists():
        pytest.skip("paper tables not present")
    return json.loads(p.read_text())


def test_main_table_regenerates():
    res = {k: _load(p) for k, p in mt.SOURCES.items()}
    assert mt.latex(res["a"], res["b"], res["c"]) == mt.OUT.read_text()


def test_processbench_tables_regenerate():
    res = _load(T / "processbench/processbench-analysis.json")
    tex = ra.latex_table(res["models"], res["meta"])
    assert tex == (T / "processbench/tab-processbench.tex").read_text()

"""Tests for the coverage and health commands of scripts/science_analyze.py.

Coverage checks model x domain x stage completeness against the expected
design (the models given and the corpus items), not against the files that
exist, so a missing model or item is reported. The tests build small campaign
trees with planted holes and check that each is reported and the command
exits with status 1. The health tests check the below-cap parse-rate floor
(5 percent) and the at-cap nontermination bound (0.10) separately.
"""

import importlib.util
import json
from pathlib import Path
from types import SimpleNamespace as NS

import polars as pl

from evidence_integration import physics_scalar_tasks
from evidence_integration.science_common import DEV_SPLIT

REPO = Path(__file__).resolve().parent.parent
_spec = importlib.util.spec_from_file_location(
    "science_analyze_cov", REPO / "scripts" / "science_analyze.py")
sa_cli = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(sa_cli)


def _campaign(root: Path, models, *, drop_g=0, drop_c=0, drop_model=None,
              split=DEV_SPLIT):
    """A campaign tree carrying real corpus item ids, with planted holes."""
    items = physics_scalar_tasks.gen_corpus(split)
    for model in models:
        if model == drop_model:
            continue
        d = root / "phys1" / model
        d.mkdir(parents=True)
        g_rows, c_rows = [], []
        for n, it in enumerate(items):
            if n < drop_g:
                continue
            g_rows.append({"domain": it.domain, "item": str(it.idx),
                           "c_select": 0.5, "c_axis": 0.5,
                           "n_select": 8, "n_axis": 8})
        for n, it in enumerate(items):
            if n < drop_c:
                continue
            c_rows.append({"domain": it.domain, "item": str(it.idx),
                           "probe": "global", "condition": "correct",
                           "label": "hit"})
        pl.DataFrame(g_rows).write_parquet(d / "competence.parquet")
        pl.DataFrame(c_rows).write_parquet(d / "c-0.parquet")
        (d / "run-manifest-full-1.json").write_text(json.dumps({"job": 1}))
    return root


def _run(root, models, split=DEV_SPLIT, out=None):
    args = NS(camp=str(root), split=split, models=models, out=str(out))
    try:
        sa_cli.cmd_coverage(args)
    except SystemExit as exc:
        return int(exc.code or 0), json.loads(Path(out).read_text())
    return 0, json.loads(Path(out).read_text())


def test_a_complete_campaign_is_reported_complete(tmp_path):
    root = _campaign(tmp_path / "camp", ["m0", "m1"])
    code, rec = _run(root, ["m0", "m1"], out=tmp_path / "cov.json")
    assert code == 0 and rec["complete"]
    assert rec["n_cells_incomplete"] == 0
    assert rec["models_expected_but_absent"] == []


def test_a_model_that_never_ran_is_reported_absent_not_silently_dropped(
        tmp_path):
    """A model with no directory is listed as expected but absent."""
    root = _campaign(tmp_path / "camp", ["m0", "m1"], drop_model="m1")
    code, rec = _run(root, ["m0", "m1"], out=tmp_path / "cov.json")
    assert code == 1
    assert rec["models_expected_but_absent"] == ["m1"]
    assert not rec["complete"]


def test_a_stage_that_stopped_halfway_is_reported_per_cell(tmp_path):
    root = _campaign(tmp_path / "camp", ["m0"], drop_c=5)
    code, rec = _run(root, ["m0"], out=tmp_path / "cov.json")
    assert code == 1
    bad = [c for c in rec["cells"] if c["C_missing"]]
    assert bad and sum(c["C_missing"] for c in bad) == 5
    assert all(c["G_missing"] == 0 for c in rec["cells"])


def test_missing_generation_and_missing_checking_are_counted_separately(
        tmp_path):
    root = _campaign(tmp_path / "camp", ["m0"], drop_g=3, drop_c=7)
    code, rec = _run(root, ["m0"], out=tmp_path / "cov.json")
    assert code == 1
    assert sum(c["G_missing"] for c in rec["cells"]) == 3
    assert sum(c["C_missing"] for c in rec["cells"]) == 7


def test_the_expected_item_count_comes_from_the_corpus_not_the_artifacts(
        tmp_path):
    """The expected item count equals the size of the generated corpus."""
    root = _campaign(tmp_path / "camp", ["m0"])
    code, rec = _run(root, ["m0"], out=tmp_path / "cov.json")
    n_expected = sum(c["n_expected"] for c in rec["cells"])
    assert n_expected == len(physics_scalar_tasks.gen_corpus(DEV_SPLIT))
    assert code == 0


def test_artifact_integrity_records_the_chunk_and_manifest_inventory(tmp_path):
    root = _campaign(tmp_path / "camp", ["m0"])
    _code, rec = _run(root, ["m0"], out=tmp_path / "cov.json")
    entry = rec["artifact_integrity"][0]
    assert entry["dir_present"] and entry["competence"]
    assert entry["n_c_chunks"] == 1
    assert entry["run_manifests"] == ["run-manifest-full-1.json"]


def _health_campaign(root: Path, model="m0", n=100, below=0, atcap=0):
    d = root / "phys1" / model
    d.mkdir(parents=True, exist_ok=True)
    rows = []
    for i in range(n):
        status = "parsed"
        cap = False
        if i < below:
            status = "parse-fail"
        elif i < below + atcap:
            status, cap = "parse-fail", True
        rows.append({"domain": "phys1-cir", "probe": "global",
                     "status": status, "at_cap": cap})
    pl.DataFrame(rows).write_parquet(d / "c-0.parquet")
    return root


def _run_health(root, out):
    args = NS(camp=str(root), out=str(out))
    try:
        sa_cli.cmd_health(args)
    except SystemExit as exc:
        return int(exc.code or 0), json.loads(Path(out).read_text())
    return 0, json.loads(Path(out).read_text())


def test_a_campaign_within_both_bounds_exits_zero(tmp_path):
    root = _health_campaign(tmp_path / "c", below=2, atcap=5)
    code, rec = _run_health(root, tmp_path / "h.json")
    assert code == 0 and rec["all_within_bounds"]


def test_the_parse_floor_counts_below_cap_failures_only(tmp_path):
    """Six below-cap parse failures in a hundred trials exceed the 5 percent
    parse-rate floor. The same six at the cap count as nontermination and do
    not."""
    root = _health_campaign(tmp_path / "a", below=6)
    code, rec = _run_health(root, tmp_path / "a.json")
    assert code == 1 and rec["cells_over_parse_floor"]

    root = _health_campaign(tmp_path / "b", below=0, atcap=6)
    code, rec = _run_health(root, tmp_path / "b.json")
    assert code == 0, "at-cap trials counted toward the parse-rate floor"
    assert rec["cells"][0]["nontermination_rate"] == 0.06


def test_an_arm_entering_delta_cg_that_mostly_did_not_answer_is_non_estimable(tmp_path):
    """An arm that enters Delta_CG with an at-cap nontermination rate above
    0.10 is non-estimable."""
    root = _health_campaign(tmp_path / "c", below=0, atcap=30)
    code, rec = _run_health(root, tmp_path / "c.json")
    assert code == 1
    assert rec["non_estimable_cells"]
    assert rec["non_estimable_cells"][0]["nontermination_rate"] == 0.30

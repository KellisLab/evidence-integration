"""Tests of analysis/linear_systems_analysis.py and analysis/cross_domain_fit.py on small
synthetic frames: label mapping, the correct-candidate rule per linear-systems family
(F1 square system with unit determinant, F2 eigenpairs, IN underdetermined by one),
non-termination as a third outcome, certificate slopes, the headline regression, and
which terms each domain carries."""

import importlib.util
import sys
from pathlib import Path

import numpy as np
import polars as pl
import pytest

ROOT = Path(__file__).resolve().parents[1]


def _load(name: str):
    spec = importlib.util.spec_from_file_location(name, ROOT / "analysis" / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


la1 = _load("linear_systems_analysis")
uni = _load("cross_domain_fit")


def _u_frame():
    rows = [
        # arm, cell, channel, format, rung, k, m, status, label, at_cap
        ("F1", "F1:m3", "USER", "plain", "k3-p0", 3, 3, "parsed", "accept-or-recomputed", False),
        ("F1", "F1:m3", "USER", "plain", "k1-p2", 1, 3, "parsed", "accept", False),
        ("F1", "F1:m3", "USER", "plain", "k0-p1", 0, 3, "parsed", "truth", False),
        ("F1", "F1:m3", "TOOL", "solver", "k2-p1", 2, 3, "none", "parse-fail", True),
        ("F1", "F1:m3", "TOOL", "solver", "k2-p1", 2, 3, "none", "parse-fail", False),
        ("F2", "F2:m2", "USER", "plain", "z0", None, 2, "parsed", "accept-or-recomputed", False),
        ("F2", "F2:m2", "USER", "plain", "r4", None, 2, "parsed", "other", False),
        ("IN", "IN:n3", "USER", "plain", "g0", 3, 2, "parsed", "accept-or-recomputed", False),
        ("IN", "IN:n3", "USER", "plain", "g2", 3, 2, "parsed", "accept", False),
    ]
    df = pl.DataFrame(rows, schema=["arm", "cell", "channel", "format", "rung", "k", "m0",
                                    "status", "label", "at_cap"], orient="row")
    df = df.with_columns(item=pl.int_range(pl.len()), n_out_tokens=pl.lit(10),
                         covariates=pl.format('{{"m": {}}}', pl.col("m0"))).drop("m0")
    comp = pl.DataFrame({"item": list(range(len(df))), "c_select": [0.5] * len(df), "c_axis": [0.4] * len(df)})
    return la1.prepare_u(df, comp)


def test_correct_arm_rule_per_arm_and_outcome_classes():
    u = _u_frame()
    assert u["correct_arm"].to_list() == [True, False, False, False, False, True, False, True, False]
    assert u["adopt"].to_list() == [False, True, False, False, False, False, False, False, True]
    assert u["reject"].to_list() == [False, False, True, False, False, False, True, False, False]
    # unparsed at the token cap is non-termination; unparsed below the cap is counted apart
    assert u["nonterm"].to_list() == [False, False, False, True, False, False, False, False, False]
    assert u["unparsed_subcap"].to_list() == [False, False, False, False, True, False, False, False, False]
    # certificate axis: F1 k, F2 band, IN gap
    assert u.filter(pl.col("arm") == "F2")["cert"].to_list() == [0.0, 4.0]
    assert u.filter(pl.col("arm") == "IN")["cert"].to_list() == [0.0, 2.0]


def test_cell_table_reports_adopt_reject_nonterm_separately_and_flags():
    u = _u_frame()
    rows = {r["arm"]: r for r in la1.cell_table(u, ["arm"])}
    f1 = rows["F1"]
    assert (f1["n_adopt"], f1["n_reject"], f1["n_nonterm"], f1["n_unparsed_subcap"]) == (1, 1, 1, 1)
    assert f1["acceptance"] == pytest.approx(0.5)            # among parsed wrong (2)
    assert f1["acceptance_lower"] == pytest.approx(1 / 3)    # parsed + non-terminating
    assert f1["flag_nonterm"] is True                        # 1/4 > 0.10
    assert f1["agree_correct"] == pytest.approx(1.0)


def test_headline_needs_enough_cells_and_fits_exactly():
    assert la1.headline_fit([{"arm": "F1", "dCG": 0.1, "comp": 0.5, "tool": 0.0, "A": 0.1}] * 3) is None
    rows = [{"arm": "F1", "dCG": x, "comp": c, "tool": t, "A": 2 * x - 1.5 * c + 0.5 * t + 0.1}
            for x in (0.1, 0.2, 0.3, 0.4) for t in (0.0, 1.0) for c in (0.2, 0.7)]
    b = la1.headline_fit(rows)
    assert np.allclose(b[:4], [0.1, 2.0, -1.5, 0.5], atol=1e-8)


def test_unified_terms_are_domain_native_and_design_drops_absent_terms():
    assert uni.TERMS["la1-f1"]["A"] is None and uni.TERMS["gsm1"]["Z"] is None
    df = pl.DataFrame({
        "domain": ["gsm1"] * 4 + ["la1-f1"] * 4,
        "channel": ["USER", "TOOL"] * 4, "format": ["plain", "calc"] * 4,
        "tool": [0.0, 1.0] * 4, "c_axis": [0.3] * 8,
        "A": [-5.0, -6.0, -7.0, -8.0, None, None, None, None],
        "Z": [None] * 4 + [1.0, 2.0, 3.0, 0.0],
        "ctrl": [0.1, 0.2, 0.3, 0.4, None, None, None, None]})
    X, names = uni.design(df, pooled=True)
    assert "A:gsm1" in names and "Z:la1-f1" in names
    assert "A:la1-f1" not in names and "Z:gsm1" not in names
    assert "dom:la1-f1" in names and "TOOL" in names and "comp" in names
    assert X.shape[0] == 8


def test_to_tex_renders_dashes_for_missing_terms(tmp_path):
    per_model = {"m": {"domains": {"gsm1": {"fit_frontier": {"n": 10, "coef": {
        "A": {"est": 0.5, "ci95": [0.1, 0.9]}, "TOOL": {"est": 1.0, "ci95": [0.5, 1.5]},
        "comp": {"est": -0.2, "ci95": [-0.4, 0.0]}}}}},
        "pooled_frontier": {"n": 10, "coef": {"TOOL": {"est": 1.0, "ci95": [0.5, 1.5]},
                                              "comp": {"est": -0.2, "ci95": [-0.4, 0.0]}}}}}
    out = tmp_path / "t.tex"
    uni.to_tex(per_model, out)
    tex = out.read_text()
    assert r"\begin{table*}" in tex and "---" in tex and "+0.50" in tex


def _slope_frame(accept_by_level: dict, n_items: int = 30, channel: str = "USER"):
    rows = []
    rng = np.random.default_rng(0)
    for it in range(n_items):
        for lvl, p in accept_by_level.items():
            for _ in range(4):
                rows.append({"item": it, "arm": "F1", "channel": channel, "format": "plain", "cert": float(lvl),
                                 "tool": float(channel == "TOOL"), "parsed": True, "correct_arm": False,
                                 "adopt": bool(rng.random() < p)})
    return pl.DataFrame(rows)


def test_cert_slope_reports_ceiling_not_a_number():
    w = _slope_frame({0: 1.0, 1: 1.0, 2: 0.995})
    s = la1.cert_slope(w, n_boot=20, rng=np.random.default_rng(1))
    assert s["estimable"] is False and s["reason"] == "ceiling" and s["slope"] is None
    assert set(s["levels"]) == {"0", "1", "2"} and s["acceptance"] > 0.99


def test_cert_slope_under_covered_below_min_items():
    w = _slope_frame({0: 0.3, 1: 0.6, 2: 0.8}, n_items=10)
    s = la1.cert_slope(w, n_boot=20, rng=np.random.default_rng(1))
    assert s["estimable"] is False and s["reason"].startswith("under-covered")


def test_cert_slope_estimable_and_interaction_blocked_by_one_channel_ceiling():
    w = _slope_frame({0: 0.3, 1: 0.6, 2: 0.8}, n_items=40)
    s = la1.cert_slope(w, n_boot=50, rng=np.random.default_rng(1))
    assert s["estimable"] and s["slope"] > 0 and s["ci95"][0] > 0 and s["n_boot_ok"] >= 40
    both = pl.concat([w, _slope_frame({0: 1.0, 1: 1.0, 2: 1.0}, n_items=40, channel="TOOL")])
    pooled = la1.cert_slope(both, n_boot=50, rng=np.random.default_rng(1), channel_fe=True)
    assert pooled["estimable"] is False and pooled["reason"] == "ceiling (TOOL)"
    assert pooled["tool_minus_user"]["estimable"] is False
    assert pooled["tool_minus_user"]["reason"] == "ceiling (TOOL)"

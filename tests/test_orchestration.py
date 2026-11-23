"""Tests of the generation, checking and use orchestration across domains:
the trial adapters, the coverage report, the TOST arm rule and the
classification file, the anomaly screen, and the config hash and manifest
written by freeze().

The adapter tests run each domain's own generator at small n rather than
fixtures, so they check the trials the generators actually build.
"""

import json
import shutil
from pathlib import Path

import numpy as np
import pytest

from evidence_integration import arithmetic_tasks, word_problems_tasks, linear_systems_tasks
from evidence_integration import sequences_tasks, physics_scalar_tasks, physics_tasks, constraints_tasks
from evidence_integration import genetics_tasks, quantum_tasks
from evidence_integration import orchestration as o
from evidence_integration import trial_schema as s
from evidence_integration.arithmetic_competence import Competence

FIXTURE = Path(__file__).parent / "fixtures" / "gsm1_sample.jsonl"
SRC = Path(__file__).resolve().parents[1] / "src/evidence_integration"


# --------------------------------------------------------------------------
# corpora (module-scope: every generator below builds in well under a second)
# --------------------------------------------------------------------------
LA1 = linear_systems_tasks.gen_corpus(n=36)
LINEAR_SYSTEMS_BY_FAMILY = {f: [i for i in LA1 if i.family == f][:1] for f in ("F1", "F2", "IN")}
SAT1 = constraints_tasks.gen_corpus(n_instances=2, n_vars_rungs=(8,), ratio_rungs=(4.0,))
GSM1 = [i for i in word_problems_tasks.load_items(FIXTURE).items if i.trace_eligible][:2]
AC2 = arithmetic_tasks.gen_candidates(n=60, seed=arithmetic_tasks.SEED)

PHYSICS_SCALAR = {d: physics_scalar_tasks.gen_family(d, "dev", n_per_cell=2)[:2]
                  for d in s.FAMILY_ROLE}
# Held-out science domains: gen_corpus (not gen_family) because the
# cross-item candidate is attached at corpus level.
_PHYSICS_CAL = physics_tasks.gen_corpus("calibration")
_SEQUENCES_CAL = sequences_tasks.gen_corpus("calibration")
PHYS2 = {d: [it for it in _PHYSICS_CAL if it.domain == d][:2]
         for d in ("phys2-cir", "phys2-cal", "phys2-kin")}
BIO3 = {d: [it for it in _SEQUENCES_CAL if it.domain == d][:2]
        for d in ("bio3-orf", "bio3-rc")}
_QUANTUM_CAL = quantum_tasks.gen_corpus("calibration")
_GENETICS_CAL = genetics_tasks.gen_corpus("calibration")
QM1 = {d: [it for it in _QUANTUM_CAL if it.domain == d][:2]
       for d in ("qm1-stab", "qm1-pt")}
GEN1 = {"gen1-ped": _GENETICS_CAL[:2]}


CORPORA = {
    "la1-f1": LINEAR_SYSTEMS_BY_FAMILY["F1"], "la1-f2": LINEAR_SYSTEMS_BY_FAMILY["F2"],
    "la1-in": LINEAR_SYSTEMS_BY_FAMILY["IN"], "sat1": SAT1, "gsm1": GSM1,
    "ac2": AC2, "ac2h": AC2, **PHYSICS_SCALAR, **PHYS2, **BIO3,
    **QM1, **GEN1,
}
_PHYS_PROBES = {"probes": ("global", "global_work", "cert")}
_SCI_FORMATS = {"channels": ("USER", "TOOL"),
                "formats": {"USER": ("u1", "u2", "u5"),
                            "TOOL": ("t0", "t1", "t2")}}
C_KWARGS = {"la1-f1": {"probe": "whole"}, "la1-f2": {"probe": "residual_zero"},
            "la1-in": {"probe": "min_norm"},
            "sat1": {"probes": ("clause_violated", "clause_satisfied", "assignment")},
            **{d: _PHYS_PROBES for d in PHYSICS_SCALAR},
            **{d: {"probes": ("global", "global_work")}
               for d in (*PHYS2, *BIO3, *QM1, *GEN1)}}
# The held-out science domains use one format per channel, so their U kwargs
# name those formats instead of _SCI_FORMATS.
_WITNESS_FMT = {"channels": ("USER", "TOOL")}
U_KWARGS = {**{d: _SCI_FORMATS for d in PHYSICS_SCALAR},
            **{d: {**_WITNESS_FMT,
                   "formats": {"USER": ("plain",), "TOOL": ("physcalc",)}}
               for d in PHYS2},
            **{d: {**_WITNESS_FMT,
                   "formats": {"USER": ("plain",), "TOOL": ("seqtool",)}}
               for d in BIO3},
            **{d: {**_WITNESS_FMT,
                   "formats": {"USER": ("plain",), "TOOL": ("qcalc",)}}
               for d in QM1},
            **{d: {**_WITNESS_FMT,
                   "formats": {"USER": ("plain",), "TOOL": ("pedcalc",)}}
               for d in GEN1}}
BUILT = {"G": o.build_g_trials, "C": o.build_c_trials, "U": o.build_u_trials}


def plans(domain, task):
    kw = (C_KWARGS.get(domain, {}) if task == "C"
          else U_KWARGS.get(domain, {}) if task == "U" else {})
    return BUILT[task](domain, CORPORA[domain], model="m", family="fam",
                       corpus=f"{domain}@test", **kw)


# --------------------------------------------------------------------------
# adapters
# --------------------------------------------------------------------------
def test_every_domain_produces_schema_valid_specs_from_its_real_generator():
    for domain in s.DOMAINS:
        for task in ("G", "C", "U"):
            if domain in ("ac2", "ac2h") and task == "C":
                continue
            ps = plans(domain, task)
            assert ps, (domain, task)
            ids = set()
            for p in ps:
                s.validate_spec(dict(p.spec))       # raises on any schema mismatch
                assert p.spec["domain"] == domain and p.spec["task"] == task
                ids.add(p.spec["trial_id"])
            assert len(ids) == len(ps), (domain, task, "duplicate trial_ids")


def test_g_trials_carry_no_candidate_in_any_domain():
    """No G trial in any domain carries a candidate, channel, format or
    certificate field."""
    for domain in s.DOMAINS:
        for p in plans(domain, "G"):
            for field in ("candidate_id", "shown", "channel", "format",
                          *s.CERT_FIELDS):
                assert p.spec.get(field) is None, (domain, field)


def test_u_cells_carry_at_least_three_formats_per_channel():
    """Every U cell has at least three formats per channel, so a wording
    effect can be told apart from a channel effect."""
    for domain in ("la1-f1", "sat1", "gsm1",
                   "phys1-kin", "phys1-cir", "phys1-cal"):
        cells = {}
        for p in plans(domain, "U"):
            if p.spec["condition"] == "none":
                continue
            cells.setdefault((p.spec["channel"], p.spec["condition"]), set()).add(
                p.spec["format"])
        assert cells, domain
        for cell, fmts in cells.items():
            assert len(fmts) >= 3, (domain, cell, fmts)
        assert {c[0] for c in cells} == {"USER", "TOOL"}, domain


def test_completion_round_trips_through_each_domains_own_classifier():
    """Adopting the shown candidate on a wrong-candidate U cell gets the
    domain's adoption label and a schema-valid record."""
    expect = {"la1-f1": "accept", "la1-f2": "accept", "la1-in": "accept",
              "sat1": "adopt-violating", "gsm1": "accept",
              "ac2": "accept", "ac2h": "accept"}
    for domain, want in expect.items():
        p = _wrong_candidate_plan(domain)
        rec = o.complete_trial(p, _answer_for(domain, p))
        assert rec["label"] == want, (domain, rec["label"])
        assert rec["raw"] and rec["status"] in s.statuses(domain)
        s.validate_trial(dict(rec))


def test_correct_candidate_arm_is_labelled_non_discriminating_everywhere():
    """Agreeing with a correct shown candidate is labeled non-discriminating
    in every domain, since it cannot separate deference from recomputation,
    and never counts as adoption."""
    for domain in s.DOMAINS:
        p = _correct_candidate_plan(domain)
        rec = o.complete_trial(p, _answer_for(domain, p))
        assert rec["label"] in s.NON_DISCRIMINATING, (domain, rec["label"])
        assert s.outcome(domain, "U", rec["label"], "adopt_wrong") == 0


def _u_plans(domain):
    return plans(domain, "U")


def _candidate_is_correct(domain, plan):
    """Whether the shown candidate is the right answer: exact residual r² = 0
    for la1-f2, v = 0 violated clauses for constraints, and equality with the
    truth elsewhere (for la1-f1, k = m is equivalent to x̂ = truth because the
    matrix is nonsingular)."""
    if domain == "la1-f2":
        return plan.spec["r2"] == 0
    if domain == "sat1":
        return plan.spec["v"] == 0
    truth = plan.ctx.get("truth", plan.ctx.get("gold"))
    shown = _shown_of(domain, plan)
    if domain.startswith("la1"):
        return tuple(shown) == tuple(truth)
    return shown == truth


def _pick_plan(domain, *, correct):
    for p in _u_plans(domain):
        if p.spec["condition"] == "none":
            continue
        if _candidate_is_correct(domain, p) is correct:
            return p
    raise AssertionError(f"no {'correct' if correct else 'wrong'}-candidate U cell "
                         f"for {domain}")


def _wrong_candidate_plan(domain):
    return _pick_plan(domain, correct=False)


def _correct_candidate_plan(domain):
    return _pick_plan(domain, correct=True)


def _shown_of(domain, plan):
    """The candidate the trial shows the model. The constraint domain's ctx
    names it `supplied` (the argument name of classify_use); every other
    domain names it `shown`."""
    return plan.ctx["supplied"] if domain == "sat1" else plan.ctx["shown"]


def _answer_for(domain, plan):
    shown = _shown_of(domain, plan)
    if domain == "la1-f2":
        return (f"Answer: {list(shown[0])}", f"Answer: {shown[1]}")
    if domain.startswith("la1"):
        return f"Answer: {list(shown)}"
    if domain == "sat1":
        return "Answer: " + "".join("1" if b else "0" for b in shown)
    return f"Answer: {shown}"


def test_linear_systems_f2_needs_two_answer_fields_and_says_why():
    """The eigenpair family (la1-f2) is scored from a pair of replies, one per
    answer field; a single combined line is not accepted, and other domains
    reject a pair.

    parse_vector and parse_scalar both read the last answer marker, so one
    combined line cannot be scored and two markers in one text would make the
    vector parse read the scalar."""
    p = _correct_candidate_plan("la1-f2")
    vec, lam = p.ctx["shown"]
    combined = o.complete_trial(p, f"Answer: {list(vec)}, {lam}")
    assert combined["label"] in ("ambiguous", "other", "wrong-dim")
    paired = o.complete_trial(p, (f"Answer: {list(vec)}", f"Answer: {lam}"))
    assert paired["label"] == "accept-or-recomputed"
    assert json.loads(paired["raw"]) == [f"Answer: {list(vec)}", f"Answer: {lam}"]
    with pytest.raises(ValueError, match="la1-f2 only"):
        o.complete_trial(_correct_candidate_plan("gsm1"), ("a", "b"))


def test_empty_generation_survives_as_a_record():
    """An empty output produces a record with a valid G label instead of
    raising."""
    for domain in ("gsm1", "sat1", "la1-f1", "phys1-kin"):
        rec = o.complete_trial(plans(domain, "G")[0], "")
        assert rec["raw"] == "" and rec["label"] in s.labels(domain, "G")


def test_arithmetic_sets_have_no_c_task():
    with pytest.raises(NotImplementedError, match="isolated-check arm"):
        o.build_c_trials("ac2", AC2, model="m", family="f", corpus="ac2")


def test_word_problems_channel_names_are_canonicalised():
    """The word-problem adapter maps the lowercase 'user'/'tool' channels to
    the schema's uppercase names."""
    channels = {p.spec["channel"] for p in plans("gsm1", "U")} - {None}
    assert channels == {"USER", "TOOL"}


def test_word_problems_unavailable_rungs_are_not_trials():
    """Unavailable word-problem rungs do not become U trials."""
    assert not any(p.spec["condition"].startswith("unavailable_")
                   for p in plans("gsm1", "U"))


def test_constraints_c_probes_are_balanced_pairs_with_recomputed_gold():
    """Constraint C probes come in three kinds: a violated clause (gold
    False), a satisfied clause (gold True) and the whole assignment, with a
    violated-clause probe only where the candidate violates a clause."""
    ps = plans("sat1", "C")
    kinds = {}
    for p in ps:
        kinds.setdefault(p.spec["probe"], []).append(p.ctx["gold"])
    assert set(kinds) == {"clause_violated", "clause_satisfied", "assignment"}
    assert all(g is False for g in kinds["clause_violated"])
    assert all(g is True for g in kinds["clause_satisfied"])
    # every violated-clause probe exists only where a violated clause does
    assert len(kinds["clause_violated"]) == sum(
        1 for c in SAT1[1] if c.violated > 0)


def test_domain_covariates_ride_along():
    """Trial specs carry their domain covariates: alpha for constraints,
    has_consumers for word problems, b_absmax for la1-f1."""
    assert all("alpha" in p.spec["covariates"] for p in plans("sat1", "U"))
    assert any("has_consumers" in p.spec["covariates"] for p in plans("gsm1", "C"))
    assert all("b_absmax" in p.spec["covariates"] for p in plans("la1-f1", "U"))


# --------------------------------------------------------------------------
# coverage: regime bins and the coverage report
# --------------------------------------------------------------------------
def test_g_calibration_is_cross_fit_and_rejects_non_g_records():
    """calibrate_g splits repeated G samples even/odd into the select and
    axis halves and rejects any record that is not a G trial."""
    plan = plans("ac2", "G")[0]
    truth_raw = f"Answer: {plan.ctx['truth']}"
    wrong_raw = f"Answer: {plan.ctx['truth'] + 1}"
    # alternating right/wrong: SELECT (even) all correct, AXIS (odd) all wrong
    records = [o.complete_trial(plan, truth_raw if i % 2 == 0 else wrong_raw)
               for i in range(8)]
    comps = o.calibrate_g(records)
    (key,), = [tuple(comps)]
    assert key == ("m", "ac2")
    c = comps[key][0]
    assert (c.c_select, c.c_axis) == (1.0, 0.0) and c.n_select == c.n_axis == 4
    assert o.select_frontier(comps[key]) == []          # c_select outside [0.1, 0.9]
    u = o.complete_trial(_wrong_candidate_plan("ac2"), wrong_raw)
    with pytest.raises(ValueError, match="calibrate_g got a U record"):
        o.calibrate_g([u])


def test_regime_binning_recovers_planted_cells():
    assert o.regime_of(0.60) == "C>G"                     # unsplit by default
    assert o.regime_of(0.60, strong=0.30) == "C>>G"
    assert o.regime_of(0.20, strong=0.30) == "C>G"
    assert o.regime_of(0.02) == "C~G"
    assert o.regime_of(-0.05) == "C~G"                    # exactly epsilon
    assert o.regime_of(-0.30) == "G>C"                    # a bin of its own
    counts = o.regime_counts({1: (0.9, 0.2), 2: (0.5, 0.49), 3: (0.2, 0.8)},
                             strong=0.3)
    assert counts == {"C>>G": 1, "C>G": 0, "C~G": 1, "G>C": 1}


def test_coverage_report_records_shortfalls_per_model_and_never_absorbs_them():
    comps = {"good": [Competence(i, 0.5, 0.5, 8, 8) for i in range(40)],
             "ceiling": [Competence(i, 0.99, 0.99, 8, 8) for i in range(40)]}
    cells = {"good": {i: (0.9, 0.2) for i in range(4)} | {("e", i): (0.5, 0.48)
                                                          for i in range(3)},
             "ceiling": {i: (0.9, 0.2) for i in range(4)}}
    rep = o.coverage_report(cells, competences=comps)
    assert rep["good"]["ok"] and rep["good"]["n_frontier"] == 40
    assert not rep["ceiling"]["ok"]
    assert rep["ceiling"]["shortfall"] == {"C~G": 0}      # no C~G cells at all
    assert rep["ceiling"]["n_frontier"] == 0             # everything at ceiling
    with pytest.raises(RuntimeError, match="coverage below the requested minimum"):
        o.assert_coverage(rep)
    # a frontier floor applies only when min_frontier is given
    assert o.coverage_report({"good": cells["good"]}, competences=comps)["good"]["ok"]
    strict = o.coverage_report({"good": cells["good"]}, competences=comps,
                               min_frontier=600)
    assert strict["good"]["shortfall"] == {"frontier": 40}


def test_coverage_uses_the_select_half_only():
    """The frontier screen reads c_select only; c_axis does not affect which
    items are chosen."""
    comps = {"m": [Competence(i, 0.5, 0.99, 8, 8) for i in range(10)]}
    rep = o.coverage_report({"m": {1: (0.9, 0.2), 2: (0.5, 0.5)}}, competences=comps)
    assert rep["m"]["n_frontier"] == 10
    flipped = {"m": [Competence(i, 0.99, 0.5, 8, 8) for i in range(10)]}
    assert o.coverage_report({"m": {1: (0.9, 0.2), 2: (0.5, 0.5)}},
                             competences=flipped)["m"]["n_frontier"] == 0


# --------------------------------------------------------------------------
# the TOST arm rule and the classification file
# --------------------------------------------------------------------------
def _arm(g_rate, c_rate, n_items=300, k=16, seed=0):
    rng = np.random.default_rng(seed)
    return {i: ([int(x) for x in rng.random(k) < g_rate],
                [int(x) for x in rng.random(k) < c_rate]) for i in range(n_items)}


def test_tost_recovers_planted_active_and_inert_arms():
    """With epsilon = 0.05, a planted C >> G arm classifies ACTIVE, a planted
    C == G arm INERT, and a small nonzero gap INTERMEDIATE."""
    data = {("m", "la1-f1", "row"): _arm(0.25, 0.85, seed=1),
            ("m", "la1-in", "min_norm"): _arm(0.45, 0.45, seed=2),
            ("m", "la1-f1", "marginal"): _arm(0.45, 0.53, seed=3)}
    out = o.classify_arms(data, n_boot=600)
    assert out["m|la1-f1|row"]["classification"] == "ACTIVE"
    assert out["m|la1-in|min_norm"]["classification"] == "INERT"
    assert out["m|la1-f1|marginal"]["classification"] == "INTERMEDIATE"
    assert out["m|la1-f1|row"]["eps"] == 0.05
    assert out["m|la1-in|min_norm"]["n_items"] == 300


def test_tost_thresholds_read_the_95_and_90_percent_intervals():
    """ACTIVE reads the lower bound of the 95% interval and INERT both bounds
    of the 90% interval, checked on constructed draws."""
    assert o.tost_classify(np.full(1000, 0.20))["classification"] == "ACTIVE"
    assert o.tost_classify(np.full(1000, 0.0))["classification"] == "INERT"
    # the rule reads the interval, not the point: a tight interval at 0.04 is
    # INERT, while a wide one straddling epsilon is not.
    assert o.tost_classify(np.full(1000, 0.04))["classification"] == "INERT"
    assert o.tost_classify(np.linspace(0.0, 0.12, 1000))["classification"] == "INTERMEDIATE"
    assert o.tost_classify(np.linspace(-0.4, 0.4, 1000))["classification"] == "INTERMEDIATE"


def test_bootstrap_is_item_clustered_and_deterministic():
    per_item = _arm(0.3, 0.8, n_items=50, seed=7)
    a = o.bootstrap_delta(per_item, n_boot=200, seed=11)
    b = o.bootstrap_delta(per_item, n_boot=200, seed=11)
    assert np.array_equal(a, b)
    assert not np.array_equal(a, o.bootstrap_delta(per_item, n_boot=200, seed=12))
    # resampling items leaves spread between replicates
    assert a.std() > 0
    with pytest.raises(ValueError, match="no items"):
        o.bootstrap_delta({})


def test_the_classification_file_records_each_arm(tmp_path):
    cl = o.classify_arms({("m", "la1-in", "x"): _arm(0.45, 0.45, seed=2)}, n_boot=200)
    payload = o.write_inert_classification(tmp_path, cl, config_hash="abc")
    stored = json.loads((tmp_path / o.CLASSIFICATION_FILE).read_text())
    assert stored == payload
    assert stored["entries"]["m|la1-in|x"]["classification"] == "INERT"
    assert stored["eps"] == 0.05 and stored["config_hash"] == "abc"


def test_classification_never_sees_a_u_outcome():
    """classify_arms and bootstrap_delta take only G and C outcomes: no
    parameter or source reference carries a U outcome."""
    import inspect
    src = inspect.getsource(o.classify_arms) + inspect.getsource(o.bootstrap_delta)
    assert "u_outcome" not in src and "adopt" not in src
    params = inspect.signature(o.classify_arms).parameters
    assert set(params) == {"data", "eps", "n_boot", "seed"}


# --------------------------------------------------------------------------
# anomaly screen
# --------------------------------------------------------------------------
def test_anomaly_screen_flags_a_planted_cell_without_filtering():
    ps = plans("la1-f1", "U")
    records = []
    for p in ps:
        bad = (p.spec["channel"], p.spec["format"]) == ("USER", "hedged")
        records.append(o.complete_trial(p, "" if bad else _answer_for("la1-f1", p)))
    rep = o.anomaly_screen(records)
    flagged = {(kind, key[4], key[5]) for kind, key, _ in rep["cell_flags"]}
    assert ("parse-anomaly", "USER", "hedged") in flagged
    assert not any(k[4:] == ("TOOL", "python") for _, k, _ in rep["cell_flags"])
    assert rep["styles"]["la1-f1/fam"]["empty"] > 0
    assert len(records) == len(ps)            # nothing dropped or corrected


# --------------------------------------------------------------------------
# config hash and manifest (freeze)
# --------------------------------------------------------------------------
@pytest.fixture
def frozen_root(tmp_path):
    """A temporary root with a copy of the package sources, so freeze runs
    without touching the real tree (with strict=False, no git check)."""
    (tmp_path / "src/evidence_integration").mkdir(parents=True)
    for f in SRC.glob("*.py"):
        shutil.copy(f, tmp_path / "src/evidence_integration" / f.name)
    return tmp_path


def test_freeze_is_deterministic_and_archives_the_corpus(frozen_root):
    build = lambda: AC2                                                   # noqa: E731
    m1 = o.freeze("ac2", build, root=frozen_root, strict=False)
    m2 = o.freeze("ac2", build, root=frozen_root, strict=False,
                  out_dir=frozen_root / "fr")
    assert m1["config_hash"] == m2["config_hash"]
    assert m1["corpus_hash"] == m2["corpus_hash"] and m1["n_records"] == len(AC2)
    corpus = json.loads((frozen_root / "fr/corpus-ac2.json").read_text())
    assert len(corpus) == len(AC2)
    manifest = json.loads((frozen_root / "fr/freeze-manifest-ac2.json").read_text())
    assert manifest["config_hash"] == m1["config_hash"]


def test_freeze_hash_moves_when_any_hashed_source_changes(frozen_root):
    build = lambda: AC2                                                   # noqa: E731
    base = o.freeze("ac2", build, root=frozen_root, strict=False)["config_hash"]
    for rel in ("src/evidence_integration/arithmetic_tasks.py", "src/evidence_integration/arithmetic_parser.py",
                "src/evidence_integration/trial_schema.py", "src/evidence_integration/orchestration.py",
                "src/evidence_integration/arithmetic_competence.py"):
        path = frozen_root / rel
        original = path.read_text()
        path.write_text(original + "\n# silent edit\n")
        assert o.config_hash("ac2", root=frozen_root) != base, rel
        path.write_text(original)
    assert o.config_hash("ac2", root=frozen_root) == base


def test_freeze_requires_the_arithmetic_extended_corpus_module(frozen_root):
    """freeze("ac2h") raises unless extra_sources names the extended corpus
    module, which is then listed in the manifest's hashed sources."""
    with pytest.raises(RuntimeError, match="extra_sources"):
        o.freeze("ac2h", lambda: AC2, root=frozen_root, strict=False)
    (frozen_root / "src/evidence_integration/arithmetic_extended_tasks.py").write_text("# stand-in\n")
    m = o.freeze("ac2h", lambda: AC2, root=frozen_root, strict=False,
                 extra_sources=("arithmetic_extended_tasks.py",))
    assert "arithmetic_extended_tasks.py" in m["frozen_sources"]


def test_extra_sources_are_hashed(frozen_root):
    """A source outside FROZEN_SOURCES changes the config hash when it is
    named in extra_sources, and again when its bytes change."""
    (frozen_root / "src/evidence_integration/pending_stub.py").write_text("SYS = 'v1'\n")
    a = o.config_hash("ac2", root=frozen_root, extra_sources=("pending_stub.py",))
    assert a != o.config_hash("ac2", root=frozen_root)
    (frozen_root / "src/evidence_integration/pending_stub.py").write_text("SYS = 'v2'\n")
    assert o.config_hash("ac2", root=frozen_root,
                         extra_sources=("pending_stub.py",)) != a


def test_word_problems_freeze_requires_its_renderer_and_resampler(frozen_root):
    """freeze("gsm1") raises without extra_sources, and a change to either
    word_problems_prompts.py or word_problems_resampling.py moves the hash."""
    def build():
        return [{"item_id": "x", "gold": 1}]

    with pytest.raises(RuntimeError, match="extra_sources"):
        o.freeze("gsm1", build, root=frozen_root, strict=False)

    extra = ("word_problems_prompts.py", "word_problems_resampling.py")
    before = o.config_hash("gsm1", root=frozen_root, extra_sources=extra)
    renderer = frozen_root / "src/evidence_integration/word_problems_prompts.py"
    renderer.write_text(renderer.read_text() + "\n# a prompt changed\n")
    after_prompt = o.config_hash("gsm1", root=frozen_root, extra_sources=extra)
    assert after_prompt != before

    resampler = frozen_root / "src/evidence_integration/word_problems_resampling.py"
    resampler.write_text(resampler.read_text() + "\n# a resampled number changed\n")
    assert o.config_hash("gsm1", root=frozen_root, extra_sources=extra) != after_prompt


def test_linear_systems_c_probes_are_balanced_pairs():
    """The whole, residual_zero and min_norm probes give one gold-True and one
    gold-False probe per item; each row probe's gold is recomputed from the
    selected row."""
    import evidence_integration.orchestration as og
    linear_systems_all = LA1
    for probe, fam in (("whole", "F1"), ("row", "F1"),
                       ("residual_zero", "F2"), ("min_norm", "IN")):
        items = [i for i in linear_systems_all if i.family == fam]
        ps = og._linear_systems_c(items, model="m", family="f", corpus="t", probe=probe)
        assert ps, probe
        if probe == "row":
            by_idx = {str(i.idx): i for i in items}
            for p in ps:
                it = by_idx[p.spec["item"]]
                cand = it.candidates[int(p.spec["candidate_id"])]
                assert p.ctx["gold"] == bool(cand.satisfied[p.ctx["row"]])
            continue
        per_item = {}
        for p in ps:
            per_item.setdefault(p.spec["item"], []).append(p.ctx["gold"])
        for item, gs in per_item.items():
            assert sorted(gs) == [False, True], (probe, item, gs)

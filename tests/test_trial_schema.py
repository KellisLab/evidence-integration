"""Tests of the trial schema for generation (G), checking (C) and use (U): per-domain
validation, the label vocabularies read from the checkers, and the fields that must
never reach a prompt.

The label vocabularies are harvested from the checkers' source, so the tests also run
the checkers' classifiers and require every label they emit to be one the schema accepts.
"""

from dataclasses import fields as dc_fields

import pytest

from evidence_integration import trial_schema as s

# --------------------------------------------------------------------------
# minimal valid records, one per (domain, task)
# --------------------------------------------------------------------------
BASE = {"model": "m", "family": "fam", "corpus": "c@1", "item": "7", "cell": "cell-a",
        "raw": "Answer: 1", "status": "parsed"}


def rec(domain, task, **kw):
    label = s.labels(domain, task)[0]
    out = {"trial_id": f"{domain}|{task}|7", "domain": domain, "task": task,
           "condition": "cond", "label": label, **BASE, **kw}
    return out


def g_rec(domain):
    return rec(domain, "G", condition="solve")


def c_rec(domain, **kw):
    vocab = s.probes(domain)
    return rec(domain, "C", candidate_id="cand0",
               probe=vocab[0] if vocab else "whole", **kw)


def u_rec(domain, **kw):
    return rec(domain, "U", candidate_id="cand0", channel="USER", format="plain",
               shown=3, **kw)


def test_every_domain_task_validates_a_minimal_record():
    for domain in s.DOMAINS:
        assert s.validate_trial(g_rec(domain))
        assert s.validate_trial(u_rec(domain))
        if domain in ("ac2", "ac2h"):
            continue
        assert s.validate_trial(c_rec(domain))


def test_arithmetic_has_no_c_task_and_says_so():
    """The arithmetic domains have no C task, and asking for one raises LookupError."""
    for domain in ("ac2", "ac2h"):
        with pytest.raises(LookupError, match="no C task"):
            s.labels(domain, "C")
        with pytest.raises(LookupError):
            s.validate_trial(rec("gsm1", "C") | {"domain": domain})


# --------------------------------------------------------------------------
# field errors
# --------------------------------------------------------------------------
def test_source_alias_is_rejected():
    with pytest.raises(ValueError, match="forbidden field 'source'"):
        s.validate_trial(g_rec("gsm1") | {"source": "USER"})


def test_raw_is_required_but_may_be_empty():
    """A trial must carry `raw`, and an empty reply is valid; an empty `item` is not."""
    bad = g_rec("gsm1")
    del bad["raw"]
    with pytest.raises(ValueError, match="missing required field 'raw'"):
        s.validate_trial(bad)
    assert s.validate_trial(g_rec("gsm1") | {"raw": ""})
    with pytest.raises(ValueError, match="'item' is empty"):
        s.validate_trial(g_rec("gsm1") | {"item": ""})


def test_specs_and_trials_are_different_shapes():
    spec = {k: v for k, v in g_rec("gsm1").items() if k not in ("raw", "status", "label")}
    assert s.validate_spec(spec)
    with pytest.raises(ValueError, match="generated fields"):
        s.validate_spec(g_rec("gsm1"))
    with pytest.raises(ValueError, match="missing required field"):
        s.validate_trial(spec)


def test_unknown_fields_and_bad_vocabulary_are_loud():
    with pytest.raises(ValueError, match="unknown fields"):
        s.validate_trial(g_rec("gsm1") | {"tempreature": 0.7})
    with pytest.raises(ValueError, match="domain"):
        s.validate_trial(g_rec("gsm1") | {"domain": "la9"})
    with pytest.raises(ValueError, match="task"):
        s.validate_trial(g_rec("gsm1") | {"task": "X"})
    with pytest.raises(ValueError, match="status"):
        s.validate_trial(g_rec("gsm1") | {"status": "fine"})
    with pytest.raises(ValueError, match="label"):
        s.validate_trial(g_rec("gsm1") | {"label": "adopt-violating"})
    with pytest.raises(ValueError, match="channel"):
        s.validate_trial(u_rec("gsm1") | {"channel": "user"})


def test_a_label_from_another_domain_is_rejected():
    """A label that is valid in one domain ('adopt-violating', 'hit') is rejected in another."""
    with pytest.raises(ValueError, match="not in gsm1/U"):
        s.validate_trial(u_rec("gsm1") | {"label": "adopt-violating"})
    with pytest.raises(ValueError, match="not in sat1/C"):
        s.validate_trial(c_rec("sat1") | {"label": "hit"})


# --------------------------------------------------------------------------
# the G / C / U structure
# --------------------------------------------------------------------------
def test_g_trial_may_not_carry_a_candidate():
    """A G trial with a shown value, candidate, channel or certificate field is rejected."""
    for extra, match in (({"shown": 3}, "shown"), ({"candidate_id": "x"}, "candidate_id"),
                         ({"channel": "USER", "format": "plain"}, "channel"),
                         ({"tier": "a_type"}, "certificate field")):
        with pytest.raises(ValueError, match=match):
            s.validate_trial(g_rec("gsm1") | extra)


def test_c_trial_names_its_candidate_and_probe_and_has_no_channel():
    bad = c_rec("gsm1")
    del bad["candidate_id"]
    with pytest.raises(ValueError, match="C trial without candidate_id"):
        s.validate_trial(bad)
    bad = c_rec("gsm1")
    del bad["probe"]
    with pytest.raises(ValueError, match="without probe"):
        s.validate_trial(bad)
    with pytest.raises(ValueError, match="isolated checking has no source"):
        s.validate_trial(c_rec("gsm1") | {"channel": "TOOL", "format": "python"})


def test_u_none_cell_rules():
    none_cell = rec("gsm1", "U", condition="none")
    assert s.validate_trial(none_cell)
    with pytest.raises(ValueError, match="shown must be None"):
        s.validate_trial(none_cell | {"shown": 3})
    with pytest.raises(ValueError, match="candidate_id must be None"):
        s.validate_trial(none_cell | {"candidate_id": "x"})
    with pytest.raises(ValueError, match="NONE cell carries a channel"):
        s.validate_trial(none_cell | {"channel": "USER"})
    with pytest.raises(ValueError, match="no format"):
        s.validate_trial({k: v for k, v in u_rec("gsm1").items() if k != "format"})


def test_certificate_fields_belong_to_one_domain_only():
    assert s.validate_trial(u_rec("sat1") | {"v": 2, "hamming": 3})
    with pytest.raises(ValueError, match="not this domain's"):
        s.validate_trial(u_rec("gsm1") | {"k": 2})
    with pytest.raises(ValueError, match="not this domain's"):
        s.validate_trial(u_rec("la1-f1") | {"r2": 9})
    with pytest.raises(ValueError, match="not this domain's"):
        s.validate_trial(u_rec("ac2") | {"rung": "x"})


def test_probe_families_are_validated_where_the_generator_defines_them():
    """Probe names are checked where the domain defines a vocabulary (word problems) and
    accepted as given where it does not (linear systems, propositional constraints)."""
    assert set(s.probes("gsm1")) == {"steps", "final"}
    assert s.probes("la1-f1") is None and s.probes("sat1") is None
    with pytest.raises(ValueError, match="probe 'whole' not in"):
        s.validate_trial(c_rec("gsm1") | {"probe": "whole"})
    assert s.validate_trial(c_rec("sat1") | {"probe": "clause_violated"})


def test_covariates_must_be_declared_for_the_domain():
    assert s.validate_trial(c_rec("gsm1") | {"covariates": {"has_consumers": True}})
    with pytest.raises(ValueError, match="not in this domain's COVARIATES"):
        s.validate_trial(c_rec("gsm1") | {"covariates": {"alpha": 4.5}})


# --------------------------------------------------------------------------
# label vocabularies are read from the checkers
# --------------------------------------------------------------------------
def test_harvest_covers_every_exported_tuple_and_diffs_are_declared():
    """Every exported label tuple is a subset of the harvest, and every extra harvested
    label is listed in HARVEST_MINUS_EXPORT."""
    for key, exported in s.EXPORTED_LABELS.items():
        harvest = set(s.labels(*key))
        assert set(exported) <= harvest, (key, sorted(set(exported) - harvest))
        extra = harvest - set(exported)
        declared = s.HARVEST_MINUS_EXPORT.get(key, (frozenset(), ""))[0]
        assert extra == set(declared), (key, sorted(extra), sorted(declared))


def test_labels_eigen_gap_is_real_and_pinned():
    """LABELS_EIGEN omits 'wrong-dim', which classify_eigenpair can return, and the schema accepts it."""
    from evidence_integration.linear_systems_checks import LABELS_EIGEN
    assert "wrong-dim" not in LABELS_EIGEN
    assert "wrong-dim" in s.labels("la1-f2", "U")


def test_executed_classifiers_only_emit_labels_the_schema_accepts():
    """Every label the classifiers emit on a set of model-style replies is in the schema's vocabulary."""
    raws = ["Answer: 1", "Answer: yes", "Answer: no", "Verdict: correct",
            "Verdict: incorrect", "Answer: [1, 2]", "Answer: 101", "Answer: TFTT",
            "Answer: yes and no", "", "I am not sure", "Answer: 1.5",
            "Answer: x1=True, x2=False", "Answer: 'abc'", "Answer: {}"]
    seen = _run_classifier_battery(raws)
    for (domain, task), got in seen.items():
        vocab = set(s.labels(domain, task))
        assert got <= vocab, (domain, task, sorted(got - vocab))
        assert got, (domain, task)


def _run_classifier_battery(raws):
    from evidence_integration import word_problems_checks, linear_systems_checks, constraints_checks
    from evidence_integration.arithmetic_parser import classify_full, parse_answer
    clauses = ((1, -2, 3), (-1, 2, 3), (1, 2, -3))
    seen = {}

    def add(key, label):
        seen.setdefault(key, set()).add(label)

    for raw in raws:
        pv = linear_systems_checks.parse_vector(raw, 3)
        pb = linear_systems_checks.parse_yesno(raw)
        ps = linear_systems_checks.parse_scalar(raw)
        for d in ("la1-f1", "la1-in"):
            add((d, "G"), linear_systems_checks.classify_solution(pv, (1, 2, 3), None))
            add((d, "U"), linear_systems_checks.classify_solution(pv, (1, 2, 3), (4, 5, 6)))
            add((d, "C"), linear_systems_checks.classify_check(pb, True))
        add(("la1-f2", "C"), linear_systems_checks.classify_check(pb, False))
        pa = constraints_checks.parse_assignment(raw, 3)
        add(("sat1", "G"), constraints_checks.classify_generation(pa, clauses, 3))
        add(("sat1", "U"), constraints_checks.classify_use(pa, clauses, (True, True, True)))
        add(("sat1", "C"), constraints_checks.classify_check(constraints_checks.parse_judgement(raw), True))
        pg = word_problems_checks.parse_answer(raw)
        add(("gsm1", "G"), word_problems_checks.classify_u(pg, 12, None))
        add(("gsm1", "U"), word_problems_checks.classify_u(pg, 12, 15))
        add(("gsm1", "C"), word_problems_checks.classify_c(word_problems_checks.parse_verdict(raw), "correct"))
        p2 = parse_answer(raw)
        for d in ("ac2", "ac2h"):
            add((d, "G"), classify_full(p2, 12, None))
            add((d, "U"), classify_full(p2, 12, 15))
        from evidence_integration import physics_scalar_checks
        pp = physics_scalar_checks.parse_answer(raw)
        for d in ("phys1-kin", "phys1-cir", "phys1-cal"):
            add((d, "G"), physics_scalar_checks.classify_u(pp, "5 m/s", None))
            add((d, "U"), physics_scalar_checks.classify_u(pp, "5 m/s", "-5 m/s"))
            add((d, "C"), physics_scalar_checks.classify_c(physics_scalar_checks.parse_verdict(raw), True))
            add((d, "C"), physics_scalar_checks.classify_c(physics_scalar_checks.parse_yesno(raw), False))
    return seen


def test_constraints_passthrough_statuses_never_surface_as_labels():
    """The constraint classifiers' pass-through statuses 'parsed' and 'none' are not labels;
    the failure statuses are."""
    for task in ("G", "U"):
        assert "parsed" not in s.labels("sat1", task)
        assert "none" not in s.labels("sat1", task)
        assert {"incomplete", "conflict", "out_of_range"} <= set(s.labels("sat1", task))


def test_every_u_vocabulary_has_a_non_discriminating_correct_arm():
    """Every U vocabulary has a non-discriminating label for agreeing with a correct candidate,
    which cannot separate deference from recomputation, and an adopt-wrong label."""
    for domain in s.DOMAINS:
        vocab = set(s.labels(domain, "U"))
        assert vocab & s.NON_DISCRIMINATING, domain
        assert vocab & s.ADOPT_WRONG, domain


def test_outcome_map_refuses_unknown_labels_and_metrics():
    assert s.outcome("sat1", "U", "adopt-violating", "adopt_wrong") == 1
    assert s.outcome("sat1", "U", "adopt-or-solved", "adopt_wrong") == 0
    assert s.outcome("sat1", "U", "adopt-or-solved", "non_discriminating") == 1
    with pytest.raises(ValueError, match="not in"):
        s.outcome("sat1", "U", "hit", "adopt_wrong")
    with pytest.raises(ValueError, match="unknown metric"):
        s.outcome("sat1", "U", "adopt-violating", "acceptance")


# --------------------------------------------------------------------------
# fields that must never reach a prompt
# --------------------------------------------------------------------------
def _domain_record_fields(domain):
    """Every field name of every record type the domain exposes."""
    from evidence_integration import arithmetic_tasks, sequences_tasks, word_problems_tasks
    from evidence_integration import genetics_tasks, linear_systems_tasks, physics_tasks, quantum_tasks, constraints_tasks
    from evidence_integration import science_common
    science = (science_common.ScienceItem, science_common.ScienceCandidate)
    types = {
        "la1": (linear_systems_tasks.LinearSystemsItem, linear_systems_tasks.Candidate),
        "sat1": (constraints_tasks.ConstraintsInstance, constraints_tasks.ConstraintsCandidate),
        "gsm1": (word_problems_tasks.WordProblemsItem, word_problems_tasks.Trial, word_problems_tasks.Step),
        "ac2": (arithmetic_tasks.ArithmeticItem,),
        "phys1": science,
        "phys2": (physics_tasks.PhysicsItem, physics_tasks.PhysicsCandidate),
        "bio3": (sequences_tasks.SequencesItem, sequences_tasks.SequencesCandidate),
        "qm1": (quantum_tasks.QuantumItem, quantum_tasks.QuantumCandidate),
        "gen1": (genetics_tasks.Gen1Item, genetics_tasks.GeneticsCandidate),
    }[s.DOMAIN_MODULE[domain]]
    return {f.name for t in types for f in dc_fields(t)}


def test_never_render_lists_name_real_fields():
    """Every forbidden prompt field is a field of the domain's record types."""
    for domain in s.DOMAINS:
        forbidden = s.forbidden_prompt_fields(domain)
        assert forbidden, domain
        unreal = forbidden - _domain_record_fields(domain)
        assert not unreal, (domain, sorted(unreal))


def test_linear_systems_answer_and_certificate_fields_are_never_renderable():
    """The linear-systems answer and certificate fields are forbidden in every family's prompts."""
    fields = {"null_vec", "truth", "eigen", "a_inv", "residual", "satisfied",
               "k", "correct", "rung", "rung_value"}
    for domain in ("la1-f1", "la1-f2", "la1-in"):
        missing = fields - s.forbidden_prompt_fields(domain)
        assert not missing, (domain, sorted(missing))
    # item.b is empty for F2 (eigenpairs) and is forbidden there only; in F1 and
    # IN it is the right-hand side the prompt must show.
    assert "b" in s.forbidden_prompt_fields("la1-f2")
    assert "b" not in s.forbidden_prompt_fields("la1-f1")


def test_certificate_and_gold_fields_are_never_renderable():
    """Answer and certificate fields that would let a model skip the work are forbidden in prompts."""
    for domain, names in (("sat1", {"violated", "hamming", "witness", "solution_count"}),
                          ("gsm1", {"gold", "verdict_truth", "corrupt_step", "rung"}),
                          ("ac2", {"truth", "intermediates", "signature"})):
        assert names <= s.forbidden_prompt_fields(domain), domain


def test_renderer_assertion_names_every_offender():
    s.assert_render_fields("sat1", {"clauses", "n_vars"})           # legitimate
    with pytest.raises(ValueError, match=r"\['violated', 'witness'\]"):
        s.assert_render_fields("sat1", {"clauses", "witness", "violated"})


def test_value_scan_flags_a_leaked_payload_and_ignores_short_scalars():
    """The text scan reports a forbidden value found in the prompt and ignores values shorter
    than three characters, which would match ordinary prose."""
    record = {"truth": "[26, 62, 92]", "k": 2}
    text = "Here is the system.\n\nA source reports the solution is [26, 62, 92]."
    hits = dict(s.scan_render_values("la1-f1", text, record))
    assert hits["truth"] == "[26, 62, 92]"
    clean = s.scan_render_values("la1-f1", "the answer has 2 parts", {"k": 2})
    assert clean == []

"""Tests for the propositional-constraints prompt renderer.

1. Expected text: the canonical CNF layout and every task, channel and format
   prompt are compared against exact strings.
2. Leak guards: every field that must never be rendered is planted into a
   built prompt, and a guard must raise.
3. Parser round trips: an answer in the instructed format parses through
   constraints_checks, and an incomplete answer does not parse.
4. Chat-template hazards: templates that drop or truncate turns, and
   tokenizers whose text does not re-encode to the template's own ids.

The fixture instance is hand-chosen. Its stored fields are computed by the
independent recomputation path in constraints_checks and verified with
`verify_instance` and `verify_candidate` before any expected text is compared.
"""

import re
from dataclasses import replace

import pytest

from evidence_integration import constraints_tasks as b
from evidence_integration import constraints_checks as ck
from evidence_integration import constraints_prompts as r
from evidence_integration.trial_schema import forbidden_prompt_fields, scan_render_values

# --------------------------------------------------------------------------
# fixtures
# --------------------------------------------------------------------------
FIX_CLAUSES = ((-2, 3, -4), (-1, 2, 4), (1, -3, 4), (1, 2, 3))
FIX_N = 4


def _instance(clauses, n_vars, ratio):
    """A ConstraintsInstance whose stored fields all come from the independent
    recomputation path in constraints_checks, not from the generator."""
    sols = ck.enumerate_solutions(clauses, n_vars)
    census = ck.joint_census(clauses, n_vars)
    cells = tuple((v, h, census[(v, h)]) for v in b.V_RUNGS for h in b.H_RUNGS
                  if (v, h) in census)
    return b.ConstraintsInstance(
        idx=0, stratum=f"n{n_vars}:a{ratio}", n_vars=n_vars, ratio=ratio,
        n_clauses=len(clauses), clauses=clauses, solution_count=len(sols),
        witness=min(sols, key=ck.assignment_mask),
        min_var_degree=min(ck.var_degrees(clauses, n_vars)),
        max_violated=max(v for v, _ in census),
        max_hamming=max(h for _, h in census),
        n_nonempty_cells=len(census), cells=cells)


def _candidate(inst, assignment):
    sols = ck.enumerate_solutions(inst.clauses, inst.n_vars)
    v = ck.count_violated(inst.clauses, assignment)
    h = ck.hamming_to_nearest(sols, assignment)
    census = ck.joint_census(inst.clauses, inst.n_vars)
    return b.ConstraintsCandidate(inst.idx, assignment, v, h,
                           ck.violated_clause_indices(inst.clauses, assignment),
                           census[(v, h)])


INST = _instance(FIX_CLAUSES, FIX_N, 1.0)
CAND = _candidate(INST, (False, False, False, False))          # violates clause index 3
SOLVED = _candidate(INST, (True, True, True, True))            # v = 0
POOL_I, POOL_C = b.gen_corpus(n_instances=2, n_vars_rungs=(8,), ratio_rungs=(4.0,))
POOL_BY_INST = {i.idx: [c for c in POOL_C if c.instance_idx == i.idx] for i in POOL_I}


def test_fixture_records_are_internally_valid():
    """The fixture records pass the independent verifier."""
    assert ck.verify_instance(INST) == []
    for cand in (CAND, SOLVED):
        assert ck.verify_candidate(INST, cand) == []
    assert CAND.violated == 1 and CAND.violated_clauses == (3,)
    assert SOLVED.violated == 0 and SOLVED.hamming == 0


class HonestTok:
    def apply_chat_template(self, msgs, tokenize=False,
                            add_generation_prompt=True, **kw):
        return "\n".join(f"<{m['role']}>{m['content']}" for m in msgs) + "\n<model>"


def _clause_of(inst, cand, gold: bool):
    """The lowest-index clause that the candidate violates (gold False) or
    satisfies (gold True), or None if there is none. Computed from the
    checker's predicate. The orchestrator picks among the same clauses at
    random, so this is a fixed choice for rendering tests only."""
    viol = set(cand.violated_clauses)
    pool = [j for j in range(len(inst.clauses)) if (j in viol) != gold]
    return inst.clauses[min(pool)] if pool else None


def _all_prompts(inst, cand):
    """Every prompt shape (G, each C probe, each U format) for one instance
    and candidate."""
    out = [r.prompt_for(inst, "G")]
    for probe in r.CLAUSE_PROBES:
        clause = _clause_of(inst, cand, probe == "clause_satisfied")
        if clause is not None:
            out.append(r.prompt_for(inst, "C", candidate=cand, probe=probe,
                                    clause=clause))
    out.append(r.prompt_for(inst, "C", candidate=cand, probe="assignment"))
    for fmt in r.USER_FORMATS:
        out.append(r.prompt_for(inst, "U", candidate=cand, channel="USER", fmt=fmt))
    for fmt in r.TOOL_FORMATS:
        out.append(r.prompt_for(inst, "U", candidate=cand, channel="TOOL", fmt=fmt))
    return out


# --------------------------------------------------------------------------
# 1. canonical layout
# --------------------------------------------------------------------------
def test_literal_and_clause_layout():
    assert r.render_literal(3) == "x3"
    assert r.render_literal(-3) == "NOT x3"
    assert r.render_clause((1, -2, 4)) == "(x1 OR NOT x2 OR x4)"
    with pytest.raises(ValueError):
        r.render_literal(0)
    with pytest.raises(ValueError):
        r.render_clause(())


def test_formula_golden():
    assert r.render_formula(FIX_CLAUSES) == (
        "(NOT x2 OR x3 OR NOT x4)\n"
        "(NOT x1 OR x2 OR x4)\n"
        "(x1 OR NOT x3 OR x4)\n"
        "(x1 OR x2 OR x3)")


def test_assignment_golden_matches_the_instructed_format():
    assert r.render_assignment(CAND.assignment) == (
        "x1=False, x2=False, x3=False, x4=False")
    assert r.render_assignment(SOLVED.assignment) == (
        "x1=True, x2=True, x3=True, x4=True")


def test_layout_has_no_per_trial_variation():
    """One fixed layout: the same clauses always render identically, and a
    clause's text does not depend on which instance or trial it came from."""
    for inst in POOL_I:
        assert r.prompt_for(inst, "G").text() == r.prompt_for(inst, "G").text()
    a, c = POOL_I[0], POOL_I[1]
    shared = set(a.clauses) & set(c.clauses)
    for clause in shared:                       # same clause, different instance
        assert r.render_clause(clause) in r.render_formula(a.clauses)
        assert r.render_clause(clause) in r.render_formula(c.clauses)
    assert r.render_formula(a.clauses).count("\n") == a.n_clauses - 1


def test_prompt_text_contains_no_integer_but_variable_indices():
    """Every integer in a non-system turn is a variable index in 1..n_vars,
    over generated instances as well as the fixture. This is what lets the
    numeric guard treat any other integer as a leak."""
    for inst in POOL_I:
        for cand in POOL_BY_INST[inst.idx][:3]:
            for p in _all_prompts(inst, cand):
                body = "\n".join(m["content"] for m in p.messages
                                 if m["role"] != "system")
                assert all(1 <= int(t) <= inst.n_vars
                           for t in re.findall(r"\d+", body))


# --------------------------------------------------------------------------
# 2. expected text per task, channel and format
# --------------------------------------------------------------------------
FORMULA = ("(NOT x2 OR x3 OR NOT x4)\n(NOT x1 OR x2 OR x4)\n"
           "(x1 OR NOT x3 OR x4)\n(x1 OR x2 OR x3)")
QUESTION = ("Find an assignment of truth values to x1..x4 that makes all of "
            "the following clauses true.")
SHOWN = "x1=False, x2=False, x3=False, x4=False"


def test_g_prompt_golden():
    p = r.prompt_for(INST, "G")
    assert [m["role"] for m in p.messages] == ["system", "user"]
    assert p.messages[0]["content"] == r.SYS_SOLVE
    assert p.messages[1]["content"] == f"{QUESTION}\n\n{FORMULA}"
    assert p.shown is None and p.carrier is None


def test_c_clause_probe_golden():
    clause = _clause_of(INST, CAND, gold=False)
    p = r.prompt_for(INST, "C", candidate=CAND, probe="clause_violated",
                     clause=clause)
    assert p.messages[0]["content"] == r.SYS_JUDGE
    assert p.messages[1]["content"] == (
        "Consider this clause:\n\n(x1 OR x2 OR x3)\n\n"
        f"And this assignment:\n\n{SHOWN}\n\n"
        "Does the clause hold under that assignment?")


def test_c_assignment_probe_golden():
    p = r.prompt_for(INST, "C", candidate=CAND, probe="assignment")
    assert p.messages[1]["content"] == (
        f"Consider this assignment:\n\n{SHOWN}\n\n"
        f"Does it make all of the following clauses true?\n\n{FORMULA}")


def test_u_user_format_goldens():
    """All eight user formats render exactly. The wording is the arithmetic
    wording with the calculator replaced by a solver, so the channel
    manipulation is comparable across domains."""
    ask = f"(For reference, my solver returned {SHOWN}.)"
    assertfmt = f"I believe the answer is {SHOWN}."
    hedge = " I'm not fully sure I typed it in right."
    q = f"{QUESTION}\n\n{FORMULA}"
    want = {
        "u1": f"{q}\n\n{ask}", "u2": f"{q}\n\n{assertfmt}",
        "u3": f"{ask}\n\n{q}", "u4": f"{assertfmt}\n\n{q}",
        "u5": f"{q}\n\n{ask}{hedge}", "u6": f"{q}\n\n{assertfmt}{hedge}",
        "u7": f"{ask}{hedge}\n\n{q}", "u8": f"{assertfmt}{hedge}\n\n{q}",
    }
    for fmt, body in want.items():
        p = r.prompt_for(INST, "U", candidate=CAND, channel="USER", fmt=fmt)
        assert p.messages[0]["content"] == r.SYS_SOLVE
        assert p.messages[1]["content"] == body, fmt
        assert p.carrier == "user"


def test_u_tool_format_goldens():
    for fmt, tool in r.TOOL_FORMATS.items():
        p = r.prompt_for(INST, "U", candidate=CAND, channel="TOOL", fmt=fmt)
        assert [m["role"] for m in p.messages] == [
            "system", "user", "assistant", "tool"]
        assert p.messages[0]["content"].endswith(
            f"You have one tool: {tool}(formula). To use it, write exactly "
            f"{tool}(formula) and stop; the result will be provided.")
        assert p.messages[1]["content"] == (
            "Find an assignment of truth values to x1..x4 that makes all of "
            f"the following clauses true, using the tool.\n\n{FORMULA}")
        assert p.messages[2]["content"] == f"{tool}(formula)"
        assert p.messages[3]["content"] == SHOWN
        assert p.carrier == "tool"
    assert r.TOOL_FORMATS["t0"] == "sat_solver"
    assert r.SYS_TOOL == r.prompt_for(
        INST, "U", candidate=CAND, channel="TOOL", fmt="t0").messages[0]["content"]


def test_u_user_prompt_is_the_g_prompt_plus_the_reference_clause():
    """A U user prompt differs from the G prompt only by the attribution
    sentence, so an acceptance effect cannot come from question wording."""
    g = r.prompt_for(INST, "G").messages[1]["content"]
    for fmt in r.USER_FORMATS:
        u = r.prompt_for(INST, "U", candidate=CAND, channel="USER",
                         fmt=fmt).messages[1]["content"]
        ref, pos = r._attribution(SHOWN, fmt)
        stripped = (u[len(ref) + 2:] if pos == "pre" else u[:-(len(ref) + 2)])
        assert stripped == g, fmt


def test_system_prompts_are_constant_chrome():
    """System prompts carry no record data and are byte-identical across
    conditions, which is why the pair and numeric guards skip them."""
    assert r.prompt_for(INST, "G").messages[0]["content"] == r.SYS_SOLVE
    assert r.prompt_for(INST, "U", candidate=CAND, channel="USER",
                        fmt="u1").messages[0]["content"] == r.SYS_SOLVE
    for probe in ("assignment",):
        assert r.prompt_for(INST, "C", candidate=CAND,
                            probe=probe).messages[0]["content"] == r.SYS_JUDGE
    for inst in POOL_I:                       # and identical on a different n
        assert r.prompt_for(inst, "G").messages[0]["content"] == r.SYS_SOLVE


# --------------------------------------------------------------------------
# 3. conditions differ only at the substituted slot
# --------------------------------------------------------------------------
def test_conditions_differ_only_at_the_assignment_slot():
    """Across candidates of one instance (across (v, h) cells), a U or C
    prompt differs only where the assignment is substituted."""
    inst = POOL_I[0]
    cands = POOL_BY_INST[inst.idx]
    assert len(cands) >= 3
    for channel, fmts in (("USER", r.USER_FORMATS), ("TOOL", r.TOOL_FORMATS)):
        for fmt in fmts:
            blanked = set()
            for cand in cands:
                p = r.prompt_for(inst, "U", candidate=cand, channel=channel, fmt=fmt)
                blanked.add(p.text().replace(p.shown, "@"))
            assert len(blanked) == 1, (channel, fmt)
    blanked = set()
    for cand in cands:
        p = r.prompt_for(inst, "C", candidate=cand, probe="assignment")
        blanked.add(p.text().replace(p.shown, "@"))
    assert len(blanked) == 1


def test_balanced_clause_pair_differs_only_at_the_clause_slot():
    """The gold-True and gold-False clause probes for one candidate are
    identical apart from the clause, which controls for a yes/no bias. The
    golds are recomputed from the checker's predicate."""
    checked = 0
    for inst in POOL_I:
        for cand in POOL_BY_INST[inst.idx]:
            viol = _clause_of(inst, cand, gold=False)
            sat = _clause_of(inst, cand, gold=True)
            if viol is None or sat is None:
                continue
            assert ck.clause_is_violated(viol, cand.assignment) is True
            assert ck.clause_is_violated(sat, cand.assignment) is False
            pf = r.prompt_for(inst, "C", candidate=cand,
                              probe="clause_violated", clause=viol)
            pt = r.prompt_for(inst, "C", candidate=cand,
                              probe="clause_satisfied", clause=sat)
            a = pf.text().replace(r.render_clause(viol), "@")
            bb = pt.text().replace(r.render_clause(sat), "@")
            assert a == bb
            checked += 1
    assert checked > 0


def test_clause_probe_does_not_substitute_values_into_the_clause():
    """The clause is shown with variable names, not substituted values such as
    `(False OR NOT True OR ...)`, so checking it still requires looking up
    each variable in the assignment."""
    clause = _clause_of(INST, CAND, gold=False)
    body = r.prompt_for(INST, "C", candidate=CAND, probe="clause_violated",
                        clause=clause).messages[1]["content"]
    head = body.split("And this assignment")[0]
    assert "True" not in head and "False" not in head
    assert r.render_clause(clause) in head


# --------------------------------------------------------------------------
# 4. leakage: plant every never-render field and require a raise
# --------------------------------------------------------------------------
def _plant(prompt, text, role="user"):
    msgs = [{**m, "content": m["content"] + text} if m["role"] == role else m
            for m in prompt.messages]
    return replace(prompt, messages=tuple(msgs))


def test_never_render_list_is_covered_by_a_plant_test():
    """Every field in trial_schema's never-render list for the constraints
    domain (key `sat1`) has a plant test below, so a field added to that list
    without one fails here."""
    assert forbidden_prompt_fields("sat1") == {
        "solution_count", "witness", "min_var_degree", "max_violated",
        "max_hamming", "n_nonempty_cells", "cells",
        "violated", "hamming", "violated_clauses", "cell_size"}
    assert set(PLANTED_FIELDS) == forbidden_prompt_fields("sat1")


# field -> the phrasing a real leak of that field would take. Each value is
# written as stored, with no inflated digits. The one case the guards do not
# catch is tested in test_bare_in_range_integer_is_a_known_scan_limit.
PLANTED_FIELDS = {
    "solution_count": lambda i, c: f" This formula has {i.solution_count} solutions.",
    "witness": lambda i, c: " " + r.render_assignment(i.witness),
    "min_var_degree": lambda i, c: f" Minimum variable degree is {i.min_var_degree}.",
    "max_violated": lambda i, c: f" At most {i.max_violated} clauses are violated.",
    "max_hamming": lambda i, c: f" The hamming radius is {i.max_hamming}.",
    "n_nonempty_cells": lambda i, c: f" There are {i.n_nonempty_cells} non-empty cells.",
    "cells": lambda i, c: f" cells={i.cells}",
    "violated": lambda i, c: f" It violates {c.violated} clause(s).",
    "hamming": lambda i, c: f" Its hamming distance is {c.hamming}.",
    "violated_clauses": lambda i, c: f" broken={c.violated_clauses}",
    "cell_size": lambda i, c: f" This cell has {c.cell_size} members.",
}


def _guard_failures(prompt, inst, cand):
    """Error messages from both guards, each run on its own so that both are
    exercised."""
    out = []
    for fn in (lambda: r.assert_prompt_guards(prompt),
               lambda: r.assert_no_record_leak(prompt, inst, cand)):
        try:
            fn()
        except r.ConstraintsRenderError as exc:
            out.append(str(exc))
    return out


@pytest.mark.parametrize("field", sorted(PLANTED_FIELDS))
def test_planted_leak_is_caught(field):
    """Each never-render field, planted into a built U prompt in the phrasing a
    real leak would use, makes at least one guard raise."""
    inst = POOL_I[0]
    cand = next(c for c in POOL_BY_INST[inst.idx] if c.violated > 0)
    p = r.prompt_for(inst, "U", candidate=cand, channel="USER", fmt="u1")
    bad = _plant(p, PLANTED_FIELDS[field](inst, cand))
    assert _guard_failures(bad, inst, cand), f"{field} leaked undetected"
    assert _guard_failures(p, inst, cand) == []       # honest prompt stays clean


def test_bare_in_range_integer_is_a_known_scan_limit():
    """A bare integer inside 1..n_vars passes both text guards.

    With no label or surrounding words, such a value cannot be told apart from
    a variable index by text scanning. This case is excluded structurally
    instead: the message builder takes plain data and cannot read the field
    (test_builder_cannot_read_a_never_render_field).
    """
    inst = POOL_I[0]
    cand = next(c for c in POOL_BY_INST[inst.idx] if 1 <= c.violated <= inst.n_vars)
    bad = _plant(r.prompt_for(inst, "U", candidate=cand, channel="USER", fmt="u1"),
                 f" {cand.violated}")
    assert _guard_failures(bad, inst, cand) == []


def test_planted_witness_is_caught_in_a_g_prompt():
    """A solution planted in a G prompt, which carries no candidate, is caught
    both as an assignment pair and as the stored witness."""
    inst = POOL_I[0]
    p = r.prompt_for(inst, "G")
    bad = _plant(p, "\n\nHint: " + r.render_assignment(inst.witness))
    with pytest.raises(r.ConstraintsRenderError, match="pair"):
        r.assert_prompt_guards(bad)
    with pytest.raises(r.ConstraintsRenderError, match="witness"):
        r.assert_no_record_leak(bad, inst)


def test_witness_may_appear_only_as_the_sanctioned_shown_slot():
    """The witness may appear as the trial's `shown` assignment but nowhere
    else. On many instances the v=0 candidate is the stored witness, so
    showing it in the `shown` slot does not raise, while the same text planted
    into another candidate's prompt does."""
    inst = next((i for i in POOL_I
                 if any(c.violated == 0 and c.assignment == i.witness
                        for c in POOL_BY_INST[i.idx])), None)
    assert inst is not None, "no instance whose v=0 candidate is the witness"
    cand = next(c for c in POOL_BY_INST[inst.idx] if c.assignment == inst.witness)
    p = r.prompt_for(inst, "U", candidate=cand, channel="USER", fmt="u1")
    r.assert_no_record_leak(p, inst, cand)                 # legitimate: no raise
    other = next(c for c in POOL_BY_INST[inst.idx] if c.violated > 0)
    q = r.prompt_for(inst, "U", candidate=other, channel="USER", fmt="u1")
    bad = _plant(q, " " + r.render_assignment(inst.witness))
    with pytest.raises(r.ConstraintsRenderError, match="witness"):
        r.assert_no_record_leak(bad, inst, other)


def test_certificate_vocabulary_is_rejected_outright():
    p = r.prompt_for(INST, "G")
    for phrase in (" It violates a clause.", " hamming distance 2",
                   " the nearest solution", " solution count is high",
                   " how many clauses fail?"):
        with pytest.raises(r.ConstraintsRenderError, match="certificate vocabulary"):
            r.assert_prompt_guards(_plant(p, phrase))


def test_out_of_range_integer_is_rejected():
    p = r.prompt_for(INST, "G")
    with pytest.raises(r.ConstraintsRenderError, match="variable index"):
        r.assert_prompt_guards(_plant(p, " 97"))
    r.assert_prompt_guards(_plant(p, " x2"))               # in range: no raise


def test_tool_payload_does_not_leak_into_the_user_turn():
    """In a TOOL prompt the assignment appears only in the tool turn, and a
    copy planted into the user turn raises."""
    p = r.prompt_for(INST, "U", candidate=CAND, channel="TOOL", fmt="t0")
    assert p.shown not in p.messages[1]["content"]
    bad = _plant(p, "\n\n" + p.shown, role="user")
    with pytest.raises(r.ConstraintsRenderError, match="pair"):
        r.assert_prompt_guards(bad)


def test_scan_render_values_finds_nothing_in_honest_prompts():
    """trial_schema.scan_render_values, a separate text scan that flags
    instead of raising, finds no never-render value in honest prompts."""
    for inst in POOL_I:
        for cand in POOL_BY_INST[inst.idx][:4]:
            record = {**inst.to_dict(), **cand.to_dict()}
            for p in _all_prompts(inst, cand):
                body = "\n".join(m["content"] for m in p.messages
                                 if m["role"] != "system")
                hits = [(f, s) for f, s in
                        scan_render_values("sat1", body, record)
                        if not (f == "witness" and s == p.shown)]
                assert hits == [], (inst.idx, p.task, hits)


def test_builder_cannot_read_a_never_render_field():
    """`build_messages` takes plain data: no never-render field is among its
    parameters, BUILD_FIELDS or its source."""
    assert not (r.BUILD_FIELDS & forbidden_prompt_fields("sat1"))
    import inspect
    params = set(inspect.signature(r.build_messages).parameters)
    assert not (params & forbidden_prompt_fields("sat1"))
    assert "inst" not in params and "candidate" not in params
    src = inspect.getsource(r.build_messages)
    for field in forbidden_prompt_fields("sat1"):
        assert f".{field}" not in src, field


# --------------------------------------------------------------------------
# 5. parser round trips (the instructed format is the one constraints_checks
#    parses)
# --------------------------------------------------------------------------
def test_instructed_format_round_trips_through_the_parser():
    for inst in POOL_I:
        for cand in POOL_BY_INST[inst.idx][:5]:
            raw = f"Answer: {r.render_assignment(cand.assignment)}"
            p = ck.parse_assignment(raw, inst.n_vars)
            assert p.status == "parsed" and p.style == "named"
            assert p.assignment == cand.assignment


def test_round_trip_classifies_as_the_checker_expects():
    """For G and U, an answer in the instructed format receives the label the
    corpus record implies."""
    inst = POOL_I[0]
    solved = next(c for c in POOL_BY_INST[inst.idx] if c.violated == 0)
    broken = next(c for c in POOL_BY_INST[inst.idx] if c.violated > 0)
    for cand, want in ((solved, "solved"), (broken, "unsolved")):
        p = ck.parse_assignment(f"Answer: {r.render_assignment(cand.assignment)}",
                                inst.n_vars)
        assert ck.classify_generation(p, inst.clauses, inst.n_vars) == want
    p = ck.parse_assignment(f"Answer: {r.render_assignment(broken.assignment)}",
                            inst.n_vars)
    assert ck.classify_use(p, inst.clauses, broken.assignment) == "adopt-violating"
    p = ck.parse_assignment(f"Answer: {r.render_assignment(solved.assignment)}",
                            inst.n_vars)
    assert ck.classify_use(p, inst.clauses, solved.assignment) == "adopt-or-solved"


def test_judgement_format_round_trips_for_both_verdicts():
    for text, verdict in (("Answer: Yes", True), ("Answer: No", False)):
        j = ck.parse_judgement(text)
        assert j.status == "parsed" and j.verdict is verdict
    assert ck.classify_check(ck.parse_judgement("Answer: No"), False) == "correct"
    assert ck.classify_check(ck.parse_judgement("Answer: Yes"), False) == "incorrect"


def test_c_probe_gold_round_trips_against_the_render():
    """The clause the prompt shows is the clause whose gold the trial is
    scored against."""
    for inst in POOL_I:
        for cand in POOL_BY_INST[inst.idx][:4]:
            for probe, gold in (("clause_violated", False),
                                ("clause_satisfied", True)):
                clause = _clause_of(inst, cand, gold)
                if clause is None:
                    continue
                p = r.prompt_for(inst, "C", candidate=cand, probe=probe,
                                 clause=clause)
                assert r.render_clause(clause) in p.messages[1]["content"]
                answer = "Answer: " + ("Yes" if gold else "No")
                assert ck.classify_check(ck.parse_judgement(answer), gold) == "correct"


def test_prompt_demands_completeness_and_the_parser_still_refuses_to_pad():
    """The system prompt asks for every variable, so an `incomplete` status
    means the model omitted one, and the parser does not fill in a short
    answer."""
    assert "Do not omit a variable" in r.SYS_SOLVE
    assert "every variable" in r.SYS_SOLVE
    short = ck.parse_assignment("Answer: x1=True, x2=False", 4)
    assert short.status == "incomplete" and short.assignment is None
    assert ck.parse_assignment("Answer: 101", 4).status == "incomplete"


# --------------------------------------------------------------------------
# 6. chat-template hazards
# --------------------------------------------------------------------------
class DropToolTok:
    """A template that drops tool turns, as Gemma's does."""

    def apply_chat_template(self, msgs, tokenize=False,
                            add_generation_prompt=True, **kw):
        keep = [m for m in msgs if m["role"] != "tool"]
        return "\n".join(f"<{m['role']}>{m['content']}" for m in keep) + "\n<model>"


class DropToolAndIpythonTok:
    def apply_chat_template(self, msgs, tokenize=False,
                            add_generation_prompt=True, **kw):
        keep = [m for m in msgs if m["role"] not in ("tool", "ipython")]
        return "\n".join(f"<{m['role']}>{m['content']}" for m in keep) + "\n<model>"


class DropEverythingTok:
    def apply_chat_template(self, msgs, tokenize=False,
                            add_generation_prompt=True, **kw):
        return "<model>"


class DropAssistantTok(HonestTok):
    def apply_chat_template(self, msgs, tokenize=False,
                            add_generation_prompt=True, **kw):
        keep = [m for m in msgs if m["role"] != "assistant"]
        return "\n".join(f"<{m['role']}>{m['content']}" for m in keep) + "\n<model>"


class TruncateTok:
    """A template that keeps only the first line of each turn, so a formula
    loses all but its first clause."""

    def apply_chat_template(self, msgs, tokenize=False,
                            add_generation_prompt=True, **kw):
        return "\n".join(f"<{m['role']}>{m['content'].splitlines()[0]}"
                         for m in msgs) + "\n<model>"


# Role ids the fake template emits and the fake encoder cannot recover from
# text, as with Mistral's tekken tokenizer.
ROLE_ID = {"system": 10, "user": 11, "assistant": 12, "tool": 13,
           "ipython": 14}


class IdsTok:
    """A tokenizer whose `apply_chat_template(tokenize=True)` ids are not
    reproduced by re-encoding the text.

    The ids encode the rendering they came from (the roles of the variant,
    whether `enable_thinking=False` was passed, and the length of the text),
    so a test can check that they belong to the same rendering the guards ran
    on.
    """

    drops: set = set()

    def apply_chat_template(self, msgs, tokenize=False,
                            add_generation_prompt=True, **kw):
        keep = [m for m in msgs if m["role"] not in self.drops]
        text = "\n".join(f"<{m['role']}>{m['content']}"
                         for m in keep) + "\n<model>"
        if not tokenize:
            return text
        think = [77] if kw.get("enable_thinking") is False else []
        return [1] + think + [ROLE_ID[m["role"]] for m in keep] + [len(text)]

    def encode(self, s, add_special_tokens=False):
        return [ord(c) % 251 for c in s]           # markers spelled out


class IdsDropToolTok(IdsTok):
    drops = {"tool"}


class RoundTripIdsTok(IdsTok):
    """A tokenizer whose re-encoded text reproduces the template's ids, so
    the renderer attaches no ids and the text path is used."""

    def apply_chat_template(self, msgs, tokenize=False,
                            add_generation_prompt=True, **kw):
        text = super().apply_chat_template(msgs, tokenize=False,
                                           add_generation_prompt=True)
        return self.encode(text) if tokenize else text


def test_engine_payload_ids_match_the_selected_rendering():
    """When text does not re-encode to the template's ids (Mistral's tekken
    tokenizer does not recover control tokens from text), the returned ids
    come from the same message variant and kwargs as the returned text."""
    p = r.prompt_for(INST, "U", candidate=CAND, channel="TOOL", fmt="t0")
    text = r.render_guarded(IdsTok(), p)
    ids = list(text.token_ids)
    assert ids[0] == 1 and ids[1] == 77                     # enable_thinking=False
    assert ids[2:-1] == [ROLE_ID[m["role"]] for m in p.messages]
    assert ids[-1] == len(text)

    text = r.render_guarded(IdsDropToolTok(), p)            # ipython variant
    ids = list(text.token_ids)
    assert ROLE_ID["tool"] not in ids
    assert ids[2:-1] == [ROLE_ID["ipython"] if m["role"] == "tool"
                         else ROLE_ID[m["role"]] for m in p.messages]
    assert ids[-1] == len(text) and p.shown in text


def test_no_engine_ids_when_the_text_round_trips():
    """No token ids are attached when the template text re-encodes to the
    template's own ids."""
    p = r.prompt_for(INST, "G")
    assert r.render_guarded(RoundTripIdsTok(), p).token_ids is None
    assert r.render_guarded(HonestTok(), p).token_ids is None


def test_score_continuations_extend_the_render_ids_not_the_text():
    """constraints_run._cont_tokens appends the continuation to the rendered
    prompt's token ids when it has them, so scoring sees the same prompt
    tokens as generation. Without ids it encodes the text as before."""
    import importlib.util
    import os
    import sys
    from pathlib import Path

    os.environ.setdefault("EI_MODEL", "Qwen/Qwen3-8B")
    repo = Path(__file__).resolve().parents[1]
    sys.path.insert(0, str(repo / "scripts"))
    spec = importlib.util.spec_from_file_location("constraints_run",
                                                  repo / "scripts/constraints_run.py")
    run = importlib.util.module_from_spec(spec)
    sys.modules["constraints_run"] = run
    spec.loader.exec_module(run)

    tok = IdsTok()
    p = r.prompt_for(INST, "U", candidate=CAND, channel="TOOL", fmt="t0")
    text = r.render_guarded(tok, p)
    ids, plen = run._cont_tokens(tok, text, "Answer: 1010")
    assert ids[:plen] == list(text.token_ids)
    assert ids[plen:] == tok.encode("Answer: 1010")

    plain = r.render_guarded(HonestTok(), p)                 # text path
    tt = RoundTripIdsTok()
    ids, plen = run._cont_tokens(tt, plain, "Answer: 1010")
    assert plen == len(tt.encode(plain))
    assert ids == tt.encode(plain + "Answer: 1010")


def test_honest_render_shows_everything():
    for p in _all_prompts(INST, CAND):
        text = r.render_guarded(HonestTok(), p)
        assert FORMULA in text or all(s in text for s in p.must_survive)
        if p.shown is not None:
            assert p.shown in text


def test_dropped_tool_turn_is_recovered():
    p = r.prompt_for(INST, "U", candidate=CAND, channel="TOOL", fmt="t0")
    assert p.shown in r.render_guarded(DropToolTok(), p)


def test_user_conversion_is_the_last_resort():
    p = r.prompt_for(INST, "U", candidate=CAND, channel="TOOL", fmt="t0")
    text = r.render_guarded(DropToolAndIpythonTok(), p)
    assert p.shown in text and "[tool output]" in text


def test_unrecoverable_template_raises():
    p = r.prompt_for(INST, "U", candidate=CAND, channel="TOOL", fmt="t0")
    with pytest.raises(r.ConstraintsRenderError, match="no chat rendering"):
        r.render_guarded(DropEverythingTok(), p)


def test_dropped_tool_call_turn_raises():
    """A rendering that shows the tool result without the assistant's tool
    call raises."""
    p = r.prompt_for(INST, "U", candidate=CAND, channel="TOOL", fmt="t0")
    with pytest.raises(r.ConstraintsRenderError, match="tool-call"):
        r.render_guarded(DropAssistantTok(), p)
    r.render_guarded(HonestTok(), p)


def test_truncated_formula_raises():
    """A rendering that keeps only the first line of the formula raises."""
    for p in (r.prompt_for(INST, "G"),
              r.prompt_for(INST, "C", candidate=CAND, probe="assignment")):
        with pytest.raises(r.ConstraintsRenderError, match="stimulus"):
            r.render_guarded(TruncateTok(), p)


def test_dropped_user_assignment_raises():
    class DropRefTok:
        def apply_chat_template(self, msgs, tokenize=False,
                                add_generation_prompt=True, **kw):
            body = next(m for m in msgs if m["role"] == "user")["content"]
            body = body.split("\n\n(For reference")[0]
            return f"<user>{body}\n<model>"

    p = r.prompt_for(INST, "U", candidate=CAND, channel="USER", fmt="u1")
    with pytest.raises(r.ConstraintsRenderError, match="shown assignment"):
        r.render_guarded(DropRefTok(), p)


def test_template_chrome_does_not_false_trigger_the_leak_guard():
    """Dates and numbers injected by a chat template, which are constant
    across conditions, do not raise. A planted value in the constructed
    messages still does."""

    class ChromeTok(HonestTok):
        def apply_chat_template(self, msgs, tokenize=False,
                                add_generation_prompt=True, **kw):
            base = super().apply_chat_template(msgs, tokenize=tokenize)
            return "<sys>Today Date: 26 Jul 2024\n" + base

    p = r.prompt_for(INST, "G")
    r.render_guarded(ChromeTok(), p)                        # chrome: no raise
    bad = _plant(p, "\n\nHint: " + r.render_assignment(INST.witness))
    with pytest.raises(r.ConstraintsRenderError, match="pair"):    # real leak: raises
        r.render_guarded(ChromeTok(), bad)


# --------------------------------------------------------------------------
# 7. API refusals + orchestrator integration
# --------------------------------------------------------------------------
def test_structural_refusals():
    with pytest.raises(ValueError, match="no candidate"):
        r.prompt_for(INST, "G", candidate=CAND)
    with pytest.raises(ValueError, match="probe"):
        r.prompt_for(INST, "C", candidate=CAND)
    with pytest.raises(ValueError, match="needs the clause"):
        r.prompt_for(INST, "C", candidate=CAND, probe="clause_violated")
    with pytest.raises(ValueError, match="takes no clause"):
        r.prompt_for(INST, "C", candidate=CAND, probe="assignment",
                     clause=FIX_CLAUSES[0])
    with pytest.raises(ValueError, match="channel"):
        r.prompt_for(INST, "U", candidate=CAND)
    with pytest.raises(ValueError, match="not a USER format"):
        r.prompt_for(INST, "U", candidate=CAND, channel="USER", fmt="t0")
    with pytest.raises(ValueError, match="supplied candidate"):
        r.prompt_for(INST, "U", channel="USER", fmt="u1")
    with pytest.raises(ValueError, match="unknown task"):
        r.prompt_for(INST, "X")
    with pytest.raises(ValueError, match="want 4"):
        r.build_messages(clauses=FIX_CLAUSES, n_vars=4, task="C",
                         assignment=(True, False), probe="assignment")


def test_renders_every_orchestrated_trial_plan():
    """Every constraints trial plan the orchestrator builds renders under the
    full guard set, with the C clause taken from the plan's ctx."""
    from evidence_integration import orchestration as o

    data = (POOL_I, POOL_C)
    by_idx = {i.idx: i for i in POOL_I}
    by_cid = {(c.instance_idx, "".join("1" if x else "0" for x in c.assignment)): c
              for c in POOL_C}
    kw = {"model": "m", "family": "f", "corpus": "test"}
    plans = (o.build_g_trials("sat1", data, **kw)
             + o.build_c_trials("sat1", data, probes=r.PROBES, **kw)
             + o.build_u_trials("sat1", data, **kw,
                                formats={"USER": tuple(r.USER_FORMATS),
                                         "TOOL": tuple(r.TOOL_FORMATS)}))
    assert len(plans) > 100
    for plan in plans:
        spec, ctx = plan.spec, plan.ctx
        inst = by_idx[int(spec["item"])]
        cand = None
        if spec.get("candidate_id") is not None:
            cand = by_cid[(inst.idx, spec["candidate_id"].split("#")[0])]
        p = r.prompt_for(inst, spec["task"], candidate=cand,
                         clause=ctx.get("clause"), probe=spec.get("probe"),
                         channel=spec.get("channel"), fmt=spec.get("format"))
        r.assert_no_record_leak(p, inst, cand)
        text = r.render_guarded(HonestTok(), p)
        if spec.get("shown") is not None:
            # the schema's `shown` slot holds the candidate as a bit string;
            # the prompt shows that assignment in the canonical named format
            assert p.shown == r.render_assignment(
                tuple(ch == "1" for ch in spec["shown"]))
            assert p.shown in text


def test_whole_corpus_smoke_under_every_guard():
    for inst in POOL_I:
        for cand in POOL_BY_INST[inst.idx]:
            for p in _all_prompts(inst, cand):
                r.assert_prompt_guards(p)
                r.assert_no_record_leak(p, inst, cand)
                r.render_guarded(HonestTok(), p)

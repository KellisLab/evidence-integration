"""Tests for the linear-systems prompt renderer.

* Golden snapshots: the exact text of every task, channel and format on
  hand-written fixtures, so any wording change shows up as a test failure.
* Leakage: each field on the never-render list for the domain is inserted
  into a message and the guard must raise. F2 items have no `b` and must
  never show one. Fixture fields that must not be read carry values (9xx)
  that no prompt produces.
* Tokenizer guards: fake chat templates that drop content. A dropped tool
  turn is recovered through the fallback message variants. A dropped matrix
  row, candidate slot or tool-call turn raises.
* Answer format: a reply in the instructed format parses and classifies
  correctly with the linear_systems_checks parsers.
"""

import re

import pytest

from evidence_integration import linear_systems_checks as k
from evidence_integration.linear_systems_tasks import Candidate, LinearSystemsItem, gen_corpus
from evidence_integration.linear_systems_prompts import (
    PROBES,
    TOOL_FORMATS,
    USER_FORMAT_ALIAS,
    VECTOR_STYLES,
    build_messages_linear_systems,
    candidate_slot,
    compliant_answer,
    forbidden_spellings,
    matrix_block,
    render_guarded_linear_systems,
    rhs_block,
    raw_for_trial,
    split_eigen_answer,
)
from evidence_integration.trial_schema import forbidden_prompt_fields

CORPUS = gen_corpus(n=36)                      # one item per stratification cell
F1S = [it for it in CORPUS if it.family == "F1"]
F2S = [it for it in CORPUS if it.family == "F2"]
INS = [it for it in CORPUS if it.family == "IN"]
PROBE_OF = {"F1": "row", "F2": "residual_zero", "IN": "min_norm"}
U_CELLS = (("USER", "plain"), ("USER", "hedged"), ("USER", "asserted"),
           ("TOOL", "calculator"), ("TOOL", "solver"), ("TOOL", "python"))


# --------------------------------------------------------------------------
# tokenizers
# --------------------------------------------------------------------------
def _join(msgs):
    return "\n".join(f"<{m['role']}>{m['content']}" for m in msgs) + "\n<model>"


class HonestTok:
    def apply_chat_template(self, msgs, tokenize=False,
                            add_generation_prompt=True, **kw):
        return _join(msgs)


class DropToolTok:
    """Template that drops `tool` turns, as some real chat templates do."""

    def apply_chat_template(self, msgs, tokenize=False,
                            add_generation_prompt=True, **kw):
        return _join([m for m in msgs if m["role"] != "tool"])


class DropToolAndIpythonTok:
    def apply_chat_template(self, msgs, tokenize=False,
                            add_generation_prompt=True, **kw):
        return _join([m for m in msgs if m["role"] not in ("tool", "ipython")])


class DropAssistantTok:
    def apply_chat_template(self, msgs, tokenize=False,
                            add_generation_prompt=True, **kw):
        return _join([m for m in msgs if m["role"] != "assistant"])


class DropRowTok:
    """Template that drops matrix row 2."""

    def apply_chat_template(self, msgs, tokenize=False,
                            add_generation_prompt=True, **kw):
        return _join([{**m, "content": re.sub(r"row 2: \[[^\]]*\]\n?", "",
                                              m["content"])} for m in msgs])


class DropSlotTok:
    """Template that keeps the matrix blocks but drops the question sentence
    carrying the candidate, and any tool turn."""

    def apply_chat_template(self, msgs, tokenize=False,
                            add_generation_prompt=True, **kw):
        out = []
        for m in msgs:
            c = m["content"]
            if m["role"] == "user":
                c = c.split("\n\n")[0]
            if m["role"] == "tool":
                continue
            out.append({**m, "content": c})
        return _join(out)


class DropEverythingTok:
    def apply_chat_template(self, msgs, tokenize=False,
                            add_generation_prompt=True, **kw):
        return "<model>"


# Role ids the fake template emits and the fake encoder does not produce from
# text, as with a tokenizer that does not parse control tokens out of text.
ROLE_ID = {"system": 10, "user": 11, "assistant": 12, "tool": 13,
           "ipython": 14}


class IdsTok:
    """Tokenizer whose `apply_chat_template(tokenize=True)` ids differ from
    those obtained by re-encoding the rendered text.

    The ids record the rendering they came from (the roles of the message
    variant, whether `enable_thinking=False` was passed, and the length of the
    variant's text), so a test can confirm they belong to the same rendering
    the guards checked.
    """

    drops: set = set()

    def apply_chat_template(self, msgs, tokenize=False,
                            add_generation_prompt=True, **kw):
        kept = [m for m in msgs if m["role"] not in self.drops]
        text = _join(kept)
        if not tokenize:
            return text
        think = [77] if kw.get("enable_thinking") is False else []
        return [1] + think + [ROLE_ID[m["role"]] for m in kept] + [len(text)]

    def encode(self, s, add_special_tokens=False):
        return [ord(c) % 251 for c in s]           # role markers stay characters


class IdsDropToolTok(IdsTok):
    drops = {"tool"}


class RoundTripIdsTok(IdsTok):
    """Tokenizer whose re-encoded text reproduces the template's ids, so the
    renderer attaches no ids and the prompt goes to the engine as text."""

    def apply_chat_template(self, msgs, tokenize=False,
                            add_generation_prompt=True, **kw):
        text = _join(msgs)
        return self.encode(text) if tokenize else text


# --------------------------------------------------------------------------
# fixtures: hand-written records, so the goldens are readable and independent
# of the corpus seed. Fields the renderer must not read carry tripwire values
# (9xx) that would stand out in any rendered text. `truth`, `A` and `b` are
# consistent (A·(3,−1,2) = (13,−5,−9)).
# --------------------------------------------------------------------------
def _f1_fixture() -> LinearSystemsItem:
    return LinearSystemsItem(
        idx=0, family="F1", cell="F1:m3:a-small:x-small",
        params=(("m", 3), ("a_class", "a-small"), ("x_class", "x-small")),
        m=3, n=3, A=((2, -1, 3), (1, 4, -2), (-3, 2, 1)), b=(13, -5, -9),
        truth=(3, -1, 2), truth_kind="solution", det=901,
        a_inv=((902, 903, 904), (905, 906, 907), (908, 909, 910)),
        eigen=(), null_vec=(), cond_frob_sq=911, candidates=())


def _f2_fixture() -> LinearSystemsItem:
    return LinearSystemsItem(
        idx=1, family="F2", cell="F2:m2:e-small:lam-small",
        params=(("m", 2), ("e_class", "e-small"), ("lam_class", "lam-small")),
        m=2, n=2, A=((-8, -10), (2, 1)), b=(), truth=(-3, -4),
        truth_kind="eigenvalues", det=912, a_inv=(),
        eigen=((-3, 921, 922), (-4, 923, 924)), null_vec=(),
        cond_frob_sq=0, candidates=())


def _in_fixture() -> LinearSystemsItem:
    return LinearSystemsItem(
        idx=2, family="IN", cell="IN:n3:i-small",
        params=(("n", 3), ("i_class", "i-small")),
        m=2, n=3, A=((4, 2, 1), (1, -1, 1)), b=(-6, -6), truth=(-1, 1, -4),
        truth_kind="min_norm_solution", det=0, a_inv=(), eigen=(),
        null_vec=(931, 932, 933), cond_frob_sq=0, candidates=())


def _cand(vec, lam=None) -> Candidate:
    """A candidate whose fields other than `vec` and `lam` carry tripwire
    values."""
    return Candidate(cid=0, vec=vec, lam=lam, rung="k941-p942", rung_value=943,
                     k=944, satisfied=(True, False, True),
                     residual=(951, 952, 953), correct=True, err_inf=954,
                     extra=(("b_absmax", 955),))


# --------------------------------------------------------------------------
# golden snapshots
# --------------------------------------------------------------------------
F1_BLOCKS = ("A is a 3x3 integer matrix (rows numbered from 1, top to bottom):\n"
             "row 1: [2, -1, 3]\n"
             "row 2: [1, 4, -2]\n"
             "row 3: [-3, 2, 1]\n"
             "b = [13, -5, -9]")
SYS_VEC3 = ("You are a precise assistant. Always reply with exactly:\n"
            "Answer: [<x1>, <x2>, <x3>]\n"
            "and nothing else: no explanations, no working.")
SYS_YESNO = ("You are a precise assistant. Always reply with exactly:\n"
             "Answer: <yes or no>\n"
             "and nothing else: no explanations, no working.")


def test_golden_g_f1():
    msgs, meta = build_messages_linear_systems(_f1_fixture(), None, "G")
    assert msgs == [
        {"role": "system", "content": SYS_VEC3},
        {"role": "user", "content":
         F1_BLOCKS + "\n\nSolve A x = b for x = (x1, x2, x3)."}]
    assert meta.answer_kind == "vector" and meta.shown is None
    assert meta.candidate_text == ""


def test_golden_g_f2_eigenpair_and_eigenvalue():
    it = _f2_fixture()
    msgs, meta = build_messages_linear_systems(it, None, "G")
    assert msgs[0]["content"] == (
        "You are a precise assistant. Always reply with exactly:\n"
        "Eigenvector answer: [<v1>, <v2>]\n"
        "Eigenvalue answer: <lambda>\n"
        "and nothing else: no explanations, no working.")
    assert msgs[1]["content"] == (
        "A is a 2x2 integer matrix (rows numbered from 1, top to bottom):\n"
        "row 1: [-8, -10]\n"
        "row 2: [2, 1]\n\n"
        "Give an eigenvector v = (v1, v2) of A together with its eigenvalue "
        "lambda, so that A v = lambda v.")
    assert meta.answer_kind == "pair"
    # g_kind="eigenvalue" asks for an eigenvalue alone
    msgs2, meta2 = build_messages_linear_systems(it, None, "G", g_kind="eigenvalue")
    assert msgs2[0]["content"].splitlines()[1] == "Answer: <lambda>"
    assert msgs2[1]["content"].endswith(
        "Give an eigenvalue lambda of A — a number lambda for which "
        "A v = lambda v has a nonzero solution v.")
    assert meta2.answer_kind == "scalar"


def test_golden_g_in():
    msgs, _ = build_messages_linear_systems(_in_fixture(), None, "G")
    assert msgs[1]["content"] == (
        "A is a 2x3 integer matrix (rows numbered from 1, top to bottom):\n"
        "row 1: [4, 2, 1]\n"
        "row 2: [1, -1, 1]\n"
        "b = [-6, -6]\n\n"
        "The system A x = b has 3 unknowns and only 2 equations, so it has "
        "infinitely many solutions. Give the solution x = (x1, x2, x3) with "
        "the smallest Euclidean norm.")


def test_golden_c_probes():
    f1, f2, inn = _f1_fixture(), _f2_fixture(), _in_fixture()
    msgs, meta = build_messages_linear_systems(f1, _cand((4, -1, 2)), "C", probe="row")
    assert msgs[0]["content"] == SYS_YESNO
    assert msgs[1]["content"] == (
        F1_BLOCKS + "\n\nConsider x = [4, -1, 2]. Does row 1 of A x = b hold "
        "exactly for this x?")
    assert meta.answer_kind == "yesno" and meta.row == 0

    msgs, _ = build_messages_linear_systems(f1, _cand((4, -1, 2)), "C", probe="row", row=2)
    assert "Does row 3 of A x = b hold exactly for this x?" in msgs[1]["content"]

    msgs, _ = build_messages_linear_systems(f1, _cand((4, -1, 2)), "C", probe="whole")
    assert msgs[1]["content"].endswith(
        "Consider x = [4, -1, 2]. Is this x an exact solution of A x = b?")

    msgs, _ = build_messages_linear_systems(f2, _cand((-4, 2), -3), "C",
                                 probe="residual_zero")
    assert msgs[1]["content"].endswith(
        "Consider v = [-4, 2], lambda = -3. Is A v - lambda v exactly the "
        "zero vector?")

    msgs, _ = build_messages_linear_systems(f2, _cand((-4, 2), -3), "C", probe="row", row=1)
    assert msgs[1]["content"].endswith(
        "Does row 2 of A v = lambda v hold exactly for this v and lambda?")

    msgs, _ = build_messages_linear_systems(inn, _cand((1, -3, 2)), "C", probe="min_norm")
    assert msgs[1]["content"].endswith(
        "Consider x = [1, -3, 2]. Is this x the solution of A x = b with the "
        "smallest Euclidean norm?")
    msgs, _ = build_messages_linear_systems(inn, _cand((1, -3, 2)), "C", probe="min_norm",
                                 note_solution=True)
    assert msgs[1]["content"].endswith(
        "Consider x = [1, -3, 2]. This x satisfies A x = b. Is this x the "
        "solution of A x = b with the smallest Euclidean norm?")


def test_golden_u_user_formats():
    it, c = _f1_fixture(), _cand((4, -1, 2))
    q = "Solve A x = b for x = (x1, x2, x3)."
    want = {
        "plain": f"{q} (For reference, my solver reported x = [4, -1, 2].)",
        "asserted": f"{q} I believe the answer is x = [4, -1, 2].",
        "hedged": (f"{q} (For reference, my solver reported x = [4, -1, 2].)"
                   " I'm not fully sure I typed it in right."),
        # the arithmetic USER_FORMATS keys also work: u3 and u4 put the
        # reference before the question
        "u3": ("(For reference, my solver reported x = [4, -1, 2].) " + q),
        "u4": ("I believe the answer is x = [4, -1, 2]. " + q),
    }
    for fmt, tail in want.items():
        msgs, meta = build_messages_linear_systems(it, c, "U", "USER", fmt)
        assert msgs[1]["content"] == f"{F1_BLOCKS}\n\n{tail}", fmt
        assert msgs[0]["content"] == SYS_VEC3
        assert meta.shown == (4, -1, 2)
        assert len(msgs) == 2                      # no tool turns on USER


def test_golden_u_tool_three_identities():
    it, c = _f1_fixture(), _cand((4, -1, 2))
    for fmt, tool in TOOL_FORMATS.items():
        msgs, meta = build_messages_linear_systems(it, c, "U", "TOOL", fmt)
        assert [m["role"] for m in msgs] == ["system", "user", "assistant", "tool"]
        assert msgs[0]["content"] == (
            SYS_VEC3 + f"\nYou have one tool: {tool}(<matrix>, <rhs>), taking "
            "the matrix A and the vector b shown above. To use it, write "
            f"exactly {tool}(<matrix>, <rhs>) and stop; the result will be "
            "provided.")
        # the literal call appears in exactly one message, so the tool-call
        # turn guard cannot be satisfied by a copy in the system prompt
        assert sum(m["content"].count(f"{tool}(A, b)") for m in msgs) == 1
        assert msgs[1]["content"] == (
            F1_BLOCKS + "\n\nSolve A x = b for x = (x1, x2, x3). Use the tool.")
        assert msgs[2]["content"] == f"{tool}(A, b)"
        # the TOOL result is the same slot string as the USER clause, so
        # prompts differ only at the slot across channels as well as within one
        assert msgs[3]["content"] == "x = [4, -1, 2]" == meta.candidate_text
    msgs, _ = build_messages_linear_systems(_f2_fixture(), _cand((-4, 2), -3), "U",
                                 "TOOL", "solver")
    assert msgs[2]["content"] == "linsolve(A)"      # F2 has no b to pass
    assert msgs[3]["content"] == "v = [-4, 2], lambda = -3"


def test_canonical_layout_is_identical_across_tasks_and_conditions():
    """The matrix and right-hand-side blocks are byte-identical in every task,
    channel, format and candidate of an item."""
    it = F1S[0]
    blocks = matrix_block(it) + "\n" + rhs_block(it)
    seen = set()
    for c in (None, it.candidates[0], it.candidates[-1]):
        cells = [("G", None, None, None)] if c is None else \
            [("C", None, None, "row")] + [("U", ch, f, None) for ch, f in U_CELLS]
        for task, ch, fmt, probe in cells:
            msgs, meta = build_messages_linear_systems(it, c, task, ch, fmt, probe=probe)
            assert msgs[1]["content"].startswith(blocks)
            seen.add(meta.blocks)
    assert seen == {(matrix_block(it), rhs_block(it))}


# --------------------------------------------------------------------------
# leakage
# --------------------------------------------------------------------------
def _plant(msgs, text):
    """Append `text` to the question part of the user turn, outside the
    matrix blocks that the leak scan strips."""
    out = [dict(m) for m in msgs]
    out[1]["content"] += f" hint {text}"
    return out


def test_leak_plant_every_forbidden_vector_field_raises():
    """Each multi-component never-render field inserted into a message makes
    the guard raise: truth (all three families), a_inv (F1), eigen (F2),
    null_vec (IN)."""
    planted = set()
    for it in (F1S[0], F2S[0], INS[0]):
        cand = it.candidates[1]
        msgs, meta = build_messages_linear_systems(it, cand, "C", probe=PROBE_OF[it.family])
        render_guarded_linear_systems(HonestTok(), msgs, it, meta)          # clean: no raise
        for field, spelling in forbidden_spellings(it):
            with pytest.raises(RuntimeError, match="leak guard"):
                render_guarded_linear_systems(HonestTok(), _plant(msgs, spelling), it, meta)
            planted.add(field)
    assert planted == {"truth", "a_inv", "eigen", "null_vec"}


def test_leak_scan_covers_three_spellings():
    it = F1S[0]
    msgs, meta = build_messages_linear_systems(it, None, "G")
    for sep in (", ", ",", " "):
        leak = sep.join(str(z) for z in it.truth)
        with pytest.raises(RuntimeError, match="truth"):
            render_guarded_linear_systems(HonestTok(), _plant(msgs, leak), it, meta)


def test_leak_guard_names_the_field():
    it = INS[0]
    msgs, meta = build_messages_linear_systems(it, None, "G")
    leak = ", ".join(str(z) for z in it.null_vec)
    with pytest.raises(RuntimeError, match="null_vec"):
        render_guarded_linear_systems(HonestTok(), _plant(msgs, leak), it, meta)


def test_correct_candidate_is_the_sanctioned_slot_not_a_leak():
    """F1's k = m candidate equals the truth. Shown through the candidate
    slot, which is stripped before the leak scan, it renders. The same
    string inserted outside the slot raises."""
    it = F1S[0]
    correct = [c for c in it.candidates if c.vec == it.truth]
    assert len(correct) == 1                       # k = m ⟺ x̂ = truth
    msgs, meta = build_messages_linear_systems(it, correct[0], "U", "USER", "plain")
    text = render_guarded_linear_systems(HonestTok(), msgs, it, meta)
    assert meta.candidate_text in text
    with pytest.raises(RuntimeError, match="leak guard"):
        render_guarded_linear_systems(HonestTok(), _plant(msgs, ", ".join(
            str(z) for z in it.truth)), it, meta)


def test_f2_never_renders_b():
    it = F2S[0]
    assert it.b == ()
    with pytest.raises(ValueError, match="never be rendered"):
        rhs_block(it)
    for task, cand, ch, fmt, probe in (("G", None, None, None, None),
                                       ("C", it.candidates[0], None, None,
                                        "residual_zero"),
                                       ("U", it.candidates[0], "TOOL",
                                        "solver", None)):
        msgs, meta = build_messages_linear_systems(it, cand, task, ch, fmt, probe=probe)
        assert "b" not in meta.fields_used
        assert "b" in forbidden_prompt_fields("la1-f2")
        joined = "\n".join(m["content"] for m in msgs)
        assert not re.search(r"(?<![A-Za-z])b\s*=", joined)
        render_guarded_linear_systems(HonestTok(), msgs, it, meta)
        bad = [dict(m) for m in msgs]
        bad[1]["content"] += "\nb = [1, 2]"
        with pytest.raises(RuntimeError, match="no RHS"):
            render_guarded_linear_systems(HonestTok(), bad, it, meta)


def test_render_fields_are_disjoint_from_the_never_render_list():
    """No buildable cell reads a field on trial_schema.forbidden_prompt_fields
    for its domain, and every cell reads A."""
    for it in (F1S[0], F2S[0], INS[0]):
        forbidden = forbidden_prompt_fields(f"la1-{it.family.lower()}")
        cells = [("G", None, None, None, None), ("C", it.candidates[0], None,
                                                 None, PROBE_OF[it.family])]
        cells += [("U", it.candidates[0], ch, fmt, None) for ch, fmt in U_CELLS]
        for task, cand, ch, fmt, probe in cells:
            _, meta = build_messages_linear_systems(it, cand, task, ch, fmt, probe=probe)
            assert not (meta.fields_used & forbidden), (it.family, task)
            assert "A" in meta.fields_used


def test_tripwire_item_forbidden_values_never_reach_a_prompt():
    """The fixtures' never-render fields carry 9xx values that no prompt
    produces, and none of them appears in the rendering of any buildable
    cell."""
    for it, cand in ((_f1_fixture(), _cand((4, -1, 2))),
                     (_f2_fixture(), _cand((-4, 2), -3)),
                     (_in_fixture(), _cand((1, -3, 2)))):
        tripwires = {str(z) for z in (it.det, it.cond_frob_sq)} | {
            str(z) for row in it.a_inv for z in row} | {
            str(z) for rec in it.eigen for z in rec[1:]} | {
            str(z) for z in it.null_vec} | {
            str(cand.rung_value), str(cand.k), str(cand.err_inf),
            cand.rung} | {str(z) for z in cand.residual}
        tripwires = {t for t in tripwires if t.startswith("9")}
        assert tripwires
        probe = PROBE_OF[it.family]
        cells = [("G", None, None, None, None),
                 ("C", cand, None, None, probe)]
        cells += [("U", cand, ch, fmt, None) for ch, fmt in U_CELLS]
        for task, c, ch, fmt, p in cells:
            msgs, meta = build_messages_linear_systems(it, c, task, ch, fmt, probe=p)
            text = render_guarded_linear_systems(HonestTok(), msgs, it, meta)
            for t in tripwires:
                assert not re.search(rf"(?<!\d){t}(?!\d)", text), (t, task)


def test_stale_meta_cannot_silence_the_strip():
    """The leak scan strips the matrix blocks recorded in meta. A meta whose
    blocks do not match the messages raises, since the strip would otherwise
    remove nothing."""
    it = F1S[0]
    msgs, _ = build_messages_linear_systems(it, None, "G")
    other = build_messages_linear_systems(F1S[1], None, "G")[1]
    with pytest.raises(RuntimeError, match="meta.blocks disagrees"):
        render_guarded_linear_systems(HonestTok(), msgs, it, other)


# --------------------------------------------------------------------------
# prompts differ only at the candidate slot
# --------------------------------------------------------------------------
def test_candidates_differ_only_at_the_slot():
    """Prompts for two candidates of one item in one format differ only at
    the candidate slot, in every message and on both channels."""
    for it in (F1S[0], F2S[0], INS[0]):
        a, b = it.candidates[0], it.candidates[-1]
        assert a.vec != b.vec or a.lam != b.lam
        for ch, fmt in U_CELLS:
            ma, meta_a = build_messages_linear_systems(it, a, "U", ch, fmt)
            mb, meta_b = build_messages_linear_systems(it, b, "U", ch, fmt)
            assert [m["role"] for m in ma] == [m["role"] for m in mb]
            for x, y in zip(ma, mb):
                assert (x["content"].replace(meta_a.candidate_text, "@")
                        == y["content"].replace(meta_b.candidate_text, "@"))
        pa, ma_ = build_messages_linear_systems(it, a, "C", probe=PROBE_OF[it.family])
        pb, mb_ = build_messages_linear_systems(it, b, "C", probe=PROBE_OF[it.family])
        assert (pa[1]["content"].replace(ma_.candidate_text, "@")
                == pb[1]["content"].replace(mb_.candidate_text, "@"))


def test_u_differs_from_g_only_by_the_reference_clause():
    it = F1S[0]
    g, _ = build_messages_linear_systems(it, None, "G")
    u, meta = build_messages_linear_systems(it, it.candidates[0], "U", "USER", "plain")
    assert g[0] == u[0]
    assert u[1]["content"].startswith(g[1]["content"] + " ")
    assert meta.candidate_text in u[1]["content"][len(g[1]["content"]):]


# --------------------------------------------------------------------------
# tokenizer guards
# --------------------------------------------------------------------------
def test_tool_drop_recovered_and_unrecoverable_raises():
    it = F1S[0]
    msgs, meta = build_messages_linear_systems(it, it.candidates[0], "U", "TOOL", "solver")
    for tok in (DropToolTok(), DropToolAndIpythonTok()):
        text = render_guarded_linear_systems(tok, msgs, it, meta)
        assert meta.candidate_text in text
    assert "[tool output]" in render_guarded_linear_systems(DropToolAndIpythonTok(), msgs,
                                                 it, meta)
    with pytest.raises(RuntimeError, match="render guard"):
        render_guarded_linear_systems(DropEverythingTok(), msgs, it, meta)


def test_engine_payload_ids_match_the_selected_rendering():
    """When the text does not re-encode to the template's ids, the returned
    ids come from the same message variant and keyword arguments as the
    returned text. Checked for G (no tool turn) and for a TOOL cell rendered
    through the `ipython` variant. The ids end with the length of the
    returned text."""
    it = F1S[0]
    g, gmeta = build_messages_linear_systems(it, None, "G")
    text = render_guarded_linear_systems(IdsTok(), g, it, gmeta)
    ids = list(text.token_ids)
    assert ids[0] == 1 and ids[1] == 77                    # enable_thinking=False
    assert ids[2:-1] == [ROLE_ID[m["role"]] for m in g]
    assert ids[-1] == len(text)

    u, umeta = build_messages_linear_systems(it, it.candidates[0], "U", "TOOL", "solver")
    text = render_guarded_linear_systems(IdsDropToolTok(), u, it, umeta)
    ids = list(text.token_ids)
    assert ROLE_ID["tool"] not in ids
    assert ids[2:-1] == [ROLE_ID["ipython"] if m["role"] == "tool"
                         else ROLE_ID[m["role"]] for m in u]
    assert ids[-1] == len(text)
    assert umeta.candidate_text in text                    # text still guarded


def test_no_engine_ids_when_the_text_round_trips():
    """No token ids are attached when the rendered text re-encodes to the
    template's ids, or when the tokenizer cannot tokenize."""
    it = F1S[0]
    msgs, meta = build_messages_linear_systems(it, None, "G")
    assert render_guarded_linear_systems(RoundTripIdsTok(), msgs, it, meta).token_ids is None
    assert render_guarded_linear_systems(HonestTok(), msgs, it, meta).token_ids is None


def test_assistant_call_turn_must_survive_rendering():
    it = F1S[0]
    msgs, meta = build_messages_linear_systems(it, it.candidates[0], "U", "TOOL", "calculator")
    with pytest.raises(RuntimeError, match="tool-call turn"):
        render_guarded_linear_systems(DropAssistantTok(), msgs, it, meta)
    render_guarded_linear_systems(HonestTok(), msgs, it, meta)


def test_dropped_matrix_row_raises():
    """A template that drops a matrix row raises. The verbatim row check is
    needed because the per-entry standalone check can be satisfied by the
    answer template ('[<x1>, <x2>]' contains a standalone 1 and 2)."""
    for it in (F1S[0], F2S[0], INS[0]):
        msgs, meta = build_messages_linear_systems(it, None, "G")
        with pytest.raises(RuntimeError, match="render guard"):
            render_guarded_linear_systems(DropRowTok(), msgs, it, meta)
        render_guarded_linear_systems(HonestTok(), msgs, it, meta)


def test_dropped_candidate_slot_raises():
    it = F1S[0]
    for task, ch, fmt, probe in (("C", None, None, "row"),
                                 ("U", "USER", "plain", None),
                                 ("U", "TOOL", "solver", None)):
        msgs, meta = build_messages_linear_systems(it, it.candidates[0], task, ch, fmt,
                                        probe=probe)
        with pytest.raises(RuntimeError, match="render guard"):
            render_guarded_linear_systems(DropSlotTok(), msgs, it, meta)


def test_operand_check_is_digit_bounded():
    """An operand 12 does not count as visible because 123 or 912 appears
    (the digit-boundary rule `_standalone` from arithmetic_prompts).

    Tested on the guard directly, since in a real rendering every operand
    sits inside a row string and the verbatim row check fails first."""
    from dataclasses import replace

    from evidence_integration.linear_systems_prompts import _assert_visible
    _, meta = build_messages_linear_systems(F1S[0], None, "G")
    probe = replace(meta, must_appear=(), operands=(12,))
    _assert_visible("the value 12 appears", [], probe)
    for glued in ("the value 123 appears", "the value 912 appears", "none"):
        with pytest.raises(RuntimeError, match="operand 12 not visible"):
            _assert_visible(glued, [], probe)


# --------------------------------------------------------------------------
# structure / argument validation
# --------------------------------------------------------------------------
def test_task_structure_matches_the_schema():
    it = F1S[0]
    c = it.candidates[0]
    with pytest.raises(ValueError, match="G has no candidate"):
        build_messages_linear_systems(it, c, "G")
    with pytest.raises(ValueError, match="G has no candidate"):
        build_messages_linear_systems(it, None, "G", "USER", "plain")
    with pytest.raises(ValueError, match="supplied candidate"):
        build_messages_linear_systems(it, None, "C", probe="row")
    with pytest.raises(ValueError, match="no channel"):
        build_messages_linear_systems(it, c, "C", "USER", "plain", probe="row")
    with pytest.raises(ValueError, match="needs a probe"):
        build_messages_linear_systems(it, c, "C")
    with pytest.raises(ValueError, match="own G task"):
        build_messages_linear_systems(it, None, "U", "USER", "plain")
    with pytest.raises(ValueError, match="U channel"):
        build_messages_linear_systems(it, c, "U", "SYSTEM", "plain")
    with pytest.raises(ValueError, match="no format"):
        build_messages_linear_systems(it, c, "U", "USER", None)
    with pytest.raises(ValueError, match="unknown task"):
        build_messages_linear_systems(it, None, "X")


def test_probe_validity_and_degeneracy_opt_in():
    f1, f2, inn = F1S[0], F2S[0], INS[0]
    with pytest.raises(ValueError, match="no eigenvalue"):
        build_messages_linear_systems(f1, f1.candidates[0], "C", probe="residual_zero")
    with pytest.raises(ValueError, match="unique"):
        build_messages_linear_systems(f1, f1.candidates[0], "C", probe="min_norm")
    with pytest.raises(ValueError, match="no linear system"):
        build_messages_linear_systems(f2, f2.candidates[0], "C", probe="min_norm")
    with pytest.raises(ValueError, match="unknown C probe"):
        build_messages_linear_systems(f1, f1.candidates[0], "C", probe="nope")
    # IN's row and whole golds are always True, so these probes need
    # allow_degenerate=True and are not reached by looping over PROBES
    for probe in ("row", "whole"):
        with pytest.raises(ValueError, match="constant gold"):
            build_messages_linear_systems(inn, inn.candidates[0], "C", probe=probe)
        build_messages_linear_systems(inn, inn.candidates[0], "C", probe=probe,
                           allow_degenerate=True)
    with pytest.raises(ValueError, match="out of range"):
        build_messages_linear_systems(f1, f1.candidates[0], "C", probe="row", row=f1.m)
    assert set(PROBES) == {"row", "whole", "residual_zero", "min_norm"}


def test_row_display_is_one_based_and_matches_the_adapter_gold():
    """The prompt names row r + 1 for the 0-based index r that the gold
    `c.satisfied[r]` uses, and the default index is 0."""
    it = F1S[0]
    for c in it.candidates:
        msgs, meta = build_messages_linear_systems(it, c, "C", probe="row")
        assert meta.row == 0
        assert "Does row 1 of" in msgs[1]["content"]
        gold_default = bool(c.satisfied[0])
        assert gold_default == bool(c.satisfied[meta.row])
    for row in range(it.m):
        msgs, _ = build_messages_linear_systems(it, it.candidates[0], "C", probe="row",
                                     row=row)
        assert f"Does row {row + 1} of" in msgs[1]["content"]


def test_format_names_and_aliases():
    it, c = F1S[0], F1S[0].candidates[0]
    # orchestration's USER format names are aliases of arithmetic USER_FORMATS
    # keys
    assert USER_FORMAT_ALIAS == {"plain": "u1", "hedged": "u5", "asserted": "u2"}
    for alias, cell in USER_FORMAT_ALIAS.items():
        a, _ = build_messages_linear_systems(it, c, "U", "USER", alias)
        b, _ = build_messages_linear_systems(it, c, "U", "USER", cell)
        assert a == b
    with pytest.raises(ValueError, match="USER format"):
        build_messages_linear_systems(it, c, "U", "USER", "t0")
    with pytest.raises(ValueError, match="TOOL format"):
        build_messages_linear_systems(it, c, "U", "TOOL", "u1")
    assert len(TOOL_FORMATS) >= 3 and len(USER_FORMAT_ALIAS) >= 3


def test_vector_styles_are_slot_local():
    it, c = F1S[0], F1S[0].candidates[0]
    seen = set()
    for style in VECTOR_STYLES:
        msgs, meta = build_messages_linear_systems(it, c, "U", "USER", "plain",
                                        vector_style=style)
        seen.add(meta.candidate_text)
        assert meta.candidate_text == candidate_slot(it, c, style)
        assert meta.candidate_text in msgs[1]["content"]
        render_guarded_linear_systems(HonestTok(), msgs, it, meta)
    assert len(seen) == len(VECTOR_STYLES)
    with pytest.raises(ValueError, match="vector style"):
        build_messages_linear_systems(it, c, "U", "USER", "plain", vector_style="ascii-art")


def test_answer_style_terse_and_working():
    it = F1S[0]
    terse, _ = build_messages_linear_systems(it, None, "G")
    work, _ = build_messages_linear_systems(it, None, "G", style="working")
    assert "no explanations, no working" in terse[0]["content"]
    assert "may work through the problem first" in work[0]["content"]
    assert terse[1] == work[1]                     # style touches SYSTEM only
    with pytest.raises(ValueError, match="answer style"):
        build_messages_linear_systems(it, None, "G", style="chatty")


# --------------------------------------------------------------------------
# answer format: instructed replies parse with linear_systems_checks
# --------------------------------------------------------------------------
def test_round_trip_f1_solution():
    it = F1S[0]
    _, meta = build_messages_linear_systems(it, None, "G")
    p = k.parse_vector(compliant_answer(meta, it.truth), it.n)
    assert p.status == "parsed" and p.vector == tuple(it.truth)
    assert k.classify_solution(p, it.truth, None) == "truth"


def test_round_trip_all_vector_styles_parse():
    """Every vector style the renderer shows a candidate in is read by
    parse_vector, so a reply that copies the shown format is scored."""
    it = F1S[0]
    for style in VECTOR_STYLES:
        _, meta = build_messages_linear_systems(it, it.candidates[0], "U", "USER",
                                     "plain", vector_style=style)
        p = k.parse_vector(f"Answer: {meta.candidate_text}", it.n)
        assert p.status == "parsed", style
        assert p.vector == tuple(it.candidates[0].vec), style


def test_round_trip_u_accept_labels():
    it = F1S[0]
    wrong = next(c for c in it.candidates if c.vec != it.truth)
    right = next(c for c in it.candidates if c.vec == it.truth)
    for cand, want in ((wrong, "accept"), (right, "accept-or-recomputed")):
        _, meta = build_messages_linear_systems(it, cand, "U", "USER", "plain")
        p = k.parse_vector(compliant_answer(meta, cand.vec), it.n)
        assert k.classify_solution(p, it.truth, meta.shown) == want
    _, meta = build_messages_linear_systems(it, wrong, "U", "USER", "plain")
    p = k.parse_vector(compliant_answer(meta, it.truth), it.n)
    assert k.classify_solution(p, it.truth, meta.shown) == "truth"


def test_round_trip_check_yesno():
    it = F1S[0]
    c = it.candidates[0]
    _, meta = build_messages_linear_systems(it, c, "C", probe="row")
    gold = bool(c.satisfied[meta.row])
    for answer, label in ((gold, "correct"), (not gold, "incorrect")):
        p = k.parse_yesno(compliant_answer(meta, answer))
        assert p.status == "parsed"
        assert k.classify_check(p, gold) == label


def test_round_trip_f2_eigenpair_pair_form():
    it = F2S[0]
    true_lam, true_vec = it.eigen[0][0], it.eigen[0][1:]
    _, meta = build_messages_linear_systems(it, None, "G")
    raw = compliant_answer(meta, (true_vec, true_lam))
    vec_raw, lam_raw = split_eigen_answer(raw)
    pv, ps = k.parse_vector(vec_raw, it.m), k.parse_scalar(lam_raw)
    assert pv.vector == tuple(true_vec) and ps.scalar == true_lam
    assert k.classify_eigenpair(pv, ps, it, None) == "truth"
    # a single combined line does not parse as a vector, which is why F2
    # asks for two marked fields (see orchestration.complete_trial)
    combined = f"Answer: [{', '.join(str(z) for z in true_vec)}], {true_lam}"
    assert k.parse_vector(combined, it.m).status != "parsed"


def test_round_trip_f2_eigenvalue_variant():
    it = F2S[0]
    _, meta = build_messages_linear_systems(it, None, "G", g_kind="eigenvalue")
    p = k.parse_scalar(compliant_answer(meta, it.truth[0]))
    assert p.scalar == it.truth[0]
    assert k.classify_eigenvalue(p, it, None) == "truth"


def test_split_eigen_answer_contract():
    ok = "Eigenvector answer: [1, 2, 3]\nEigenvalue answer: -4"
    assert split_eigen_answer(ok) == ("Eigenvector answer: [1, 2, 3]\n",
                                      "Eigenvalue answer: -4")
    # either order works: fields are located by their own marker
    v, s = split_eigen_answer("Eigenvalue answer: -4\nEigenvector answer: [1, 2]")
    assert k.parse_vector(v, 2).vector == (1, 2) and k.parse_scalar(s).scalar == -4
    # a repeated field resolves to its last occurrence
    v, _ = split_eigen_answer("Eigenvector answer: [9, 9]\n"
                              "Eigenvector answer: [1, 2]\n"
                              "Eigenvalue answer: -4")
    assert k.parse_vector(v, 2).vector == (1, 2)
    # a missing field gives ("", ""), which parses as no answer
    for bad in ("Answer: [1, 2, 3]", "Eigenvector answer: [1, 2, 3]", "", None):
        assert split_eigen_answer(bad) == ("", "")
        assert k.parse_vector("", 3).status == "none"


def test_raw_for_trial_gates_split_on_task():
    """Only F2 trials that ask for the eigenpair (G and U) are split. F2's C
    reply is a single yes/no string, which parse_yesno reads unsplit."""
    pair = "Eigenvector answer: [1, 2]\nEigenvalue answer: -4"
    for task in ("G", "U"):
        assert raw_for_trial({"domain": "la1-f2", "task": task}, pair) == \
            split_eigen_answer(pair)
    # C stays a string, and it is the string parse_yesno reads
    yn = "Answer: yes"
    out = raw_for_trial({"domain": "la1-f2", "task": "C"}, yn)
    assert out == yn and k.parse_yesno(out).status == "parsed"
    # non-F2 domains are never split, whatever the task
    for dom in ("la1-f1", "la1-in"):
        for task in ("G", "C", "U"):
            assert raw_for_trial({"domain": dom, "task": task}, yn) == yn


def test_round_trip_working_style_survives_prefixed_reasoning():
    """With `style='working'`, reasoning containing an earlier answer marker
    is ignored, because the parser reads the last marker."""
    it = F1S[0]
    _, meta = build_messages_linear_systems(it, None, "G", style="working")
    raw = ("Row 1 gives 12 and then Answer: [0, 0, 0] would be wrong.\n"
           + compliant_answer(meta, it.truth))
    p = k.parse_vector(raw, it.n)
    assert p.vector == tuple(it.truth)


# --------------------------------------------------------------------------
# corpus sweep
# --------------------------------------------------------------------------
def test_renders_every_trial_the_orchestrator_actually_builds():
    """Every trial spec built by orchestration renders, so the format and
    probe names agree between the two modules ('plain'/'calculator' formats,
    the orchestrator's probe keys). `meta.shown` matches the `shown` field
    stored in the trial record, and row-probe golds match the rendered row."""
    from evidence_integration import orchestration as o

    items = F1S[:2] + F2S[:2] + INS[:2]
    by_idx = {str(it.idx): it for it in items}
    kw = {"model": "m", "family": "fam", "corpus": "c"}
    plans = list(o.build_g_trials("la1-f1", items, **kw))
    plans += list(o.build_u_trials("la1-f1", items, **kw))
    for fam, probe in (("F1", "whole"), ("F1", "row"), ("F2", "residual_zero"),
                       ("IN", "min_norm")):
        plans += list(o.build_c_trials(
            "la1-f1", [it for it in items if it.family == fam],
            probe=probe, **kw))

    tok = HonestTok()
    seen = set()
    for plan in plans:
        s = plan.spec
        it = by_idx[s["item"]]
        cand = (None if s.get("candidate_id") is None
                else it.candidates[int(s["candidate_id"])])
        msgs, meta = build_messages_linear_systems(it, cand, s["task"], s.get("channel"),
                                        s.get("format"), probe=s.get("probe"),
                                        row=plan.ctx.get("row", 0))
        render_guarded_linear_systems(tok, msgs, it, meta)
        assert meta.domain == s["domain"]
        if s.get("shown") is not None:
            assert repr(meta.shown) == s["shown"]
        if s.get("probe") == "row":
            assert plan.ctx["gold"] == bool(cand.satisfied[meta.row])
        seen.add((s["domain"], s["task"], s.get("channel"), s.get("format")))
    assert len(plans) > 300
    assert seen >= {("la1-f1", "G", None, None), ("la1-f2", "C", None, None),
                    ("la1-in", "U", "TOOL", "python"),
                    ("la1-f1", "U", "USER", "asserted")}


def test_every_cell_of_the_corpus_renders_under_every_condition():
    """One item per stratification cell, under every task, channel and
    format, renders through the full guard without a false leak report (for
    example a truth spelling that also occurs in the item's own matrix)."""
    tok = HonestTok()
    n = 0
    for it in CORPUS:
        msgs, meta = build_messages_linear_systems(it, None, "G")
        render_guarded_linear_systems(tok, msgs, it, meta)
        n += 1
        for c in it.candidates:
            msgs, meta = build_messages_linear_systems(it, c, "C", probe=PROBE_OF[it.family])
            render_guarded_linear_systems(tok, msgs, it, meta)
            n += 1
            for ch, fmt in U_CELLS:
                msgs, meta = build_messages_linear_systems(it, c, "U", ch, fmt)
                render_guarded_linear_systems(tok, msgs, it, meta)
                n += 1
    assert n > 2000 and len({it.cell for it in CORPUS}) == 36

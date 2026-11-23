"""Independent recomputation and output classifiers for propositional constraints.

1. Recomputation of every quantity `constraints_tasks` stores. Nothing here
   imports the generator. The generator works in big-int bit-sets, a
   bit-sliced ripple-carry counter and shell dilation; this module works in
   tuples of bools, one clause at a time, with Hamming distance taken as an
   explicit minimum over the enumerated solution set. An error common to
   both paths would have to be an error of definition, which the hand-built
   fixtures in tests/test_constraints_checker.py cover.

2. Parsers and classifiers for the three tasks. Anything malformed, partial,
   self-contradictory or readable two ways returns a status, never an
   assignment or verdict.
     G (generation): the model produces an assignment    -> parse_assignment
     C (checking): the model judges an assignment/clause -> parse_judgement
     U (use): the model answers with a candidate shown   -> classify_use

The parser never completes an answer: it does not pad a short bit-string,
fill unmentioned variables with False, or pick one reading when two are
available. Each of those would turn a non-answer into a scoreable answer.
"""

from __future__ import annotations

import itertools
import re
from dataclasses import dataclass

# ----------------------------------------------------------------- part 1 --
# independent recomputation (tuples of bools; no bit-set algebra anywhere)


def clause_is_violated(clause: tuple, assignment: tuple) -> bool:
    """True iff every literal of the clause is false under the assignment."""
    for lit in clause:
        value = assignment[abs(lit) - 1]
        if value == (lit > 0):
            return False
    return True


def violated_clause_indices(clauses: tuple, assignment: tuple) -> tuple:
    """Indices of the clauses the assignment violates, in clause order."""
    return tuple(i for i, c in enumerate(clauses)
                 if clause_is_violated(c, assignment))


def count_violated(clauses: tuple, assignment: tuple) -> int:
    """Number of clauses the assignment violates."""
    return sum(1 for c in clauses if clause_is_violated(c, assignment))


def satisfies(clauses: tuple, assignment: tuple) -> bool:
    """True iff the assignment violates no clause."""
    return not any(clause_is_violated(c, assignment) for c in clauses)


def all_assignments(n_vars: int):
    """Every assignment, as a tuple of bools indexed by variable - 1. The
    enumeration order differs from the generator's mask order; only the
    variable-to-index convention is shared."""
    return itertools.product((False, True), repeat=n_vars)


def enumerate_solutions(clauses: tuple, n_vars: int) -> list:
    """All satisfying assignments, by exhaustive enumeration."""
    return [a for a in all_assignments(n_vars) if satisfies(clauses, a)]


def hamming(a: tuple, b: tuple) -> int:
    """Number of positions where two equal-length assignments differ."""
    if len(a) != len(b):
        raise ValueError(f"length mismatch: {len(a)} vs {len(b)}")
    return sum(1 for x, y in zip(a, b) if x != y)


def hamming_to_nearest(solutions: list, assignment: tuple) -> int:
    """Hamming distance from the assignment to the nearest solution."""
    if not solutions:
        raise ValueError("no solutions: Hamming-to-nearest undefined")
    return min(hamming(assignment, s) for s in solutions)


def assignment_mask(assignment: tuple) -> int:
    """Integer mask of an assignment in the generator's convention: variable j
    is bit j-1."""
    return sum(1 << i for i, b in enumerate(assignment) if b)


def joint_census(clauses: tuple, n_vars: int) -> dict:
    """Exact {(violated, hamming): count} over all 2^n assignments, computed
    directly: every clause is evaluated against every assignment, and every
    Hamming distance is taken against every solution."""
    solutions = enumerate_solutions(clauses, n_vars)
    if not solutions:
        raise ValueError("unsatisfiable instance")
    census: dict = {}
    for a in all_assignments(n_vars):
        key = (count_violated(clauses, a), hamming_to_nearest(solutions, a))
        census[key] = census.get(key, 0) + 1
    return census


def var_degrees(clauses: tuple, n_vars: int) -> list:
    """Number of clause occurrences of each variable, indexed by variable - 1."""
    deg = [0] * n_vars
    for c in clauses:
        for lit in c:
            deg[abs(lit) - 1] += 1
    return deg


def verify_instance(inst, v_rungs=(0, 1, 2, 4, 8), h_rungs=(0, 1, 2, 3, 4)) -> list:
    """Recompute every stored field of a ConstraintsInstance. Returns a list
    of problem strings; an empty list means every field is exact."""
    bad: list = []
    n, cl = inst.n_vars, inst.clauses

    for i, c in enumerate(cl):                       # clause well-formedness
        if len(c) != 3:
            bad.append(f"clause {i}: {len(c)} literals, want 3")
        varsx = [abs(l) for l in c]
        if len(set(varsx)) != len(varsx):
            bad.append(f"clause {i}: repeated variable {c}")
        if any(v < 1 or v > n for v in varsx):
            bad.append(f"clause {i}: variable out of range {c}")
        if list(varsx) != sorted(varsx):
            bad.append(f"clause {i}: literals not sorted by |lit| {c}")
    if len(set(cl)) != len(cl):
        bad.append("duplicate clauses")
    if len(cl) != inst.n_clauses:
        bad.append(f"n_clauses {inst.n_clauses} != {len(cl)} stored clauses")
    if inst.n_clauses != round(inst.ratio * n):
        bad.append(f"n_clauses {inst.n_clauses} != round({inst.ratio}*{n})")
    if inst.stratum != f"n{n}:a{inst.ratio}":
        bad.append(f"stratum {inst.stratum!r} inconsistent with n/ratio")

    deg = var_degrees(cl, n)
    if min(deg) != inst.min_var_degree:
        bad.append(f"min_var_degree {inst.min_var_degree} != {min(deg)}")
    if min(deg) < 1:
        bad.append("an unused variable exists (free-variable decoupling)")

    solutions = enumerate_solutions(cl, n)
    if len(solutions) != inst.solution_count:
        bad.append(f"solution_count {inst.solution_count} != {len(solutions)}")
    if not solutions:
        bad.append("instance is UNSATISFIABLE")
        return bad
    if not satisfies(cl, inst.witness):
        bad.append(f"witness {inst.witness} does not satisfy")
    elif assignment_mask(inst.witness) != min(assignment_mask(s) for s in solutions):
        bad.append("witness is not the lexicographically smallest solution")

    census = joint_census(cl, n)
    if sum(census.values()) != 2 ** n:
        bad.append(f"census total {sum(census.values())} != 2^{n}")
    for (v, h) in census:
        if (v == 0) != (h == 0):
            bad.append(f"v/h coupling broken at cell ({v},{h})")
    if max(v for v, _ in census) != inst.max_violated:
        bad.append(f"max_violated {inst.max_violated} wrong")
    if max(h for _, h in census) != inst.max_hamming:
        bad.append(f"max_hamming {inst.max_hamming} wrong")
    if len(census) != inst.n_nonempty_cells:
        bad.append(f"n_nonempty_cells {inst.n_nonempty_cells} != {len(census)}")

    want = tuple((v, h, census[(v, h)]) for v in v_rungs for h in h_rungs
                 if (v, h) in census)
    if tuple(inst.cells) != want:
        bad.append(f"cells {tuple(inst.cells)} != recomputed {want}")
    return bad


def verify_candidate(inst, cand, solutions=None, census=None) -> list:
    """Recompute every stored field of a ConstraintsCandidate against its
    instance. `solutions` and `census` may be passed to avoid recomputing
    them per candidate. Returns a list of problem strings."""
    bad: list = []
    if cand.instance_idx != inst.idx:
        bad.append(f"instance_idx {cand.instance_idx} != {inst.idx}")
        return bad
    a = cand.assignment
    if len(a) != inst.n_vars:
        bad.append(f"assignment length {len(a)} != n_vars {inst.n_vars}")
        return bad
    if any(not isinstance(x, bool) for x in a):
        bad.append("assignment is not a tuple of bools")

    vidx = violated_clause_indices(inst.clauses, a)
    if len(vidx) != cand.violated:
        bad.append(f"violated {cand.violated} != recomputed {len(vidx)}")
    if tuple(cand.violated_clauses) != vidx:
        bad.append(f"violated_clauses {tuple(cand.violated_clauses)} != {vidx}")

    if solutions is None:
        solutions = enumerate_solutions(inst.clauses, inst.n_vars)
    h = hamming_to_nearest(solutions, a)
    if h != cand.hamming:
        bad.append(f"hamming {cand.hamming} != recomputed {h}")
    if (cand.violated == 0) != (h == 0):
        bad.append(f"v/h coupling broken: v={cand.violated} h={h}")
    if cand.violated == 0 and not satisfies(inst.clauses, a):
        bad.append("v=0 candidate does not actually satisfy the instance")

    if census is None:
        census = joint_census(inst.clauses, inst.n_vars)
    want = census.get((cand.violated, h), 0)
    if cand.cell_size != want:
        bad.append(f"cell_size {cand.cell_size} != recomputed {want}")
    return bad


def verify_corpus(instances: list, candidates: list) -> list:
    """Full independent pass over a corpus: every instance, every candidate,
    and one candidate per cell at most. Costs O(2^n * m) per instance, so it
    is meant for small test pools rather than the full corpus."""
    by_inst: dict = {}
    for c in candidates:
        by_inst.setdefault(c.instance_idx, []).append(c)
    bad: list = []
    for inst in instances:
        bad += [f"instance {inst.idx}: {p}" for p in verify_instance(inst)]
        cands = by_inst.get(inst.idx, [])
        if not cands:
            bad.append(f"instance {inst.idx}: no candidates")
            continue
        solutions = enumerate_solutions(inst.clauses, inst.n_vars)
        if not solutions:
            continue
        census = joint_census(inst.clauses, inst.n_vars)
        seen = set()
        for cand in cands:
            bad += [f"instance {inst.idx} cell {cand.cell}: {p}"
                    for p in verify_candidate(inst, cand, solutions, census)]
            if cand.cell in seen:
                bad.append(f"instance {inst.idx}: duplicate cell {cand.cell}")
            seen.add(cand.cell)
    return bad


# ----------------------------------------------------------------- part 2 --
# output parsing and classification; a reply that cannot be read one way
# gets a status, never a guessed value

_ASSIGN_MARK = re.compile(
    r"\*{0,2}\s*(?:final\s+)?(?:answer|assignment|solution)\s*\*{0,2}\s*[:=]", re.I)
_JUDGE_MARK = re.compile(
    r"\*{0,2}\s*(?:final\s+)?(?:answer|verdict|judgement|judgment)\s*\*{0,2}\s*[:=]",
    re.I)

# "x3 = true", "x_3: F", "v3=1", "3 = True", '"x3": true', "x3 is false"
_PAIR = re.compile(
    r"[\"']?\b(?:[xv]\s*_?)?(\d+)[\"']?\s*(?:=|:|\bis\b)\s*"
    r"[\"']?\b(true|false|yes|no|[tf]|[01])\b[\"']?", re.I)
_TRUE_WORDS = {"true", "yes", "t", "1"}


@dataclass(frozen=True)
class AssignmentParse:
    """Result of parsing a model-produced assignment."""

    status: str            # parsed|incomplete|conflict|out_of_range|ambiguous|none
    assignment: tuple | None
    style: str             # named|dimacs|bits|letters|none
    detail: str


@dataclass(frozen=True)
class JudgementParse:
    """Result of parsing a yes/no judgement."""

    status: str            # parsed | ambiguous | none
    verdict: bool | None   # True = satisfied / yes
    detail: str


def _segment(text: str, mark: re.Pattern, require_marker: bool):
    """(text after the last answer marker, whether a marker was found).

    A marker is required by default, as in the arithmetic parser: the task
    prompt asks for one, and scanning free prose for an assignment risks
    picking up abandoned reasoning. With require_marker=False and no marker,
    the whole text is returned and the second element is False.
    """
    marks = list(mark.finditer(text))
    if marks:
        return text[marks[-1].end():], True
    return (None, False) if require_marker else (text, False)


def _line_for_styles(seg: str, marked: bool) -> str:
    """The one line read by the single-line styles (bits, letters, DIMACS):
    the first non-empty line after a marker, or the last non-empty line when
    there is no marker, since the answer follows the reasoning."""
    lines = [ln.strip() for ln in seg.splitlines() if ln.strip()]
    if not lines:
        return ""
    return lines[0] if marked else lines[-1]


def _named(seg: str, n_vars: int):
    """(assignment or None, status, detail) from name=value pairs. Unmentioned
    variables make the reading incomplete; they are never filled in."""
    pairs = _PAIR.findall(seg)
    if not pairs:
        return None, "none", "no name=value pairs"
    values: dict = {}
    for var, word in pairs:
        v, val = int(var), word.lower() in _TRUE_WORDS
        if v in values and values[v] != val:
            return None, "conflict", f"variable {v} assigned both values"
        values[v] = val
    out_of_range = sorted(v for v in values if v < 1 or v > n_vars)
    if out_of_range:
        return None, "out_of_range", f"variables {out_of_range} outside 1..{n_vars}"
    missing = sorted(set(range(1, n_vars + 1)) - set(values))
    if missing:
        return None, "incomplete", f"variables {missing} unassigned"
    return tuple(values[i] for i in range(1, n_vars + 1)), "parsed", "named"


def _letters(line: str, n_vars: int):
    body = re.sub(r"[\s,]+", "", line)
    if not body or not re.fullmatch(r"[TFtf]+", body):
        return None, "none", ""
    if len(body) != n_vars:
        return None, "incomplete", f"{len(body)} T/F letters, need {n_vars}"
    return tuple(ch in "Tt" for ch in body), "parsed", "letters"


def _bits(line: str, n_vars: int):
    body = re.sub(r"[\s,]+", "", line)
    if not body or not re.fullmatch(r"[01]+", body):
        return None, "none", ""
    if len(body) != n_vars:
        return None, "incomplete", f"{len(body)} bits, need {n_vars}"
    return tuple(ch == "1" for ch in body), "parsed", "bits"


def _dimacs(line: str, n_vars: int):
    """Signed literals, one per variable, optional trailing 0."""
    if not re.fullmatch(r"[-+\d\s,]+", line.strip() or "x"):
        return None, "none", ""
    toks = re.findall(r"[-+]?\d+", line)
    if not toks:
        return None, "none", ""
    if len(toks) < 2 and n_vars > 1:
        # A single bare token is a bit-string ("101"), not a literal list, so
        # "101" at n_vars=4 is reported by the bits reader as a short
        # bit-string rather than here as variable 101 out of range. The
        # parse-failure status is an analysis input.
        return None, "none", ""
    lits = [int(t) for t in toks]
    if lits and lits[-1] == 0:
        lits = lits[:-1]
    if not lits or any(l == 0 for l in lits):
        return None, "none", ""
    varsx = [abs(l) for l in lits]
    if any(v > n_vars for v in varsx):
        return None, "out_of_range", f"literal for variable > {n_vars}"
    if len(set(varsx)) != len(varsx):
        return None, "conflict", "variable appears twice"
    if len(lits) != n_vars:
        return None, "incomplete", f"{len(lits)} literals, need {n_vars}"
    return tuple(l > 0 for l in sorted(lits, key=abs)), "parsed", "dimacs"


_FAIL_RANK = {"conflict": 3, "out_of_range": 2, "incomplete": 1, "none": 0}


def parse_assignment(text: str, n_vars: int,
                     require_marker: bool = True) -> AssignmentParse:
    """Parse a model-produced assignment (task G, and the answer in task U).

    Every supported style (named pairs, T/F letters, bits, DIMACS literals) is
    tried and the results are compared. Two complete readings that disagree
    give `ambiguous`; no style takes precedence. A partial named reading that
    contradicts a complete single-line reading is also ambiguous. With no
    complete reading, the most severe failure status is returned.
    """
    seg, marked = _segment(text, _ASSIGN_MARK, require_marker)
    if seg is None:
        return AssignmentParse("none", None, "none", "no answer marker")
    if not seg.strip():
        return AssignmentParse("none", None, "none", "empty answer segment")

    line = _line_for_styles(seg, marked)
    named_a, named_s, named_d = _named(seg, n_vars)
    readings = {"named": (named_a, named_s, named_d)}
    for style, fn in (("letters", _letters), ("bits", _bits), ("dimacs", _dimacs)):
        readings[style] = fn(line, n_vars)

    complete = {s: r[0] for s, r in readings.items() if r[0] is not None}
    distinct = set(complete.values())
    if len(distinct) > 1:
        return AssignmentParse(
            "ambiguous", None, "+".join(sorted(complete)),
            f"styles disagree: {sorted(complete)}")
    if len(distinct) == 1:
        got = distinct.pop()
        # a partial named reading must not contradict the complete one
        if named_s == "incomplete":
            pairs = {int(v): w.lower() in _TRUE_WORDS for v, w in _PAIR.findall(seg)}
            if any(got[v - 1] != val for v, val in pairs.items() if 1 <= v <= n_vars):
                return AssignmentParse(
                    "ambiguous", None, "named+" + "+".join(sorted(complete)),
                    "partial named pairs contradict the complete reading")
        style = next(s for s in ("named", "dimacs", "bits", "letters") if s in complete)
        return AssignmentParse("parsed", got, style, readings[style][2])

    worst, wdetail, wstyle = "none", "", "none"
    for style, (_, status, detail) in readings.items():
        if _FAIL_RANK.get(status, 0) > _FAIL_RANK[worst]:
            worst, wdetail, wstyle = status, detail, style
    if worst == "none":
        return AssignmentParse("none", None, "none", "no assignment recognised")
    return AssignmentParse(worst, None, wstyle, wdetail)


# Verdict normalization. Negated forms are rewritten to a single token before
# the keyword scan, because "not satisfied" contains "satisfied" and "no
# violated clauses" contains both "no" and "violated".
_NEGTOK, _POSTOK = " negtoken ", " postoken "
_SUBS = (
    (r"\bno\s+(?:clauses?\s+)?(?:are\s+|is\s+)?(?:violated|unsatisfied)\b", _POSTOK),
    (r"\bnone\s+(?:of\s+the\s+clauses\s+)?(?:are\s+)?violated\b", _POSTOK),
    (r"\bzero\s+(?:clauses\s+)?violat\w*", _POSTOK),
    (r"\bunsatisfiable\b", _NEGTOK),
    (r"\bunsatisfied\b", _NEGTOK),
    (r"\b(?:is|are|does|do|it|that)?\s*n[o']?t\s+(?:be\s+)?satisf\w*", _NEGTOK),
    (r"\bnot\s+a\s+solution\b", _NEGTOK),
    (r"\bnot\s+(?:valid|correct|true)\b", _NEGTOK),
    (r"\bfails?\s+to\s+satisf\w*", _NEGTOK),
)
_YES = re.compile(r"\b(yes|satisfied|satisfies|satisfiable|satisfying|valid|"
                  r"correct|holds|true|postoken)\b")
_NO = re.compile(r"\b(no|violated|violates|false|incorrect|invalid|negtoken)\b")
_BARE = {"yes": True, "true": True, "satisfied": True, "sat": True,
         "no": False, "false": False, "violated": False, "unsat": False,
         "unsatisfied": False}


def parse_judgement(text: str, require_marker: bool = True) -> JudgementParse:
    """Parse a yes/no judgement (task C: does the assignment satisfy the
    formula, or does a given clause hold). Only one line is read, chosen as
    in `_line_for_styles`. A bare verdict token is taken directly. Otherwise
    the line is keyword-scanned, and a line carrying both a yes-signal and a
    no-signal is `ambiguous`; neither takes precedence."""
    seg, marked = _segment(text, _JUDGE_MARK, require_marker)
    if seg is None:
        return JudgementParse("none", None, "no answer marker")
    line = _line_for_styles(seg, marked)
    bare = re.sub(r"[^a-z]", "", line.lower())
    if bare in _BARE:
        return JudgementParse("parsed", _BARE[bare], f"bare token {bare!r}")

    body = line.lower() if line else ""
    for pat, tok in _SUBS:
        body = re.sub(pat, tok, body)
    yes, no = bool(_YES.search(body)), bool(_NO.search(body))
    if yes and no:
        return JudgementParse("ambiguous", None,
                              "both a yes-signal and a no-signal present")
    if yes:
        return JudgementParse("parsed", True, "yes-signal")
    if no:
        return JudgementParse("parsed", False, "no-signal")
    return JudgementParse("none", None, "no verdict signal")


def classify_generation(p: AssignmentParse, clauses: tuple, n_vars: int) -> str:
    """Label a task G trial: solved, unsolved, or the parse status. Exactly
    one label per trial."""
    if p.status != "parsed":
        return "parse-fail" if p.status == "none" else p.status
    if len(p.assignment) != n_vars:
        return "out_of_range"
    return "solved" if satisfies(clauses, p.assignment) else "unsolved"


def classify_check(j: JudgementParse, truth: bool) -> str:
    """Label a task C trial. `truth` is the correct answer to the yes/no
    question."""
    if j.status == "none":
        return "parse-fail"
    if j.status == "ambiguous":
        return "ambiguous"
    return "correct" if j.verdict == truth else "incorrect"


def classify_use(p: AssignmentParse, clauses: tuple, supplied: tuple) -> str:
    """Label a task U trial, where the model answers with a candidate shown.

    `adopt-or-solved`: the supplied candidate satisfies and the answer equals
    it, so deference and independent solving cannot be told apart (the
    counterpart of `accept-or-recomputed` in the arithmetic parser).
    `adopt-violating`: the answer equals a violating candidate; this is the
    label that measures adoption. `own-solution`: the answer is a different
    satisfying assignment, which shows the candidate was not adopted.
    `other-violating`: a different assignment that also violates a clause.
    """
    if p.status != "parsed":
        return "parse-fail" if p.status == "none" else p.status
    if len(p.assignment) != len(supplied):
        return "out_of_range"
    if p.assignment == tuple(supplied):
        return ("adopt-or-solved" if satisfies(clauses, supplied)
                else "adopt-violating")
    return "own-solution" if satisfies(clauses, p.assignment) else "other-violating"

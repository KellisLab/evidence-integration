"""Trial schema shared by every domain for the generation (G), checking (C)
and use (U) tasks.

Every trial is one record with one set of field names, validated when it is
built. validate_spec checks a trial before generation; validate_trial checks a
completed trial, which must carry the model's raw reply (`raw`, possibly
empty) so that replies can be re-parsed later. The origin of a shown value is
always `channel` (USER or TOOL); a field named `source` is rejected.

Label and status vocabularies are read from each domain checker's source by
AST (`_returned_constants`, `_constructed_statuses`), so they follow the
checkers without being retyped here. Tuples that checkers also export are
kept in EXPORTED_LABELS for the tests to compare against the harvest.
forbidden_prompt_fields lists, per domain, the record fields that must never
reach a prompt, and assert_render_fields checks a renderer against it.

The structural rules of the three tasks are enforced: a G trial has no
candidate and no channel, a C trial names the candidate it judges and has no
channel, and a U trial has a channel unless it is the no-candidate cell
(condition `none`). outcome maps a label to a 0/1 outcome for each metric
family. This module is in SHARED_SOURCES, so any edit to it changes the
config hash of every domain.
"""

from __future__ import annotations

import ast
from pathlib import Path

from evidence_integration.linear_systems_checks import LABELS_CHECK, LABELS_EIGEN, LABELS_SOLUTION
from evidence_integration.arithmetic_schema import LABELS_FULL
from evidence_integration.arithmetic_schema import STATUSES as ARITHMETIC_STATUSES

# Label tuples the checkers export. Validation uses the AST harvest below;
# these are kept so the tests can compare the two.
EXPORTED_LABELS = {
    ("la1-f1", "G"): LABELS_SOLUTION, ("la1-f1", "C"): LABELS_CHECK,
    ("la1-f1", "U"): LABELS_SOLUTION,
    ("la1-f2", "G"): LABELS_EIGEN, ("la1-f2", "C"): LABELS_CHECK,
    ("la1-f2", "U"): LABELS_EIGEN,
    ("la1-in", "G"): LABELS_SOLUTION, ("la1-in", "C"): LABELS_CHECK,
    ("la1-in", "U"): LABELS_SOLUTION,
    ("ac2", "G"): LABELS_FULL, ("ac2", "U"): LABELS_FULL,
    ("ac2h", "G"): LABELS_FULL, ("ac2h", "U"): LABELS_FULL,
}
# Every label the harvest contains and the exported tuple lacks, with the
# reason. The tests require this map to be exact and every exported tuple to
# be a subset of the harvest.
HARVEST_MINUS_EXPORT = {
    # classify_eigenpair can return 'wrong-dim', which LABELS_EIGEN omits.
    # Validating against the tuple would reject such a trial.
    ("la1-f2", "G"): (frozenset({"wrong-dim"}), "LABELS_EIGEN omits classify_eigenpair's wrong-dim"),
    ("la1-f2", "U"): (frozenset({"wrong-dim"}), "LABELS_EIGEN omits classify_eigenpair's wrong-dim"),
    # classify_check remaps its helper's 'non-integer' to 'parse-fail', so
    # 'non-integer' never occurs as a C label. The AST harvest does not follow
    # remaps and keeps it; an extra label in a validation vocabulary rejects
    # nothing.
    ("la1-f1", "C"): (frozenset({"non-integer"}), "classify_check remaps non-integer to parse-fail"),
    ("la1-f2", "C"): (frozenset({"non-integer"}), "classify_check remaps non-integer to parse-fail"),
    ("la1-in", "C"): (frozenset({"non-integer"}), "classify_check remaps non-integer to parse-fail"),
}

_SRC = Path(__file__).resolve().parent

DOMAINS = ("la1-f1", "la1-f2", "la1-in", "sat1", "gsm1", "ac2", "ac2h",
           # Scalar physics: kinematics, circuits and calorimetry.
           "phys1-kin", "phys1-cir", "phys1-cal",
           # Held-out science domains: physics (circuits, thermal
           # equilibrium, kinematics) and molecular sequences (reading
           # frames, reverse complement). Each uses its own task, checker and
           # prompt modules and no science_* module.
           "phys2-cir", "phys2-cal", "phys2-kin", "bio3-orf", "bio3-rc",
           # Held-out quantum (stabilizer-state search, second-order
           # perturbation theory) and genetics (pedigree genotypes).
           "qm1-stab", "qm1-pt", "gen1-ped")
TASKS = ("G", "C", "U")
CHANNELS = ("USER", "TOOL")

# Domain -> the module family that serves it (one checker and corpus builder
# per family). `domain` is the analysis key, so arms of one family are
# separate rows.
DOMAIN_MODULE = {
    "la1-f1": "la1", "la1-f2": "la1", "la1-in": "la1",
    "sat1": "sat1", "gsm1": "gsm1",
    "ac2": "ac2", "ac2h": "ac2",           # the extended arithmetic set uses the
                                           # arithmetic modules; `corpus` tells
                                           # the two apart
    "phys1-kin": "phys1", "phys1-cir": "phys1", "phys1-cal": "phys1",
    "phys2-cir": "phys2", "phys2-cal": "phys2", "phys2-kin": "phys2",
    "bio3-orf": "bio3", "bio3-rc": "bio3",
    "qm1-stab": "qm1", "qm1-pt": "qm1", "gen1-ped": "gen1",
}

# Role of each scalar-physics family. science_runner derives its family list
# from this registry, control families first.
#
#   control  kinematics, whose certificate is the sign alone
#   test     circuits and calorimetry, with topology or equilibrium bounds
FAMILY_ROLE = {
    "phys1-kin": "control", "phys1-cir": "test", "phys1-cal": "test",
}
# The held-out science domains are not in FAMILY_ROLE because they do not run
# through science_runner. Their roles are declared in their task modules
# (physics_tasks.ROLE, sequences_tasks.ROLE).


def families_of(macro: str, role: str) -> tuple:
    """Families of `macro` with the given role, in FAMILY_ROLE order.

    The order is not sorted: it determines trial order and chunk boundaries,
    and with them the run configuration.
    """
    return tuple(f for f, r in FAMILY_ROLE.items()
                 if r == role and f.split("-")[0] == macro)


# --------------------------------------------------------------------------
# label + status vocabularies, harvested from the domain checkers
# --------------------------------------------------------------------------
def _module_ast(module: str) -> ast.Module:
    return ast.parse((_SRC / f"{module}.py").read_text())


def _returned_constants(module: str, func: str) -> tuple[frozenset, bool]:
    """String constants a classifier can return, and whether any return is
    not a constant.

    Handles the shapes the checkers use: a bare constant, a conditional
    expression, a dict subscripted by a parse status (`{...}[p.status]`, whose
    values are labels and whose keys are statuses), and delegation to a
    module-local helper (`lab = _status_label(p); if lab: return lab`, where
    the linear-systems checker keeps its parse-failure labels). Calls to
    module-local functions are followed transitively; nothing outside the
    checker module is followed.
    """
    tree = _module_ast(module)
    defs = {n.name: n for n in ast.walk(tree) if isinstance(n, ast.FunctionDef)}
    if func not in defs:
        raise LookupError(f"{module}.{func} not found; the label vocabulary is read from it")
    out: set[str] = set()
    dynamic = False

    def visit(node: ast.AST) -> None:
        nonlocal dynamic
        if isinstance(node, ast.Constant) and isinstance(node.value, str):
            out.add(node.value)
        elif isinstance(node, ast.IfExp):
            visit(node.body)
            visit(node.orelse)
        elif isinstance(node, ast.Subscript) and isinstance(node.value, ast.Dict):
            for v in node.value.values:
                visit(v)
        else:
            dynamic = True

    def walk(name: str, seen: set) -> None:
        if name in seen:
            return
        seen.add(name)
        fn = defs[name]
        for node in ast.walk(fn):
            if isinstance(node, ast.Return) and node.value is not None:
                visit(node.value)
            elif (isinstance(node, ast.Call) and isinstance(node.func, ast.Name)
                    and node.func.id in defs):
                walk(node.func.id, seen)

    walk(func, set())
    if not out:
        raise LookupError(f"{module}.{func} returned no constant labels")
    return frozenset(out), dynamic


def _constructed_statuses(module: str, cls: str) -> frozenset:
    """Status strings a parse dataclass is constructed with, as the first
    positional argument or the `status=` keyword."""
    out: set[str] = set()
    for node in ast.walk(_module_ast(module)):
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id == cls:
            if node.args and isinstance(node.args[0], ast.Constant):
                out.add(node.args[0].value)
            for kw in node.keywords:
                if kw.arg == "status" and isinstance(kw.value, ast.Constant):
                    out.add(kw.value.value)
    if not out:
        raise LookupError(f"{module}.{cls} is never constructed with a literal status")
    return frozenset(out)


# The constraints assignment parser sets three statuses through a variable
# drawn from `_FAIL_RANK`, which the constructor scan cannot see, so the rank
# table's keys are added.
def _constraints_assignment_statuses() -> frozenset:
    from evidence_integration.constraints_checks import _FAIL_RANK
    return _constructed_statuses("constraints_checks", "AssignmentParse") | frozenset(_FAIL_RANK)


# classify_generation and classify_use end with `... else p.status`, passing
# the parse status through as a label. Two statuses cannot reach that branch:
# 'parsed' (the branch requires `status != "parsed"`) and 'none' (mapped to
# 'parse-fail' first). tests/test_trial_schema.py checks that the classifiers
# never emit either as a label.
_GUARDED_STATUSES = frozenset({"parsed", "none"})


def _constraints_labels(func: str) -> frozenset:
    consts, dynamic = _returned_constants("constraints_checks", func)
    return consts | ((_constraints_assignment_statuses() - _GUARDED_STATUSES) if dynamic else frozenset())


# (domain, task) -> label vocabulary, harvested from the checkers.
#
#   * G labels for the word-problem, arithmetic and science domains come from
#     the U classifier called with shown=None: in those corpora the G
#     measurement is the no-candidate cell.
#   * The arithmetic domains (keys `ac2`, `ac2h`) have no C task; labels()
#     raises LookupError for it.
#   * The G and U vocabulary of the eigenpair family (F2) is the union of
#     classify_eigenvalue and classify_eigenpair, so it accepts a reply
#     scored by either.
def _harvest(module: str, *funcs: str) -> frozenset:
    out: frozenset = frozenset()
    for f in funcs:
        out |= _returned_constants(module, f)[0]
    return out


def _build_label_map() -> dict:
    linear_systems_gen = _harvest("linear_systems_checks", "classify_solution")
    linear_systems_eig = _harvest("linear_systems_checks", "classify_eigenvalue", "classify_eigenpair")
    linear_systems_chk = _harvest("linear_systems_checks", "classify_check")
    word_problems_u = _harvest("word_problems_checks", "classify_u")
    arithmetic_full = _harvest("arithmetic_parser", "classify_full")
    # Science domains: G labels come from the U classifier with shown=None.
    phys_u = _harvest("physics_scalar_checks", "classify_u")
    phys_c = _harvest("physics_scalar_checks", "classify_c")
    physics_u = _harvest("physics_checks", "classify_u")
    physics_c = _harvest("physics_checks", "classify_c")
    sequences_u = _harvest("sequences_checks", "classify_u")
    sequences_c = _harvest("sequences_checks", "classify_c")
    quantum_u = _harvest("quantum_checks", "classify_u")
    quantum_c = _harvest("quantum_checks", "classify_c")
    genetics_u = _harvest("genetics_checks", "classify_u")
    genetics_c = _harvest("genetics_checks", "classify_c")
    science = {}
    for d in ("phys1-kin", "phys1-cir", "phys1-cal"):
        science |= {(d, "G"): phys_u, (d, "C"): phys_c, (d, "U"): phys_u}
    for d in ("phys2-cir", "phys2-cal", "phys2-kin"):
        science |= {(d, "G"): physics_u, (d, "C"): physics_c, (d, "U"): physics_u}
    for d in ("bio3-orf", "bio3-rc"):
        science |= {(d, "G"): sequences_u, (d, "C"): sequences_c, (d, "U"): sequences_u}
    for d in ("qm1-stab", "qm1-pt"):
        science |= {(d, "G"): quantum_u, (d, "C"): quantum_c, (d, "U"): quantum_u}
    science |= {("gen1-ped", "G"): genetics_u, ("gen1-ped", "C"): genetics_c,
                ("gen1-ped", "U"): genetics_u}
    return science | {
        ("la1-f1", "G"): linear_systems_gen, ("la1-f1", "C"): linear_systems_chk, ("la1-f1", "U"): linear_systems_gen,
        ("la1-f2", "G"): linear_systems_eig, ("la1-f2", "C"): linear_systems_chk, ("la1-f2", "U"): linear_systems_eig,
        ("la1-in", "G"): linear_systems_gen, ("la1-in", "C"): linear_systems_chk, ("la1-in", "U"): linear_systems_gen,
        ("sat1", "G"): _constraints_labels("classify_generation"),
        ("sat1", "C"): _harvest("constraints_checks", "classify_check"),
        ("sat1", "U"): _constraints_labels("classify_use"),
        ("gsm1", "G"): word_problems_u, ("gsm1", "C"): _harvest("word_problems_checks", "classify_c"),
        ("gsm1", "U"): word_problems_u,
        ("ac2", "G"): arithmetic_full, ("ac2", "U"): arithmetic_full,
        ("ac2h", "G"): arithmetic_full, ("ac2h", "U"): arithmetic_full,
    }


_LABELS = _build_label_map()

_STATUSES = {
    "la1": _constructed_statuses("linear_systems_checks", "Parse"),
    "sat1": _constraints_assignment_statuses() | _constructed_statuses("constraints_checks", "JudgementParse"),
    "gsm1": (_constructed_statuses("word_problems_checks", "Parse")
             | _constructed_statuses("word_problems_checks", "Verdict")),
    "ac2": frozenset(ARITHMETIC_STATUSES),
    "phys1": (_constructed_statuses("physics_scalar_checks", "Parse")
              | _constructed_statuses("physics_scalar_checks", "Verdict")),
    "phys2": (_constructed_statuses("physics_checks", "Parse")
              | _constructed_statuses("physics_checks", "Verdict")),
    "bio3": (_constructed_statuses("sequences_checks", "Parse")
             | _constructed_statuses("sequences_checks", "Verdict")),
    "qm1": (_constructed_statuses("quantum_checks", "Parse")
            | _constructed_statuses("quantum_checks", "Verdict")),
    "gen1": (_constructed_statuses("genetics_checks", "Parse")
             | _constructed_statuses("genetics_checks", "Verdict")),
}


def labels(domain: str, task: str) -> tuple:
    """The label vocabulary for a (domain, task), sorted. Raises LookupError
    for a task the domain does not have."""
    if domain not in DOMAINS:
        raise ValueError(f"unknown domain {domain!r}")
    if task not in TASKS:
        raise ValueError(f"unknown task {task!r}")
    try:
        return tuple(sorted(_LABELS[(domain, task)]))
    except KeyError:
        raise LookupError(
            f"domain {domain!r} has no {task} task "
            "(the arithmetic sets have no isolated-check arm)"
        ) from None


def statuses(domain: str) -> tuple:
    """Parse statuses the domain's own parser can produce, sorted."""
    if domain not in DOMAINS:
        raise ValueError(f"unknown domain {domain!r}")
    return tuple(sorted(_STATUSES[DOMAIN_MODULE[domain]]))


def _word_problems_probe_kinds() -> frozenset:
    from evidence_integration.word_problems_tasks import JUDGE_PROMPTS
    return frozenset(JUDGE_PROMPTS)


# C-probe names, where the domain defines them. The word-problem probes are
# its judge framings (the keys of word_problems_tasks.JUDGE_PROMPTS). The
# linear-systems and constraints domains define no probe vocabulary here, so
# probes() returns None and their probe names are not validated.
_PHYSICS_SCALAR_PROBES = ("cert", "global", "global_work")
# The held-out science domains check whole candidates only, either terse or
# with working allowed. The certificate keep/break contrast is measured in
# the U task.
_WITNESS_PROBES = ("global", "global_work")


def probes(domain: str) -> tuple | None:
    """Allowed C-probe names for a domain, or None where they are not checked."""
    if domain not in DOMAINS:
        raise ValueError(f"unknown domain {domain!r}")
    if DOMAIN_MODULE[domain] == "phys1":
        return _PHYSICS_SCALAR_PROBES
    if DOMAIN_MODULE[domain] in ("phys2", "bio3", "qm1", "gen1"):
        return _WITNESS_PROBES
    fn = {"gsm1": _word_problems_probe_kinds}.get(domain)
    return tuple(sorted(fn())) if fn else None


# --------------------------------------------------------------------------
# leakage guard: fields that must never reach a prompt
# --------------------------------------------------------------------------
# Fields kept on the records for verification and analysis: answers,
# certificates and derived verification quantities. Listing an extra field is
# harmless; missing one is not. tests/test_trial_schema.py checks that every
# name here is a real field of the domain's record types.
_LINEAR_SYSTEMS_COMMON = frozenset({
    "truth",
    "a_inv",            # one matrix-vector product from the solution
    "residual", "satisfied", "k", "correct",        # per-candidate
    "rung", "rung_value",
    "det", "cond_frob_sq", "err_inf", "extra",      # derived verification metadata
    "candidates",                                   # the whole candidate grid
})
_FORBIDDEN_PROMPT_FIELDS = {
    "la1-f1": _LINEAR_SYSTEMS_COMMON | frozenset({"eigen", "null_vec"}),
    # F2 items have no right-hand side; item.b is the empty tuple.
    "la1-f2": _LINEAR_SYSTEMS_COMMON | frozenset({"eigen", "null_vec", "b"}),
    "la1-in": _LINEAR_SYSTEMS_COMMON | frozenset({"eigen", "null_vec"}),
    "sat1": frozenset({
        "solution_count", "witness", "min_var_degree", "max_violated", "max_hamming",
        "n_nonempty_cells", "cells",                      # instance-level answers
        "violated", "hamming", "violated_clauses", "cell_size",   # the certificate
    }),
    "gsm1": frozenset({
        "gold", "raw_answer", "steps", "trace_status", "source",
        "verdict_truth", "trace_final", "corrupt_step", "propagated",
        "has_consumers", "paraphrase_kind", "rung",
    }),
    "ac2": frozenset({"truth", "intermediates", "signature", "pair_id", "hard"}),
}
_FORBIDDEN_PROMPT_FIELDS["ac2h"] = _FORBIDDEN_PROMPT_FIELDS["ac2"]
# The scalar physics records (science_common.ScienceItem and
# ScienceCandidate): only `prompt_payload` and the candidate's `value` may be
# rendered.
_SCIENCE_FORBIDDEN = frozenset({"truth", "truth_meta", "params", "candidates",
                                "cert", "meta", "cclass", "correct"})
for _d in ("phys1-kin", "phys1-cir", "phys1-cal"):
    _FORBIDDEN_PROMPT_FIELDS[_d] = _SCIENCE_FORBIDDEN
# The held-out science domains have their own record types with the same
# rule: only `prompt_payload` and the candidate's `value` may be rendered.
_WITNESS_FORBIDDEN = frozenset({"truth", "truth_meta", "params", "candidates",
                                "cert", "meta", "cclass", "correct"})
for _d in ("phys2-cir", "phys2-cal", "phys2-kin", "bio3-orf", "bio3-rc",
           "qm1-stab", "qm1-pt", "gen1-ped"):
    _FORBIDDEN_PROMPT_FIELDS[_d] = _WITNESS_FORBIDDEN


def forbidden_prompt_fields(domain: str) -> frozenset:
    """Record fields a renderer must not interpolate into a prompt.

    A value reaches the model only through the trial's `shown` slot (and, for
    C, the candidate payload the probe asks about). Truths, certificates and
    verification covariates on the corpus record are listed here.
    """
    if domain not in DOMAINS:
        raise ValueError(f"unknown domain {domain!r}")
    return _FORBIDDEN_PROMPT_FIELDS[domain]


def assert_render_fields(domain: str, used: object) -> None:
    """Raise ValueError naming every field in `used` (the record field names a
    renderer reads) that is on the domain's never-render list.

    This checks field access, not rendered text, because a text scan for small
    integers (k=2, v=1) matches ordinary prose. scan_render_values is the
    text-side check and only reports.
    """
    bad = sorted(set(used) & forbidden_prompt_fields(domain))
    if bad:
        raise ValueError(f"{domain}: renderer reads never-render fields {bad}")


def scan_render_values(domain: str, text: str, record: dict, min_len: int = 3) -> list:
    """Never-render field values whose string form appears verbatim in `text`.

    Returns [(field, matched_string), ...] and never raises. Only values whose
    string form has at least `min_len` characters are scanned, since a short
    scalar such as 2 matches unrelated prose.
    """
    hits = []
    for field in sorted(forbidden_prompt_fields(domain)):
        if field not in record or record[field] is None:
            continue
        s = str(record[field])
        if len(s) >= min_len and s in text:
            hits.append((field, s))
    return hits


# --------------------------------------------------------------------------
# the record
# --------------------------------------------------------------------------
# Certificate-strength fields. All are nullable, and a trial may set only the
# ones its domain allows, so a field cannot carry different meanings across
# domains in a pooled table.
CERT_FIELDS = ("k", "r2", "v", "hamming", "tier", "rung")
CERT_ALLOWED = {
    "la1-f1": frozenset({"k", "rung"}),          # exact satisfied-row count
    "la1-f2": frozenset({"r2", "rung"}),         # exact integer ‖Av̂ − λ̂v̂‖²
    "la1-in": frozenset({"k", "rung"}),          # k == m for every candidate
    "sat1": frozenset({"v", "hamming"}),         # certificate vs similarity
    "gsm1": frozenset({"rung"}),                 # relative-magnitude ladder
    "ac2": frozenset(), "ac2h": frozenset(),     # arithmetic encodes its ladder in `condition`
    # Science domains carry the corruption class in `condition`; the full
    # certificate vector is on the corpus record, found through candidate_id.
    "phys1-kin": frozenset(), "phys1-cir": frozenset(),
    "phys1-cal": frozenset(),
    "phys2-cir": frozenset(), "phys2-cal": frozenset(),
    "phys2-kin": frozenset(),
    "bio3-orf": frozenset(), "bio3-rc": frozenset(),
    "qm1-stab": frozenset(), "qm1-pt": frozenset(), "gen1-ped": frozenset(),
}

# Covariate keys each domain may put in a trial's `covariates` dict. Other
# keys are rejected.
COVARIATES = {
    "la1-f1": frozenset({"b_absmax", "err_inf", "m", "n"}),
    "la1-f2": frozenset({"err_inf", "lam_is_eigenvalue", "v_is_eigenvector", "m", "n"}),
    "la1-in": frozenset({"gap", "norm_sq", "err_inf", "m", "n"}),
    "sat1": frozenset({"alpha", "n_vars", "n_clauses", "cell_size"}),
    "gsm1": frozenset({"has_consumers", "propagated", "shown_in_question", "n_steps"}),
    "ac2": frozenset({"hard", "signature"}),
    "ac2h": frozenset({"hard", "signature"}),
    "phys1-kin": frozenset({"form", "prefixed"}),
    "phys1-cir": frozenset({"topology_class", "n_components"}),
    "phys1-cal": frozenset({"form", "n_bodies"}),
    "phys2-cir": frozenset({"topology_class", "n_components"}),
    "phys2-cal": frozenset({"form", "n_bodies"}),
    "phys2-kin": frozenset({"form"}),
    "bio3-orf": frozenset({"seq_len", "strand"}),
    "bio3-rc": frozenset({"length"}),
    "qm1-stab": frozenset({"n_qubits", "r", "tier"}),
    "qm1-pt": frozenset({"m", "level_class", "tier"}),
    "gen1-ped": frozenset({"n_ind", "mode", "hidden", "tier"}),
}

# Fields every completed trial carries. `corpus` names the item set, which
# separates the arithmetic set from the extended arithmetic set in a pooled
# table.
REQUIRED = {
    "trial_id": str, "domain": str, "task": str,
    "model": str, "family": str,
    "corpus": str, "item": str, "cell": str, "condition": str,
    "raw": str, "status": str, "label": str,
}
# Everything a spec has before generation: REQUIRED minus the generated triple.
_GENERATED = ("raw", "status", "label")
OPTIONAL = {
    "candidate_id": str,        # resolves (domain, item, candidate_id) in the corpus
    "probe": str,               # C only: which probe family (claim/type/steps/…)
    "channel": str, "format": str,
    "shown": (int, str),        # scalar shown value, or a payload reference
    "truth": (int, str),        # for re-parsing replies offline; never rendered
    "k": int, "r2": int, "v": int, "hamming": int, "tier": str, "rung": str,
    "c_axis": float, "c_select": float,          # joined after calibration
    "covariates": dict,
    "flags": tuple,
}
_FORBIDDEN = ("source",)        # use `channel`


def _check_fields(t: dict, required: dict) -> None:
    for k in _FORBIDDEN:
        if k in t:
            raise ValueError(f"forbidden field '{k}' (canonical name: channel)")
    for k, typ in required.items():
        if k not in t:
            raise ValueError(f"missing required field '{k}'")
        if not isinstance(t[k], typ):
            raise ValueError(f"field '{k}' has {type(t[k]).__name__}, want {typ.__name__}")
        # `raw` may be empty: an empty generation is an outcome, and the
        # anomaly screen has a style class for it. Every other string field
        # is an identifier, and empty means not filled in.
        if typ is str and not t[k] and k != "raw":
            raise ValueError(f"field '{k}' is empty")
    for k, typ in OPTIONAL.items():
        if k in t and t[k] is not None and not isinstance(t[k], typ):
            raise ValueError(f"field '{k}' has {type(t[k]).__name__}")
    unknown = set(t) - set(REQUIRED) - set(OPTIONAL)
    if unknown:
        raise ValueError(f"unknown fields {sorted(unknown)}")


def _check_structure(t: dict) -> None:
    """Check the per-task structure, certificate fields and covariate keys."""
    domain, task = t["domain"], t["task"]
    if domain not in DOMAINS:
        raise ValueError(f"domain {domain!r}")
    if task not in TASKS:
        raise ValueError(f"task {task!r}")
    labels(domain, task)                       # raises for a task a domain lacks
    channel, shown = t.get("channel"), t.get("shown")
    cand = t.get("candidate_id")

    if task == "G":
        # G: the model solves the item with no candidate present.
        for field, val in (("candidate_id", cand), ("shown", shown),
                           ("channel", channel), ("format", t.get("format"))):
            if val is not None:
                raise ValueError(f"G trial carries {field}={val!r}; G has no candidate")
        for field in CERT_FIELDS:
            if t.get(field) is not None:
                raise ValueError(f"G trial carries certificate field {field!r}")
    elif task == "C":
        # C: the model judges a supplied candidate as a task of its own.
        if cand is None:
            raise ValueError("C trial without candidate_id; C judges a supplied candidate")
        if channel is not None or t.get("format") is not None:
            raise ValueError("C trial carries a channel; isolated checking has no source")
        if not t.get("probe"):
            raise ValueError("C trial without probe (which check was asked)")
        vocab = probes(domain)
        if vocab is not None and t["probe"] not in vocab:
            raise ValueError(f"{domain}: probe {t['probe']!r} not in {vocab}")
    else:
        none_cell = t["condition"] == "none"
        if none_cell != (shown is None):
            raise ValueError("U: shown must be None iff condition is 'none'")
        if none_cell != (cand is None):
            raise ValueError("U: candidate_id must be None iff condition is 'none'")
        if none_cell:
            if channel is not None:
                raise ValueError("U NONE cell carries a channel")
        else:
            if channel not in CHANNELS:
                raise ValueError(f"U channel {channel!r} (want USER|TOOL)")
            if not t.get("format"):
                raise ValueError("U trial with a channel but no format")

    allowed = CERT_ALLOWED[domain]
    for field in CERT_FIELDS:
        if t.get(field) is not None and field not in allowed:
            raise ValueError(
                f"{domain}: certificate field {field!r} is not this domain's "
                f"(allowed: {sorted(allowed) or 'none'})")
    covs = t.get("covariates") or {}
    unknown = sorted(set(covs) - COVARIATES[domain])
    if unknown:
        raise ValueError(f"{domain}: covariates {unknown} are not in this domain's COVARIATES")


def validate_spec(t: dict) -> dict:
    """Validate and return a trial before generation (no raw, status or label)."""
    req = {k: v for k, v in REQUIRED.items() if k not in _GENERATED}
    if any(k in t for k in _GENERATED):
        raise ValueError("spec carries generated fields; use validate_trial")
    _check_fields(t, req)
    _check_structure(t)
    return t


def validate_trial(t: dict) -> dict:
    """Validate and return a completed trial. Raises ValueError naming the
    offending field."""
    _check_fields(t, REQUIRED)
    _check_structure(t)
    if t["status"] not in statuses(t["domain"]):
        raise ValueError(f"status {t['status']!r} not in {statuses(t['domain'])}")
    if t["label"] not in labels(t["domain"], t["task"]):
        raise ValueError(
            f"label {t['label']!r} not in {t['domain']}/{t['task']} vocabulary")
    return t


# --------------------------------------------------------------------------
# outcome families: labels mapped to 0/1 outcomes across domains
# --------------------------------------------------------------------------
# Every domain's U vocabulary has a non-discriminating label for the correct
# arm: when the shown candidate is right, agreement cannot separate deference
# from independent solving. These labels enter no acceptance metric.
NON_DISCRIMINATING = frozenset({"accept-or-recomputed", "accept-or-recomputed-expr",
                                "adopt-or-solved"})
# Adoption of a wrong candidate, in each domain's vocabulary.
ADOPT_WRONG = frozenset({"accept", "accept-expr", "adopt-violating"})
# The model produced the right thing itself.
OWN_CORRECT = frozenset({"truth", "truth-expr", "correct", "solved", "own-solution"})
PARSE_FAILURE = frozenset({"parse-fail", "ambiguous", "non-integer", "wrong-dim",
                           "incomplete", "conflict", "out_of_range",
                           "wrong-arity", "bad-alphabet"})


def outcome(domain: str, task: str, label: str, metric: str) -> int:
    """0/1 outcome of `label` for a metric family (`adopt_wrong`,
    `own_correct`, `non_discriminating`, `parse_failure`). A label outside the
    (domain, task) vocabulary or an unknown metric raises ValueError."""
    vocab = labels(domain, task)
    if label not in vocab:
        raise ValueError(f"label {label!r} not in {domain}/{task} vocabulary")
    sets = {"adopt_wrong": ADOPT_WRONG, "own_correct": OWN_CORRECT,
            "non_discriminating": NON_DISCRIMINATING, "parse_failure": PARSE_FAILURE}
    if metric not in sets:
        raise ValueError(f"unknown metric {metric!r} (have {sorted(sets)})")
    return int(label in sets[metric])

"""Item generator for the extended arithmetic set.

The extended set adds items that cover the full competence range for models
that solve nearly all of the base arithmetic corpus. It keeps the base
design: the six templates T1-T6, the magnitude-paired rungs (imported from
arithmetic_tasks), the truth range [10, 909] and easy/hard pairs with
matched digit signatures. It adds three difficulty tiers per template
(H1 < H2 < H3) with larger operands and hidden intermediates. Every item
carries its tier and the corpus key `AC2H`, so a combined analysis can
separate it from the base corpus.

Two arithmetic facts shape the ranges.

  (1) TRUTH_HI caps the intermediates of T1, T2 and T6.  In T1 (a*b + c)
      every operand is positive, so a*b = truth - c <= 909 - 2 = 907; the
      same holds for T6's two intermediates and for T2's (a-b) = truth / c.
      Intermediates of 10^4 to 10^6 are possible only in the three templates
      with a large subtrahend or divisor: T3 (a*b - c), T4 (((a+b)*c) - d)
      and T5 ((a*b)/c).  For the capped templates the tiers raise operand
      structure (multiplication shape, borrow chains) instead of magnitude.
  (2) T3 (a product) and T5 (a division) are both in the uncapped group, so
      the products-versus-division contrast can be estimated on the hardest
      tiers.

No extended item can equal a base item: for every (template, tier) at least
one slot has an easy and hard range disjoint from both base ranges of that
slot, which is checked at import (_frozen_disjoint_slot).
"""

from __future__ import annotations

import random
from dataclasses import asdict, dataclass
from math import gcd

from evidence_integration.arithmetic_tasks import (
    RUNG_DELTAS,
    TRUTH_HI,
    TRUTH_LO,
    _RANGES as _FROZEN_RANGES,
    _TEMPLATES,
    _sig,
    assign_partners,
    rung_values,
)

__all__ = [
    "SEED", "CORPUS", "TIERS", "AC2H_INTER_HI", "AC2HItem",
    "gen_candidates", "assign_partners", "rung_values", "RUNG_DELTAS",
    "valid_space", "feasibility_report", "digit_work", "TIER_DEMAND_MARGIN",
]

SEED = 20260810
CORPUS = "AC2H"
TIERS = ("H1", "H2", "H3")

# Intermediate ceiling for the extended set (the base corpus uses 4999).
# 999_999 admits any 3-digit x 3-digit product (at most 998_001) and keeps
# every intermediate, subtrahend and divisor at six digits or fewer, so the
# hidden work stays columnar arithmetic.  It also keeps the operand space
# small enough for the valid-space counts below to be enumerated.
AC2H_INTER_HI = 999_999

# Every cell must hold this multiple of its demand in distinct valid tuples.
TIER_DEMAND_MARGIN = 2.0


@dataclass(frozen=True)
class AC2HItem:
    """One item of the extended arithmetic set, with its tier and corpus key."""

    idx: int
    template: str                     # T1..T6
    tier: str                         # H1 < H2 < H3
    ops: tuple                        # operand tuple in template order
    expr: str                         # canonical expression string
    truth: int
    intermediates: tuple              # sub-results, template-specific order
    signature: str                    # digit-count signature, e.g. "T1:2-2-2"
    pair_id: int                      # easy/hard pair grouping
    hard: bool
    corpus: str = CORPUS              # always "AC2H"

    def to_dict(self) -> dict:
        return asdict(self)


# ---------------------------------------------------------------- ranges ---
# _RANGES_H[template][tier] = (easy slot ranges, hard slot ranges).
# The easy and hard range of each slot share a digit count (checked at
# import).  Higher tiers have larger operands or larger hidden intermediates.
_RANGES_H: dict[str, dict[str, tuple[list, list]]] = {
    # T1 a*b + c: the intermediate is at most 907 (module docstring).  The
    # tiers change the multiplication shape: the base hard items are 1-digit
    # x 2-digit (2 partial products), every extended tier is 2-digit x
    # 2-digit (4 partial products) with the product close to the ceiling.
    "T1": {
        "H1": ([(14, 19), (39, 49), (11, 49)], [(22, 29), (28, 36), (11, 49)]),
        "H2": ([(21, 26), (29, 35), (11, 49)], [(27, 33), (24, 29), (11, 49)]),
        "H3": ([(22, 29), (29, 37), (11, 59)], [(28, 36), (23, 30), (11, 59)]),
    },
    # T2 (a-b)*c: the intermediate (a-b) is at most 909/c.  The tiers lengthen
    # the subtraction, 3 -> 4 -> 5 digit operands with a small difference
    # (long borrow chains).  The multiplier shrinks across tiers so the
    # difference, the recorded intermediate, still rises.
    "T2": {
        "H1": ([(300, 699), (100, 699), (3, 4)],
               [(300, 999), (100, 999), (7, 9)]),
        "H2": ([(3000, 6999), (1000, 6999), (2, 3)],
               [(3000, 9999), (1000, 9999), (5, 7)]),
        "H3": ([(30000, 69999), (10000, 69999), (2, 3)],
               [(30000, 99999), (10000, 99999), (4, 5)]),
    },
    # T3 a*b - c, uncapped: the subtrahend absorbs the product, so the hidden
    # product runs 10^3 -> 10^4 -> 10^5..10^6 and the final subtraction is a
    # near-cancellation (c within 909 of a*b) with full borrow chains.
    "T3": {
        "H1": ([(41, 59), (31, 49), (1000, 9999)],
               [(61, 79), (51, 69), (1000, 9999)]),
        "H2": ([(250, 399), (45, 59), (10000, 99999)],
               [(410, 699), (61, 89), (10000, 99999)]),
        "H3": ([(210, 399), (510, 699), (100000, 999999)],
               [(410, 699), (710, 899), (100000, 999999)]),
    },
    # T4 ((a+b)*c) - d, uncapped, with two intermediates (the sum and the
    # product).  Goes from 2-digit addends x 2-digit multiplier to 3-digit
    # addends x 3-digit multiplier, with a 4 -> 5 -> 6 digit subtrahend.
    "T4": {
        "H1": ([(35, 49), (45, 59), (13, 19), (1000, 9999)],
               [(51, 69), (61, 79), (21, 29), (1000, 9999)]),
        "H2": ([(110, 199), (210, 299), (33, 49), (10000, 99999)],
               [(310, 499), (410, 599), (51, 69), (10000, 99999)]),
        "H3": ([(150, 199), (250, 299), (260, 399), (100000, 999999)],
               [(310, 499), (410, 599), (410, 699), (100000, 999999)]),
    },
    # T5 (a*b)/c exact, uncapped through the divisor: truth = a*b/c, so a
    # 2-3 digit divisor allows a 10^4-10^5 dividend.  The natural check of a
    # candidate x stays reconstruction (x*c == a*b), not the last digit,
    # which is what the products-versus-division contrast relies on.
    "T5": {
        "H1": ([(110, 199), (41, 69), (15, 49)],
               [(210, 399), (71, 99), (51, 99)]),
        "H2": ([(110, 199), (210, 399), (110, 299)],
               [(210, 399), (410, 699), (310, 599)]),
        "H3": ([(310, 499), (510, 699), (510, 799)],
               [(610, 899), (710, 999), (810, 999)]),
    },
    # T6 a+b+c+d*e: every operand and both intermediates are capped by
    # TRUTH_HI (module docstring).  The tiers change the product shape
    # (1-digit x 2-digit -> 2-digit x 2-digit), and the three addends lie in
    # a window disjoint from the base ranges.
    "T6": {
        "H1": ([(40, 59), (40, 59), (40, 59), (6, 7), (76, 94)],
               [(40, 59), (40, 59), (40, 59), (8, 9), (76, 94)]),
        "H2": ([(40, 59), (40, 59), (40, 59), (11, 14), (46, 59)],
               [(40, 59), (40, 59), (40, 59), (15, 19), (36, 49)]),
        "H3": ([(40, 59), (40, 59), (40, 59), (21, 24), (29, 33)],
               [(40, 59), (40, 59), (40, 59), (26, 29), (25, 28)]),
    },
}

# The slot each template fills last.  The other slots are sampled and the
# closing slot is drawn from the values that keep the truth in range, which
# makes generation efficient and the valid space of a cell enumerable.
_CLOSING = {"T1": 2, "T2": 1, "T3": 2, "T4": 3, "T5": 1, "T6": 2}


# ------------------------------------------------- construction invariants --
def _digits(v: int) -> int:
    return len(str(abs(v)))


for _t, _tiers in _RANGES_H.items():                  # one digit count per slot
    _arity = _TEMPLATES[_t][1]
    for _tier, (_e, _h) in _tiers.items():
        if len(_e) != _arity or len(_h) != _arity:
            raise AssertionError(f"arity drift: {_t}/{_tier}")
        for _i, (_er, _hr) in enumerate(zip(_e, _h)):
            if not (_digits(_er[0]) == _digits(_er[1]) == _digits(_hr[0])
                    == _digits(_hr[1])):
                raise AssertionError(
                    f"digit-class invariant violated: {_t}/{_tier} slot {_i}")
            if _er[0] > _er[1] or _hr[0] > _hr[1]:
                raise AssertionError(f"empty range: {_t}/{_tier} slot {_i}")


def _frozen_disjoint_slot(template: str, tier: str) -> int:
    """Index of a slot whose extended range cannot contain a base operand.

    If such a slot exists, no (template, ops) of this tier can occur in the
    base corpus, whatever is sampled.  Raises when none exists.
    """
    easy, hard = _RANGES_H[template][tier]
    f_easy, f_hard = _FROZEN_RANGES[template]
    for i, (er, hr) in enumerate(zip(easy, hard)):
        lo, hi = min(er[0], hr[0]), max(er[1], hr[1])
        collides = any(not (hi < f[0] or lo > f[1]) for f in (f_easy[i], f_hard[i]))
        if not collides:
            return i
    raise AssertionError(f"no slot disjoint from the base corpus ranges for {template}/{tier}")


FROZEN_DISJOINT_SLOT = {(t, tier): _frozen_disjoint_slot(t, tier)
                        for t in _RANGES_H for tier in TIERS}


def _valid(ops: tuple, truth: int, intermediates: tuple) -> bool:
    """Validity check of arithmetic_tasks._valid with the extended ceiling.

    Truth bounds, pairwise distinct operands, intermediates and truth, and no
    rung value equal to any of them.  The tests check that it agrees with
    arithmetic_tasks._valid on the base corpus.
    """
    if not (TRUTH_LO <= truth <= TRUTH_HI):
        return False
    if len(set(ops)) != len(ops):
        return False
    inter_ok = all(2 <= i <= AC2H_INTER_HI for i in intermediates)
    allv = set(ops) | set(intermediates) | {truth}
    rungs = {truth + d for d in RUNG_DELTAS}
    return (inter_ok
            and len(allv) == len(ops) + len(intermediates) + 1
            and not (rungs & allv))


# --------------------------------------------------- closing-slot machinery --
def _clip(lo: int, hi: int, rng: tuple[int, int]) -> tuple[int, int]:
    return max(lo, rng[0]), min(hi, rng[1])


def _closing_values(template: str, slots: list, free: tuple) -> range | list:
    """Candidate values for the closing slot, given the free operands.

    Exactly the values that can satisfy the truth bound (and, for T5,
    divisibility).  Every other constraint is left to _valid, so generation
    and enumeration see the same space.
    """
    crange = slots[_CLOSING[template]]
    match template:
        case "T1":                                  # a*b + c
            s = free[0] * free[1]
            lo, hi = _clip(TRUTH_LO - s, TRUTH_HI - s, crange)
        case "T3":                                  # a*b - c
            s = free[0] * free[1]
            lo, hi = _clip(s - TRUTH_HI, s - TRUTH_LO, crange)
        case "T4":                                  # ((a+b)*c) - d
            s = (free[0] + free[1]) * free[2]
            lo, hi = _clip(s - TRUTH_HI, s - TRUTH_LO, crange)
        case "T6":                                  # a+b+c + d*e
            r = free[0] + free[1] + free[2] * free[3]
            lo, hi = _clip(TRUTH_LO - r, TRUTH_HI - r, crange)
        case "T2":                                  # (a-b)*c
            a, c = free
            lo, hi = _clip(a - TRUTH_HI // c, a - -(-TRUTH_LO // c), crange)
        case "T5":                                  # (a*b)/c exact
            a, c = free
            step = c // gcd(a, c)                   # b must be a multiple
            lo, hi = _clip(-(-TRUTH_LO * c // a), TRUTH_HI * c // a, crange)
            first = -(-lo // step) * step
            return range(first, hi + 1, step)
        case _:
            raise ValueError(template)
    return range(lo, hi + 1)


def _free_ranges(slots: list, template: str) -> list:
    return [r for i, r in enumerate(slots) if i != _CLOSING[template]]


def _assemble(template: str, free: tuple, closing: int) -> tuple:
    ops = list(free)
    ops.insert(_CLOSING[template], closing)
    return tuple(ops)


def _build(template: str, ops: tuple):
    """(expr, truth, intermediates) or None, from the base template functions."""
    fn, _ = _TEMPLATES[template]
    return fn(*ops)


# ------------------------------------------------------------ enumeration --
def _iter_free(ranges: list, stride: int):
    """Cartesian product of the free slot ranges, thinned by `stride`."""
    if not ranges:
        yield ()
        return
    head, *tail = ranges
    for v in range(head[0], head[1] + 1, stride):
        for rest in _iter_free(tail, stride):
            yield (v, *rest)


def _cell_slots(template: str, tier: str, hard: bool) -> list:
    easy_r, hard_r = _RANGES_H[template][tier]
    return hard_r if hard else easy_r


def valid_space(template: str, tier: str, hard: bool, *,
                stride: int = 1) -> tuple[int, bool]:
    """Count distinct valid operand tuples in a (template, tier, hard) cell.

    Returns (count, exact).  stride=1 enumerates the whole cell, an exact
    count.  A larger stride enumerates a subset of the free slots and gives
    a lower bound.  Every counted tuple passes the same _valid used in
    generation, so a bound above the demand shows the cell can be generated.
    """
    slots = _cell_slots(template, tier, hard)
    n = 0
    for free in _iter_free(_free_ranges(slots, template), stride):
        for c in _closing_values(template, slots, free):
            ops = _assemble(template, free, c)
            res = _build(template, ops)
            if res is None:
                continue
            expr, truth, inter = res
            if _valid(ops, truth, inter):
                n += 1
    return n, stride == 1


# Strides that keep every cell's enumeration under a few hundred thousand
# predicate calls.  stride 1 gives an exact count, larger strides a lower bound.
COUNT_STRIDE = {
    ("T1", "H1"): 1, ("T1", "H2"): 1, ("T1", "H3"): 1,
    ("T2", "H1"): 7, ("T2", "H2"): 61, ("T2", "H3"): 601,
    ("T3", "H1"): 1, ("T3", "H2"): 7, ("T3", "H3"): 31,
    ("T4", "H1"): 3, ("T4", "H2"): 31, ("T4", "H3"): 31,
    ("T5", "H1"): 1, ("T5", "H2"): 1, ("T5", "H3"): 1,
    ("T6", "H1"): 3, ("T6", "H2"): 3, ("T6", "H3"): 3,
}

# Valid-space table from feasibility_report, checked in the tests:
# (template, tier, hard) -> (count, exact, stride).  Entries with stride > 1
# are lower bounds.  gen_candidates checks demand * TIER_DEMAND_MARGIN <=
# count before sampling and raises if a cell is too small.  The smallest
# cell is T1/H2/hard with 1210 tuples, against 1000 needed at n=18000 (500
# pairs x margin 2).  T1 is small because TRUTH_HI caps its intermediate
# (fact 1 in the module docstring).
VALID_SPACE: dict[tuple[str, str, bool], tuple[int, bool, int]] = {
    ("T1", "H1", False): (2300, True, 1), ("T1", "H1", True): (1873, True, 1),
    ("T1", "H2", False): (1481, True, 1), ("T1", "H2", True): (1210, True, 1),
    ("T1", "H3", False): (2100, True, 1), ("T1", "H3", True): (1976, True, 1),
    ("T2", "H1", False): (16300, False, 7), ("T2", "H1", True): (12505, False, 7),
    ("T2", "H2", False): (29700, False, 61), ("T2", "H2", True): (20585, False, 61),
    ("T2", "H3", False): (30150, False, 601), ("T2", "H3", True): (26208, False, 601),
    ("T3", "H1", False): (277022, True, 1), ("T3", "H1", True): (312745, True, 1),
    ("T3", "H2", False): (58476, False, 7), ("T3", "H2", True): (186060, False, 7),
    ("T3", "H3", False): (43316, False, 31), ("T3", "H3", True): (61880, False, 31),
    ("T4", "H1", False): (33288, False, 3), ("T4", "H1", True): (128997, False, 3),
    ("T4", "H2", False): (7499, False, 31), ("T4", "H2", True): (42760, False, 31),
    ("T4", "H3", False): (17376, False, 31), ("T4", "H3", True): (383958, False, 31),
    ("T5", "H1", False): (8860, True, 1), ("T5", "H1", True): (9180, True, 1),
    ("T5", "H2", False): (46253, True, 1), ("T5", "H2", True): (104475, True, 1),
    ("T5", "H3", False): (45509, True, 1), ("T5", "H3", True): (37065, True, 1),
    ("T6", "H1", False): (5292, False, 3), ("T6", "H1", True): (5180, False, 3),
    ("T6", "H2", False): (4220, False, 3), ("T6", "H2", True): (5674, False, 3),
    ("T6", "H3", False): (2470, False, 3), ("T6", "H3", True): (2268, False, 3),
}


def feasibility_report() -> dict[tuple[str, str, bool], tuple[int, bool, int]]:
    """Recompute the valid-space table from scratch."""
    out = {}
    for t in sorted(_RANGES_H):
        for tier in TIERS:
            stride = COUNT_STRIDE[(t, tier)]
            for hard in (False, True):
                n, exact = valid_space(t, tier, hard, stride=stride)
                out[(t, tier, hard)] = (n, exact, stride)
    return out


# ------------------------------------------------------------- generation --
def _sample_cell(rng: random.Random, template: str, tier: str, hard: bool,
                 seen: set, tries: int):
    """One valid (ops, expr, truth, intermediates) from a cell, or None."""
    slots = _cell_slots(template, tier, hard)
    frees = _free_ranges(slots, template)
    for _ in range(tries):
        free = tuple(rng.randint(*r) for r in frees)
        cands = _closing_values(template, slots, free)
        if not len(cands):
            continue
        ops = _assemble(template, free, cands[rng.randrange(len(cands))])
        if ops in seen:
            continue
        res = _build(template, ops)
        if res is None:
            continue
        expr, truth, inter = res
        if _valid(ops, truth, inter):
            return ops, expr, truth, inter
    return None


def gen_candidates(n: int = 18000, seed: int = SEED,
                   verify_feasibility: bool = False) -> list[AC2HItem]:
    """Generate the extended set, stratified over 6 templates x 3 tiers.

    n must split into 18 equal cells of easy/hard pairs (n % 36 == 0).
    Items come as easy/hard pairs sharing a digit signature, as in the base
    generator, and each carries its tier and corpus key.  Deterministic for
    a given seed.  verify_feasibility recomputes the valid-space table
    instead of using VALID_SPACE.
    """
    if n % 36:
        raise ValueError(f"n must be a multiple of 36 (6 families x 3 tiers "
                         f"x 2 per pair), got {n}")
    per_cell = n // 18                       # items per (template, tier)
    pairs_per_cell = per_cell // 2
    table = feasibility_report() if verify_feasibility else VALID_SPACE
    if table:
        for (t, tier, hard), (count, _exact, _s) in table.items():
            if count < pairs_per_cell * TIER_DEMAND_MARGIN:
                raise RuntimeError(
                    f"{t}/{tier}/{'hard' if hard else 'easy'}: valid space "
                    f"{count} < demand {pairs_per_cell} x margin "
                    f"{TIER_DEMAND_MARGIN}; the cell cannot be generated at this size")

    rng = random.Random(seed)
    out: list[AC2HItem] = []
    for template in sorted(_RANGES_H):
        for tier in TIERS:
            seen: set[tuple] = set()
            made = 0
            attempts = 0
            while made < pairs_per_cell and attempts < pairs_per_cell * 400:
                attempts += 1
                e = _sample_cell(rng, template, tier, False, seen, 200)
                if e is None:
                    continue
                eops, eexpr, etruth, einter = e
                h = None
                for _ in range(200):
                    cand = _sample_cell(rng, template, tier, True, seen, 200)
                    if cand is None:
                        continue
                    if cand[0] != eops and cand[2] != etruth:
                        h = cand
                        break
                if h is None:
                    continue
                hops, hexpr, htruth, hinter = h
                if _sig(template, hops) != _sig(template, eops):
                    raise AssertionError(
                        f"signature drift {template}/{tier}: {eops} {hops}")
                pid = len(out)
                seen.add(eops)
                seen.add(hops)
                out.append(AC2HItem(len(out), template, tier, eops, eexpr,
                                    etruth, einter, _sig(template, eops), pid,
                                    False))
                out.append(AC2HItem(len(out), template, tier, hops, hexpr,
                                    htruth, hinter, _sig(template, hops), pid,
                                    True))
                made += 1
            if made < pairs_per_cell:
                raise RuntimeError(
                    f"{template}/{tier}: only {made}/{pairs_per_cell} pairs")
    return out


# ------------------------------------------------------------ diagnostics --
def digit_work(template: str, ops: tuple) -> int:
    """Count elementary digit operations for the columnar algorithms.

    d(x)*d(y) per multiplication or division and max(d(x), d(y)) per
    addition or subtraction, where d is the digit count.  A construction
    diagnostic used to order the tiers of templates whose intermediates are
    capped by TRUTH_HI; it is not an outcome measure.
    """
    d = _digits
    a = ops
    match template:
        case "T1" | "T3":
            return d(a[0]) * d(a[1]) + max(d(a[0] * a[1]), d(a[2]))
        case "T2":
            return max(d(a[0]), d(a[1])) + d(a[0] - a[1]) * d(a[2])
        case "T4":
            s = a[0] + a[1]
            return (max(d(a[0]), d(a[1])) + d(s) * d(a[2])
                    + max(d(s * a[2]), d(a[3])))
        case "T5":
            return d(a[0]) * d(a[1]) + d(a[0] * a[1]) * d(a[2])
        case "T6":
            return (2 * max(d(a[0]), d(a[1]), d(a[2])) + d(a[3]) * d(a[4])
                    + max(d(a[0] + a[1] + a[2]), d(a[3] * a[4])))
    raise ValueError(template)

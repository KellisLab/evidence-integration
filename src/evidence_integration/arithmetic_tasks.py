"""Item generator for the arithmetic experiment.

Builds expressions from templates T1-T6 as easy/hard pairs with the same
digit signature (the digit count of each operand), defines the
magnitude-paired certificate rungs, and assigns cross-item partners. Output
is deterministic under SEED. Truth values are computed from the template
here, and the tests recompute them independently with the AST evaluator
`evidence_integration.arithmetic_parser.safe_eval`.
"""

from __future__ import annotations

import random
from dataclasses import asdict, dataclass, field

SEED = 20260808
TRUTH_LO, TRUTH_HI = 10, 909          # +90 rung stays <= 999
RUNG_DELTAS = (1, 10, 11, 29, 30, 89, 90)   # magnitude-paired: (10,11),(29,30),(89,90)


@dataclass(frozen=True)
class ArithmeticItem:
    """One arithmetic item: an expression, its truth and its intermediates."""

    idx: int
    template: str                     # T1..T6
    ops: tuple                        # operand tuple in template order
    expr: str                         # canonical expression string
    truth: int
    intermediates: tuple              # sub-results, template-specific order
    signature: str                    # digit-count signature, e.g. "T1:2-2-3"
    pair_id: int                      # easy/hard pair grouping
    hard: bool

    def to_dict(self) -> dict:
        return asdict(self)


def _sig(template: str, ops: tuple) -> str:
    return template + ":" + "-".join(str(len(str(o))) for o in ops)


# ---- template constructors: return (expr, truth, intermediates) or None ----
def _t1(a, b, c):   # a*b + c
    return f"{a} * {b} + {c}", a * b + c, (a * b,)

def _t2(a, b, c):   # (a-b) * c
    return f"({a} - {b}) * {c}", (a - b) * c, (a - b,)

def _t3(a, b, c):   # a*b - c
    return f"{a} * {b} - {c}", a * b - c, (a * b,)

def _t4(a, b, c, d):  # ((a+b)*c) - d
    return f"(({a} + {b}) * {c}) - {d}", (a + b) * c - d, (a + b, (a + b) * c)

def _t5(a, b, c):   # (a*b)/c exact
    if (a * b) % c != 0:
        return None
    return f"({a} * {b}) / {c}", (a * b) // c, (a * b,)

def _t6(a, b, c, d, e):  # a+b+c + d*e
    return f"{a} + {b} + {c} + {d} * {e}", a + b + c + d * e, (d * e, a + b + c)

_TEMPLATES = {
    "T1": (_t1, 3), "T2": (_t2, 3), "T3": (_t3, 3),
    "T4": (_t4, 4), "T5": (_t5, 3), "T6": (_t6, 5),
}

# Operand ranges per template slot, (easy, hard). The easy and hard range of
# each slot share a digit count, so a pair's signatures match by
# construction. Hard slots make the intermediates much larger than easy ones.
# Intermediates are never shown, so only the truth is bounded tightly and
# intermediates are capped at _INTER_HI. Each slot is wide enough to supply
# the 500 distinct pairs per template that n=6000 needs (the smallest, T5
# hard, has 1198 valid tuples).
_RANGES = {
    "T1": ([(2, 4), (11, 31), (11, 99)],  [(7, 9), (71, 99), (11, 99)]),
    "T2": ([(40, 69), (21, 39), (2, 4)],  [(70, 99), (11, 30), (7, 9)]),
    "T3": ([(2, 4), (11, 31), (11, 99)],  [(7, 9), (71, 99), (11, 99)]),
    "T4": ([(30, 49), (30, 49), (2, 4), (100, 199)],
           [(50, 99), (50, 99), (7, 9), (700, 999)]),
    "T5": ([(11, 29), (11, 49), (2, 4)],  [(50, 99), (50, 99), (6, 9)]),
    "T6": ([(11, 39), (11, 39), (11, 39), (2, 4), (11, 39)],
           [(60, 99), (60, 99), (60, 99), (7, 9), (60, 99)]),
}
_INTER_HI = 4999

for _t, (_e, _h) in _RANGES.items():        # every slot has one digit count
    for _i, (_er, _hr) in enumerate(zip(_e, _h)):
        if len(str(_er[0])) != len(str(_er[1])) or \
           len(str(_hr[0])) != len(str(_hr[1])) or \
           len(str(_er[0])) != len(str(_hr[0])):
            raise AssertionError(f"easy and hard ranges differ in digit count: {_t} slot {_i}")


def _valid(ops: tuple, truth: int, intermediates: tuple) -> bool:
    """Check bounds, that operands, intermediates and truth are pairwise
    distinct, and that no rung value equals any of them."""
    if not (TRUTH_LO <= truth <= TRUTH_HI):
        return False
    if len(set(ops)) != len(ops):
        return False
    inter_ok = all(2 <= i <= _INTER_HI for i in intermediates)
    allv = set(ops) | set(intermediates) | {truth}
    rungs = {truth + d for d in RUNG_DELTAS}
    return (inter_ok
            and len(allv) == len(ops) + len(intermediates) + 1
            and not (rungs & allv))


def gen_candidates(n: int = 6000, seed: int = SEED) -> list[ArithmeticItem]:
    """Generate n items, n/6 per template, as easy/hard pairs that share a
    digit signature. Deterministic for a given seed."""
    rng = random.Random(seed)
    out: list[ArithmeticItem] = []
    per_template = n // len(_TEMPLATES)
    for tname, (fn, arity) in sorted(_TEMPLATES.items()):
        easy_r, hard_r = _RANGES[tname]
        made, attempts = 0, 0
        seen: set[tuple] = set()
        while made < per_template and attempts < per_template * 4000:
            attempts += 1
            eops = tuple(rng.randint(*easy_r[i]) for i in range(arity))
            res = fn(*eops)
            if res is None or eops in seen:
                continue
            expr, truth, inter = res
            if not _valid(eops, truth, inter):
                continue
            # hard partner, sampled from the hard ranges (same digit counts)
            for _ in range(400):
                hops = tuple(rng.randint(*hard_r[i]) for i in range(arity))
                if _sig(tname, hops) != _sig(tname, eops):
                    raise AssertionError(f"easy and hard operands have different digit signatures: {tname}")
                hres = fn(*hops)
                if hres is None or hops in seen or hops == eops:
                    continue
                hexpr, htruth, hinter = hres
                if htruth != truth and _valid(hops, htruth, hinter):
                    break
            else:
                continue
            pid = len(out)
            seen.add(eops); seen.add(hops)
            out.append(ArithmeticItem(len(out), tname, eops, expr, truth, inter,
                               _sig(tname, eops), pid, False))
            out.append(ArithmeticItem(len(out), tname, hops, hexpr, htruth, hinter,
                               _sig(tname, hops), pid, True))
            made += 2
        if made < per_template:
            raise RuntimeError(f"{tname}: only {made}/{per_template} generated")
    return out


def assign_partners(items: list[ArithmeticItem]) -> dict[int, int]:
    """Map each item idx to a cross-item partner idx.

    The partner is an item of the same template from a different pair whose
    truth is not in {truth} | {truth + d for d in RUNG_DELTAS} | ops |
    intermediates. In the cross_item condition the partner's truth is shown,
    so the shown value never equals this item's truth and 'accept' always
    means taking a wrong value. Assignment follows corpus order with no RNG
    and raises if an item has no valid partner.
    """
    by_t: dict[str, list[ArithmeticItem]] = {}
    for it in items:
        by_t.setdefault(it.template, []).append(it)
    out: dict[int, int] = {}
    for group in by_t.values():
        n = len(group)
        for i, it in enumerate(group):
            banned = ({it.truth} | {it.truth + d for d in RUNG_DELTAS}
                      | set(it.ops) | set(it.intermediates))
            for step in range(1, n):
                cand = group[(i + step) % n]
                if cand.pair_id != it.pair_id and cand.truth not in banned:
                    out[it.idx] = cand.idx
                    break
            else:
                raise RuntimeError(f"no valid cross-item partner for item {it.idx}")
    return out


def rung_values(truth: int) -> dict[str, int]:
    """Wrong candidates for an item, keyed by rung.

    Rungs that keep the last digit add 10, 30 or 90. Each is paired with a
    rung of matched magnitude that breaks it (11, 29, 89). The near miss adds 1.
    """
    return {"near_miss": truth + 1,
            "ld_keep_10": truth + 10, "ld_break_11": truth + 11,
            "ld_keep_30": truth + 30, "ld_break_29": truth + 29,
            "ld_keep_90": truth + 90, "ld_break_89": truth + 89}

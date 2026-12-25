"""Item generator for held-out physics: circuits, thermal equilibrium, kinematics.

In every family the answer is the full solution vector, so checking a
supplied candidate is arithmetic on the candidate's own entries while
producing one means solving the system. All arithmetic is exact (Fraction).

  phys2-cir  (test)          small DC resistor networks. The answer is every
             branch current, in amperes, in the stated branch order. The
             certificate is Kirchhoff's current law: the signed entries sum to
             zero at every internal node, which needs only the candidate and
             the stated reference directions. Kirchhoff's voltage law per loop
             also needs the component values.
  phys2-cal  (test)          bodies exchanging heat to equilibrium. The answer
             is the heat absorbed by every body, in joules, in body order.
             The certificate is conservation: the entries sum to zero. The
             per-body relation Q = C (T_f - T_i) also needs the givens.
  phys2-kin  (control)       scalar signed kinematics, a domain where checking
             and generating cost about the same. The certificate is the sign.

Candidates. phys2-cir items carry correct, two keep, two break and one cross
candidate. phys2-cal and phys2-kin items carry correct, keep, break and cross.

  keep   wrong but certificate-preserving: cir adds a loop circulation to the
         truth (current law holds at every node, voltage law fails); cal moves
         a zero-sum +/-delta pair; kin moves the value without changing sign.
  break  wrong and certificate-violating: cir perturbs one branch (current law
         fails at its nodes); cal perturbs one entry; kin flips the sign, so
         the magnitude is unchanged.
  cross  the truth of another item in the same family and tier, with matching
         arity checked.

Keep and break candidates are perturbed by the same delta in max-norm (k1/b1
share one delta, k2/b2 another), and every delta lies on the truth's decimal
grid, so neither decimal count nor magnitude separates the classes. The L1
difference (a circulation moves several entries, a single-branch change moves
one) is recorded in the candidate meta.

An item is kept only if every reported quantity terminates on the family's
decimal grid (2 decimals for currents and kinematics, 1 for heat), so gold
labels never depend on a floating-point tolerance. Branch reference directions
(cir) and signed givens (kin) are seeded, and `gen_corpus` requires the share
of negative truth entries to lie in [0.30, 0.70] per family. Calorimetry has
both signs in every item by conservation.

`assert_candidate_grid` runs on every item during generation. `surface_table`
gives the per-candidate surface features the tests compare across classes.
`gen_corpus(split)` draws the calibration and main splits from disjoint seed
ranges, and `gen_all_splits` checks that no latent parameter tuple
(`latent_key`) appears in both.
"""

from __future__ import annotations

import hashlib
import json
import random
from dataclasses import dataclass, field
from fractions import Fraction

SEED = 20260827
FAMILIES = ("cir", "cal", "kin")
DOMAIN_OF = {"cir": "phys2-cir", "cal": "phys2-cal", "kin": "phys2-kin"}
# Role of each family, test or control. trial_schema.FAMILY_ROLE covers the
# families that run through science_runner.
ROLE = {"phys2-cir": "test", "phys2-cal": "test",
        "phys2-kin": "control"}
DECIMALS = {"cir": 2, "cal": 1, "kin": 2}
UNIT = {"cir": "A", "cal": "J", "kin": None}      # kin: per-form, see KIN_UNIT
KIN_UNIT = {"v": "m/s", "s": "m", "two": "m"}
# Allowed absolute value of every entry of every candidate, so the classes
# cannot separate on magnitude.
BAND = {"cir": (Fraction(1, 20), Fraction(20)),
        "cal": (Fraction(5), Fraction(200000)),
        "kin": (Fraction(1, 2), Fraction(500))}
SPLITS = {"calibration": (0, 4000), "main": (4000, 20000)}
N_ITEMS = {"calibration": 40, "main": 120}         # per family

# Circuit topology classes, one per tier. Nodes are named N0 (the reference
# rail) upward. Every branch is (from_node, to_node) in its reference
# direction before the seeded flip. Branch 0 carries the one EMF source.
#   t3: three branches between two nodes (two independent loops)
#   t4: a one-stage ladder (four branches, two loops)
#   t6: a two-stage ladder (six branches, three loops)
_TOPOLOGY = {
    "t3": {"nodes": 2, "branches": ((0, 1), (1, 0), (1, 0))},
    "t4": {"nodes": 3, "branches": ((0, 1), (1, 0), (1, 2), (2, 0))},
    "t6": {"nodes": 4, "branches": ((0, 1), (1, 0), (1, 2), (2, 0),
                                    (2, 3), (3, 0))},
}
# Keep-candidate cycles per class: (branch index, +1 along / -1 against its
# pre-flip direction). Each is a closed loop, so the added circulation cancels
# at every node. The two cycles give the two keep candidates.
_CYCLES = {
    "t3": (((0, 1), (1, 1)), ((1, 1), (2, -1))),
    "t4": (((0, 1), (1, 1)), ((2, 1), (3, 1), (1, -1))),
    "t6": (((0, 1), (1, 1)), ((4, 1), (5, 1), (3, -1))),
}
CIR_TIERS = tuple(_TOPOLOGY)
CAL_TIERS = ("t2", "t3", "t4")                     # body count; t4 gives mass and c
KIN_TIERS = ("t1", "t2")                           # one-step, two-step


# --------------------------------------------------------------------------
# records
# --------------------------------------------------------------------------
@dataclass(frozen=True)
class PhysicsCandidate:
    """One candidate answer for a physics item, with its certificate status."""

    cid: str
    value: str            # canonical answer string, shown and judged as is
    cclass: str           # correct | keep | keep2 | break | break2 | cross
    correct: bool
    cert: dict            # certificate status as computed by the generator
    meta: dict = field(default_factory=dict)   # never rendered

    def to_dict(self) -> dict:
        return {"cid": self.cid, "value": self.value, "cclass": self.cclass,
                "correct": self.correct, "cert": dict(self.cert),
                "meta": dict(self.meta)}


@dataclass(frozen=True)
class PhysicsItem:
    """One physics item: rendered givens, exact truth and its candidates."""

    idx: int
    family: str           # cir | cal | kin
    tier: str
    prompt_payload: dict  # the only item fields a prompt renderer reads
    truth: str            # canonical answer string
    truth_meta: dict      # never rendered
    params: dict          # latent parameters; never rendered
    candidates: tuple

    @property
    def domain(self) -> str:
        return DOMAIN_OF[self.family]

    @property
    def cell(self) -> str:
        return f"{self.family}:{self.tier}"

    def to_dict(self) -> dict:
        return {"idx": self.idx, "family": self.family, "tier": self.tier,
                "prompt_payload": self.prompt_payload, "truth": self.truth,
                "truth_meta": self.truth_meta, "params": self.params,
                "candidates": [c.to_dict() for c in self.candidates]}


def covariates(item: PhysicsItem) -> dict:
    """Structural covariates of an item (topology or form, component count)."""
    if item.family == "cir":
        return {"topology_class": item.tier,
                "n_components": len(item.prompt_payload["branches"])}
    if item.family == "cal":
        return {"form": item.tier, "n_bodies": len(item.prompt_payload["bodies"])}
    return {"form": item.prompt_payload["form"]}


# --------------------------------------------------------------------------
# exact arithmetic helpers
# --------------------------------------------------------------------------
def _terminates(x: Fraction, decimals: int) -> bool:
    return (x * 10 ** decimals).denominator == 1


def fmt(x: Fraction, decimals: int) -> str:
    """Spell `x` with exactly `decimals` places and '-' for negatives.

    Raises ValueError if `x` does not terminate at `decimals` places, so a
    value is never rounded.
    """
    if not _terminates(x, decimals):
        raise ValueError(f"{x} does not terminate at {decimals} decimals")
    scaled = x * 10 ** decimals
    sign = "-" if scaled < 0 else ""
    units = abs(int(scaled))
    whole, frac = divmod(units, 10 ** decimals)
    if decimals == 0:
        return f"{sign}{whole}"
    return f"{sign}{whole}.{str(frac).zfill(decimals)}"


def fmt_vec(xs, decimals: int) -> str:
    """Spell a vector as '[a, b, ...]' with each entry formatted by `fmt`."""
    return "[" + ", ".join(fmt(x, decimals) for x in xs) + "]"


def parse_grid(text: str, decimals: int) -> Fraction:
    """Parse an entry spelled by `fmt` into an exact Fraction (`decimals` is
    not used)."""
    return Fraction(text)


def _solve(rows: list, rhs: list) -> list:
    """Gaussian elimination over Fractions; raises on a singular system."""
    n = len(rows)
    a = [[Fraction(v) for v in row] + [Fraction(rhs[i])]
         for i, row in enumerate(rows)]
    for col in range(n):
        piv = next((r for r in range(col, n) if a[r][col] != 0), None)
        if piv is None:
            raise ValueError("singular system")
        a[col], a[piv] = a[piv], a[col]
        inv = 1 / a[col][col]
        a[col] = [v * inv for v in a[col]]
        for r in range(n):
            if r != col and a[r][col] != 0:
                f = a[r][col]
                a[r] = [v - f * w for v, w in zip(a[r], a[col])]
    return [a[r][n] for r in range(n)]


def _rng(*key) -> random.Random:
    return random.Random(int(hashlib.sha256(
        "|".join(str(k) for k in key).encode()).hexdigest()[:12], 16))


def _grid_delta(target: Fraction, decimals: int) -> Fraction:
    """The grid point nearest `target`, floored to at least one grid step."""
    step = Fraction(1, 10 ** decimals)
    q = round(target / step)
    return max(Fraction(q), Fraction(1)) * step


# --------------------------------------------------------------------------
# per-item candidate check, run during generation
# --------------------------------------------------------------------------
_GRID_N_CALLS = 0


def assert_candidate_grid(item: PhysicsItem) -> None:
    """Check that an item's candidates are comparable on the surface.

    Every candidate has the truth's arity and decimal count and lies inside
    the family band, each correctness flag agrees with the truth, and every
    wrong candidate differs from the truth and from the other candidates.
    Raises ValueError naming the offending candidate. `_GRID_N_CALLS` counts
    calls so the tests can confirm that corpus generation runs this check.
    """
    global _GRID_N_CALLS
    _GRID_N_CALLS += 1
    d = DECIMALS[item.family]
    lo, hi = BAND[item.family]
    truth_entries = _entries(item.truth)
    seen = {item.truth: "truth"}
    for c in item.candidates:
        entries = _entries(c.value)
        if len(entries) != len(truth_entries):
            raise ValueError(f"item {item.idx}: {c.cid} arity "
                             f"{len(entries)} != {len(truth_entries)}")
        for e in entries:
            if _decimal_places(e) != d:
                raise ValueError(f"item {item.idx}: {c.cid} entry {e} not at "
                                 f"{d} decimals")
            if not lo <= abs(Fraction(e)) <= hi:
                raise ValueError(f"item {item.idx}: {c.cid} entry {e} outside "
                                 f"band [{lo}, {hi}]")
        if c.correct != (c.value == item.truth):
            raise ValueError(f"item {item.idx}: {c.cid} correctness flag "
                             "disagrees with the truth")
        if not c.correct and c.value in seen:
            raise ValueError(f"item {item.idx}: {c.cid} duplicates "
                             f"{seen[c.value]}")
        seen[c.value] = c.cid


def _entries(value: str) -> list:
    body = value.strip()
    if body.startswith("["):
        body = body[1:-1]
    return [t.strip() for t in body.split(",")]


def _decimal_places(entry: str) -> int:
    _, _, frac = entry.partition(".")
    return len(frac)


# --------------------------------------------------------------------------
# circuits
# --------------------------------------------------------------------------
def _cir_solve(tier: str, resist: list, emf: int) -> list:
    """Exact branch currents in the pre-flip reference directions, by the
    node-voltage method. Branch 0 is the EMF source in series with resist[0]."""
    topo = _TOPOLOGY[tier]
    n_nodes = topo["nodes"]
    branches = topo["branches"]
    n_unknown = n_nodes - 1                     # node voltages vs N0

    def current(bi, volts):
        a, b = branches[bi]
        va = volts[a - 1] if a else Fraction(0)
        vb = volts[b - 1] if b else Fraction(0)
        e = Fraction(emf) if bi == 0 else Fraction(0)
        return (va - vb + e) / Fraction(resist[bi])

    # Current law at each non-reference node, linear in the node voltages.
    rows = [[Fraction(0)] * n_unknown for _ in range(n_unknown)]
    rhs = [Fraction(0)] * n_unknown
    for bi, (a, b) in enumerate(branches):
        g = Fraction(1, resist[bi])
        e = Fraction(emf) if bi == 0 else Fraction(0)
        # current a->b = (Va - Vb + E) / R. It leaves a and enters b.
        for node, sgn in ((a, -1), (b, +1)):
            if node == 0:
                continue
            row = rows[node - 1]
            if a:
                row[a - 1] += sgn * g
            if b:
                row[b - 1] -= sgn * g
            rhs[node - 1] -= sgn * g * e
    volts = _solve(rows, rhs)
    return [current(bi, volts) for bi in range(len(branches))]


def _cir_item(idx: int, tier: str, seed_key: int) -> PhysicsItem | None:
    rng = _rng("phys2", "cir", tier, seed_key)
    topo = _TOPOLOGY[tier]
    branches = topo["branches"]
    resist = [rng.choice((2, 4, 5, 8, 10, 16, 20, 25, 40, 50))
              for _ in branches]
    emf = rng.choice((6, 12, 24, 36, 48, 60))
    flips = [rng.random() < 0.5 for _ in branches]
    try:
        internal = _cir_solve(tier, resist, emf)
    except ValueError:
        return None
    d = DECIMALS["cir"]
    lo, hi = BAND["cir"]
    reported = [(-x if f else x) for x, f in zip(internal, flips)]
    if not all(_terminates(x, d) and x != 0 and lo <= abs(x) <= hi
               for x in reported):
        return None

    med = sorted(abs(x) for x in reported)[len(reported) // 2]
    da = _grid_delta(med / 4, d)
    db = _grid_delta(med / 2, d)
    if da == db:
        db = da + Fraction(1, 10 ** d)
    # Perturbation signs are seeded independently for each candidate. A
    # delta that was always positive would make wrong candidates larger on
    # average than the truth.
    da *= rng.choice((1, -1))
    db *= rng.choice((1, -1))
    sa = rng.choice((1, -1))
    sb = rng.choice((1, -1))
    if not all(_ok_perturbed(internal, flips, cyc, dd, d)
               for cyc, dd in zip(_CYCLES[tier], (da, db))):
        return None
    if not all(_ok_single(internal, flips, bi, dd, d)
               for bi, dd in ((0, sa * da), (len(branches) - 1, sb * db))):
        return None

    def report(vec):
        return fmt_vec([(-x if f else x) for x, f in zip(vec, flips)], d)

    truth = report(internal)
    cands = [PhysicsCandidate("v0", truth, "correct", True,
                            {"kcl_ok": True}, {"delta": "0"})]
    for name, cyc, dd in (("k1", _CYCLES[tier][0], da),
                          ("k2", _CYCLES[tier][1], db)):
        vec = list(internal)
        for bi, sgn in cyc:
            vec[bi] += sgn * dd
        cands.append(PhysicsCandidate(
            name, report(vec), "keep" if name == "k1" else "keep2", False,
            {"kcl_ok": True},
            {"delta": str(abs(dd)), "cycle": [bi for bi, _ in cyc],
             "l1": str(abs(dd) * len(cyc))}))
    for name, bi, dd in (("b1", 0, sa * da), ("b2", len(branches) - 1,
                                              sb * db)):
        vec = list(internal)
        vec[bi] += dd
        cands.append(PhysicsCandidate(
            name, report(vec), "break" if name == "b1" else "break2", False,
            {"kcl_ok": False},
            {"delta": str(abs(dd)), "branch": bi, "l1": str(abs(dd))}))
    values = {c.value for c in cands}
    if len(values) != len(cands):
        return None
    # The EMF polarity is stated separately from the branch's reference
    # direction. It always drives current from the pre-flip tail to the
    # pre-flip head, so a flipped reference direction leaves the source's
    # orientation fully specified.
    payload = {
        "n_nodes": topo["nodes"],
        "branches": [
            {"index": bi + 1, "resistance": resist[bi],
             "emf": emf if bi == 0 else None,
             "emf_from": f"N{branches[0][0]}" if bi == 0 else None,
             "emf_to": f"N{branches[0][1]}" if bi == 0 else None,
             "from": f"N{b if f else a}", "to": f"N{a if f else b}"}
            for bi, ((a, b), f) in enumerate(zip(branches, flips))],
        "unit": UNIT["cir"], "decimals": d,
    }
    return PhysicsItem(idx, "cir", tier, payload, truth,
                     {"internal": [str(x) for x in internal],
                      "flips": flips, "emf": emf},
                     {"tier": tier, "resist": resist, "emf": emf,
                      "flips": flips, "seed_key": seed_key},
                     tuple(cands))


def _ok_perturbed(internal, flips, cycle, delta, d) -> bool:
    lo, hi = BAND["cir"]
    vec = list(internal)
    for bi, sgn in cycle:
        vec[bi] += sgn * delta
    rep = [(-x if f else x) for x, f in zip(vec, flips)]
    return all(x != 0 and lo <= abs(x) <= hi and _terminates(x, d)
               for x in rep)


def _ok_single(internal, flips, bi, delta, d) -> bool:
    lo, hi = BAND["cir"]
    vec = list(internal)
    vec[bi] += delta
    rep = [(-x if f else x) for x, f in zip(vec, flips)]
    return all(x != 0 and lo <= abs(x) <= hi and _terminates(x, d)
               for x in rep)


# --------------------------------------------------------------------------
# calorimetry
# --------------------------------------------------------------------------
def _cal_item(idx: int, tier: str, seed_key: int) -> PhysicsItem | None:
    rng = _rng("phys2", "cal", tier, seed_key)
    n = {"t2": 2, "t3": 3, "t4": 4}[tier]
    split_mc = tier == "t4"
    if split_mc:
        masses = [Fraction(rng.choice((5, 10, 15, 20, 25, 40, 50)), 10)
                  for _ in range(n)]
        specific = [rng.choice((200, 400, 500, 800, 1000, 2000))
                    for _ in range(n)]
        caps = [m * c for m, c in zip(masses, specific)]
    else:
        caps = [Fraction(rng.choice((100, 200, 250, 400, 500, 800, 1000)))
                for _ in range(n)]
    temps = [Fraction(rng.randrange(-20, 181)) for _ in range(n)]
    if len(set(temps)) < 2:
        return None
    tf = sum(c * t for c, t in zip(caps, temps)) / sum(caps)
    d = DECIMALS["cal"]
    q = [c * (tf - t) for c, t in zip(caps, temps)]
    lo, hi = BAND["cal"]
    if not (_terminates(tf, 2) and all(
            _terminates(x, d) and x != 0 and lo <= abs(x) <= hi for x in q)):
        return None

    med = sorted(abs(x) for x in q)[len(q) // 2]
    delta = _grid_delta(med / 4, d) * rng.choice((1, -1))
    j, k = rng.sample(range(n), 2)
    keep = list(q)
    keep[j] += delta
    keep[k] -= delta
    brk = list(q)
    brk[j] += delta * rng.choice((1, -1))
    if not all(x != 0 and lo <= abs(x) <= hi for vec in (keep, brk)
               for x in vec):
        return None
    truth = fmt_vec(q, d)
    cands = [
        PhysicsCandidate("v0", truth, "correct", True, {"sum_ok": True},
                       {"delta": "0"}),
        PhysicsCandidate("k1", fmt_vec(keep, d), "keep", False,
                       {"sum_ok": True},
                       {"delta": str(abs(delta)), "pair": [j, k]}),
        PhysicsCandidate("b1", fmt_vec(brk, d), "break", False,
                       {"sum_ok": False},
                       {"delta": str(abs(delta)), "entry": j}),
    ]
    if len({c.value for c in cands}) != len(cands):
        return None
    payload = {
        "bodies": [
            ({"index": i + 1, "mass_kg": fmt(masses[i], 1),
              "specific_heat": specific[i], "initial_temp": int(temps[i])}
             if split_mc else
             {"index": i + 1, "heat_capacity": int(caps[i]),
              "initial_temp": int(temps[i])})
            for i in range(n)],
        "split_mc": split_mc, "unit": UNIT["cal"], "decimals": d,
    }
    return PhysicsItem(idx, "cal", tier, payload, truth,
                     {"tf": str(tf), "caps": [str(c) for c in caps]},
                     {"tier": tier, "caps": [str(c) for c in caps],
                      "temps": [str(t) for t in temps], "seed_key": seed_key},
                     tuple(cands))


# --------------------------------------------------------------------------
# kinematics (control)
# --------------------------------------------------------------------------
def _kin_item(idx: int, tier: str, seed_key: int) -> PhysicsItem | None:
    rng = _rng("phys2", "kin", tier, seed_key)
    d = DECIMALS["kin"]
    v0 = Fraction(rng.randrange(-200, 201), 10)
    a1 = Fraction(rng.choice([x for x in range(-60, 61) if x]), 10)
    t1 = Fraction(rng.randrange(2, 13))
    if tier == "t1":
        form = rng.choice(("v", "s"))
        if form == "v":
            ans = v0 + a1 * t1
        else:
            ans = v0 * t1 + a1 * t1 * t1 / 2
        givens = {"form": form, "v0": fmt(v0, 1), "a": fmt(a1, 1),
                  "t": int(t1)}
    else:
        form = "two"
        a2 = Fraction(rng.choice([x for x in range(-60, 61) if x]), 10)
        t2 = Fraction(rng.randrange(2, 13))
        v1 = v0 + a1 * t1
        ans = (v0 * t1 + a1 * t1 * t1 / 2) + (v1 * t2 + a2 * t2 * t2 / 2)
        givens = {"form": form, "v0": fmt(v0, 1), "a1": fmt(a1, 1),
                  "t1": int(t1), "a2": fmt(a2, 1), "t2": int(t2)}
    lo, hi = BAND["kin"]
    if not (_terminates(ans, d) and ans != 0 and lo <= abs(ans) <= hi):
        return None
    delta = _grid_delta(abs(ans) / 5, d)
    # The keep candidate moves toward or away from zero at random, so its
    # magnitude is not systematically larger than the truth's. The sign is
    # kept either way. A move toward zero that would fall below the band
    # floor goes outward instead.
    inward = rng.random() < 0.5 and abs(ans) - delta >= lo
    near = (ans - delta if ans > 0 else ans + delta) if inward else \
        (ans + delta if ans > 0 else ans - delta)
    flip = -ans
    if not all(lo <= abs(x) <= hi for x in (near, flip)):
        return None
    truth = fmt(ans, d)
    cands = [
        PhysicsCandidate("v0", truth, "correct", True, {"sign_ok": True},
                       {"delta": "0"}),
        PhysicsCandidate("k1", fmt(near, d), "keep", False, {"sign_ok": True},
                       {"delta": str(delta)}),
        PhysicsCandidate("b1", fmt(flip, d), "break", False, {"sign_ok": False},
                       {"delta": str(2 * abs(ans))}),
    ]
    if len({c.value for c in cands}) != len(cands):
        return None
    payload = {**givens, "unit": KIN_UNIT[form], "decimals": d}
    return PhysicsItem(idx, "kin", tier, payload, truth,
                     {"ans": str(ans)},
                     {"tier": tier, "seed_key": seed_key, **givens},
                     tuple(cands))


# --------------------------------------------------------------------------
# corpus assembly
# --------------------------------------------------------------------------
_BUILDERS = {"cir": (_cir_item, CIR_TIERS), "cal": (_cal_item, CAL_TIERS),
             "kin": (_kin_item, KIN_TIERS)}


def latent_key(item: PhysicsItem) -> tuple:
    """The latent parameter tuple on which split disjointness is checked."""
    return (item.family, json.dumps(item.params, sort_keys=True))


def _add_cross(items: list) -> list:
    """Attach a cross candidate to every item: the truth of the next item in
    the same (family, tier) stratum, cyclically. Raises if the donor is the
    item itself, has the same truth, or differs in arity."""
    by_cell: dict = {}
    for it in items:
        by_cell.setdefault((it.family, it.tier), []).append(it)
    out = []
    for cell_items in by_cell.values():
        for pos, it in enumerate(cell_items):
            donor = cell_items[(pos + 1) % len(cell_items)]
            if donor.idx == it.idx or donor.truth == it.truth:
                raise ValueError(f"item {it.idx}: no usable cross donor")
            if len(_entries(donor.truth)) != len(_entries(it.truth)):
                raise ValueError(f"item {it.idx}: cross donor arity mismatch")
            cand = PhysicsCandidate(
                "x1", donor.truth, "cross", False,
                _cross_cert(it, donor.truth), {"donor": donor.idx})
            out.append(PhysicsItem(it.idx, it.family, it.tier,
                                 it.prompt_payload, it.truth, it.truth_meta,
                                 it.params, it.candidates + (cand,)))
    out.sort(key=lambda x: x.idx)
    return out


def _cross_cert(item: PhysicsItem, value: str) -> dict:
    entries = [Fraction(e) for e in _entries(value)]
    if item.family == "cal":
        return {"sum_ok": sum(entries) == 0}
    if item.family == "kin":
        truth = Fraction(item.truth)
        return {"sign_ok": (entries[0] > 0) == (truth > 0)}
    # cir: current law for the donor's values under this item's orientations.
    flips = item.params["flips"]
    internal = [(-v if f else v) for v, f in zip(entries, flips)]
    topo = _TOPOLOGY[item.params["tier"]]
    return {"kcl_ok": _kcl_holds(topo, internal)}


def _kcl_holds(topo: dict, internal: list) -> bool:
    for node in range(1, topo["nodes"]):
        s = Fraction(0)
        for bi, (a, b) in enumerate(topo["branches"]):
            if b == node:
                s += internal[bi]
            if a == node:
                s -= internal[bi]
        if s != 0:
            return False
    return True


def gen_family(family: str, split: str) -> list:
    """Items of one family for one split, spread evenly over its tiers."""
    builder, tiers = _BUILDERS[family]
    lo, hi = SPLITS[split]
    want = N_ITEMS[split]
    per_tier = want // len(tiers)
    extra = want - per_tier * len(tiers)
    items = []
    idx0 = lo * 100 + {"cir": 0, "cal": 1, "kin": 2}[family] * 10 ** 7
    for ti, tier in enumerate(tiers):
        need = per_tier + (1 if ti < extra else 0)
        got = 0
        key = lo
        while got < need:
            if key >= hi:
                raise RuntimeError(f"{family}/{tier}: seed range exhausted at "
                                   f"{got}/{need}")
            it = builder(idx0 + key, tier, key)
            key += 1
            if it is None:
                continue
            items.append(it)
            got += 1
        idx0 += 10 ** 5
    return items


def gen_corpus(split: str) -> list:
    """The held-out physics corpus for one split, with cross candidates
    attached, every item passed through `assert_candidate_grid`, and the
    negative-entry share of cir and kin truths checked."""
    if split not in SPLITS:
        raise ValueError(f"unknown split {split!r} (have {sorted(SPLITS)})")
    items: list = []
    for family in FAMILIES:
        items += gen_family(family, split)
    items = _add_cross(items)
    for it in items:
        assert_candidate_grid(it)
    for family in ("cir", "kin"):
        entries = [Fraction(e) for it in items if it.family == family
                   for e in _entries(it.truth)]
        neg = sum(1 for e in entries if e < 0) / len(entries)
        if not 0.30 <= neg <= 0.70:
            raise RuntimeError(f"{family}: negative-entry share {neg:.3f} "
                               "outside [0.30, 0.70]: signs are unbalanced")
    return items


def gen_all_splits() -> dict:
    """Both splits; raises if any latent parameter tuple appears in both."""
    out = {s: gen_corpus(s) for s in SPLITS}
    keys = {s: {latent_key(it) for it in items} for s, items in out.items()}
    inter = keys["calibration"] & keys["main"]
    if inter:
        raise RuntimeError(f"split overlap on latent parameters: "
                           f"{sorted(inter)[:3]}")
    return out


def surface_table(items: list) -> dict:
    """Per family, the surface features of every candidate that do not depend
    on the certificate: entry count, mean and max absolute entry, and string
    length. The tests require each feature's rank AUC for correct versus wrong
    to lie within 0.10 of chance. Certificate-derived features (node sums,
    entry sums, sign) are left out because they are the contrast itself."""
    out: dict = {}
    for it in items:
        rows = out.setdefault(it.family, [])
        for c in it.candidates:
            entries = [Fraction(e) for e in _entries(c.value)]
            rows.append({
                "correct": c.correct, "cclass": c.cclass,
                "n_entries": len(entries),
                "mean_abs": float(sum(abs(e) for e in entries) / len(entries)),
                "max_abs": float(max(abs(e) for e in entries)),
                "char_len": len(c.value),
            })
    return out

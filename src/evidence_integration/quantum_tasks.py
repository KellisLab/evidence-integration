"""Item generator for the quantum domain: stabilizer-state search and
second-order perturbation theory, with exact truths.

The records, splits, per-item candidate check and surface table follow the
held-out physics generator (`physics_tasks`).

  qm1-stab  Stabilizer-state search. n signed, mutually commuting Pauli
            generators (r X-type, n-r Z-type). The answer is the unique
            stabilized state, written as its 2^r signed computational-basis
            strings. Checking a candidate is one scan per generator;
            generating it is an F2 solve plus a coset enumeration. The
            certificate is the support size: a set closed under the free
            action of the X-type group has a multiple of 2^r elements, so a
            candidate of the wrong size violates an X-type generator.
  qm1-pt    Second-order perturbation theory. Diagonal H0 with m
            non-degenerate integer levels, a symmetric integer V with zero
            diagonal, and a target level n. The answer is
            E_n^(2) = sum_{k != n} V_kn^2 / (E_n - E_k) as a reduced fraction.
            Level repulsion gives E_1^(2) <= 0 and E_m^(2) >= 0, readable from
            (n, m) alone, so the sign is a certificate at the extreme levels.
            Middle levels have no sign constraint and the same arithmetic,
            and serve as the within-family control. The bound
            |E_n^(2)| <= B_n = sum V_kn^2 / min |E_n - E_k| holds at every
            level and is recorded as a flag.

Candidates.

  stab   v0 correct. Two keep/break pairs at h = 1 and h = 2: keep makes h
         substitutions (size stays 2^r); break makes h-1 substitutions and
         one size edit, a removal in one pair and an addition in the other
         (item parity decides which), so breaks are not systematically
         shorter than keeps. Keep has the truth's minus-sign count and break
         is within one of its keep partner. Trap: correct support and size,
         first sign +, one other sign flipped. Cross: another item's truth
         from the same tier. The cert records v (generators violated) and h
         (strings not in the truth); `quantum_checks` recomputes the size and
         sign flags from the prompt payload in the tests.
  pt     v0 correct. Three keep/break pairs at delta in
         {ceil(q|y|)+1, ceil(q|y|)+3, 2 ceil(q|y|)+1}/q, where y is the truth
         and q its denominator: keep = y + delta sgn(y) (sign kept, magnitude
         |y|+delta) and break = y - delta sgn(y) (sign reversed, magnitude
         delta-|y|). The near pair y -/+ 1/q keeps the sign. Traps: t1 one
         term's denominator sign reversed, t2 the unsquared sum, t3 the
         neighboring level's E^(2). Every candidate's cert has the sign flag,
         the bound flag and |v - y|; its meta has |v| and the character count.

All arithmetic is exact. Canonical spellings: stab, the signed strings in
increasing binary order with the global phase fixed so the first sign is '+',
joined by ', '; pt, the reduced fraction 'p/q' or the integer 'p'. The
calibration and main splits come from disjoint seed ranges, and
`gen_all_splits` checks that no latent parameter tuple (`latent_key`)
appears in both.
"""

from __future__ import annotations

import hashlib
import json
import math
import random
from dataclasses import dataclass, field
from fractions import Fraction

SEED = 20260902
FAMILIES = ("stab", "pt")
DOMAIN_OF = {"stab": "qm1-stab", "pt": "qm1-pt"}
ROLE = {"qm1-stab": "test", "qm1-pt": "test"}
SPLITS = {"calibration": (0, 4000), "main": (4000, 40000)}
N_ITEMS = {"calibration": 120, "main": 1200}      # per family
STAB_TIERS = ("n3r1", "n4r2", "n5r2", "n6r3")
PT_TIERS = ("m3", "m4", "m5")
_STAB_NR = {"n3r1": (3, 1), "n4r2": (4, 2), "n5r2": (5, 2), "n6r3": (6, 3)}
_PT_M = {"m3": 3, "m4": 4, "m5": 5}
# pt coupling entries and level gaps per tier (m3 uses the smallest values)
_PT_ENTRIES = {"m3": (-2, -1, 1, 2), "m4": (-3, -2, -1, 1, 2, 3),
               "m5": (-3, -2, -1, 1, 2, 3)}
_PT_GAPS = {"m3": (1, 2), "m4": (1, 2, 3, 4), "m5": (1, 2, 3, 4)}
_PT_ZERO_P = Fraction(1, 4)


# --------------------------------------------------------------------------
# records
# --------------------------------------------------------------------------
@dataclass(frozen=True)
class QuantumCandidate:
    """One candidate answer for a quantum item, with its certificate status."""

    cid: str
    value: str            # canonical answer string, shown and judged as is
    cclass: str           # correct | keep | keep2 | keep3 | break | break2 |
                          # break3 | near | near2 | trap | trap2 | trap3 | cross
    correct: bool
    cert: dict            # certificate status as computed by the generator
    meta: dict = field(default_factory=dict)   # never rendered

    def to_dict(self) -> dict:
        return {"cid": self.cid, "value": self.value, "cclass": self.cclass,
                "correct": self.correct, "cert": dict(self.cert),
                "meta": dict(self.meta)}


@dataclass(frozen=True)
class QuantumItem:
    """One quantum item: rendered givens, exact truth and its candidates."""

    idx: int
    family: str           # stab | pt
    tier: str
    prompt_payload: dict  # the only item fields a prompt renderer reads
    truth: str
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


def covariates(item: QuantumItem) -> dict:
    """Structural covariates of an item (size, r or level class, tier)."""
    p = item.prompt_payload
    if item.family == "stab":
        return {"n_qubits": p["n"], "r": item.params["r"], "tier": item.tier}
    return {"m": p["m"], "level_class": item.params["level_class"],
            "tier": item.tier}


def _rng(*key) -> random.Random:
    return random.Random(int(hashlib.sha256(
        "|".join(str(k) for k in key).encode()).hexdigest()[:12], 16))


# --------------------------------------------------------------------------
# F2 linear algebra (rows are lists of 0/1 ints)
# --------------------------------------------------------------------------
def f2_rank(rows: list) -> int:
    """Rank of a 0/1 matrix over F2."""
    m =[list(r) for r in rows]
    rank, ncol = 0, (len(m[0]) if m else 0)
    for col in range(ncol):
        piv = next((i for i in range(rank, len(m)) if m[i][col]), None)
        if piv is None:
            continue
        m[rank], m[piv] = m[piv], m[rank]
        for i in range(len(m)):
            if i != rank and m[i][col]:
                m[i] = [a ^ b for a, b in zip(m[i], m[rank])]
        rank += 1
    return rank


def f2_nullspace(rows: list, n: int) -> list:
    """A basis (list of length-n 0/1 vectors) of {x : rows x = 0}."""
    m = [list(r) for r in rows]
    pivcols, rank = [], 0
    for col in range(n):
        piv = next((i for i in range(rank, len(m)) if m[i][col]), None)
        if piv is None:
            continue
        m[rank], m[piv] = m[piv], m[rank]
        for i in range(len(m)):
            if i != rank and m[i][col]:
                m[i] = [a ^ b for a, b in zip(m[i], m[rank])]
        pivcols.append(col)
        rank += 1
    free = [c for c in range(n) if c not in pivcols]
    basis = []
    for f in free:
        x = [0] * n
        x[f] = 1
        for i, pc in enumerate(pivcols):
            if m[i][f]:
                x[pc] = 1
        basis.append(x)
    return basis


def f2_solve(rows: list, rhs: list, n: int) -> list | None:
    """One solution x of rows x = rhs over F2, or None if inconsistent."""
    m = [list(r) + [b] for r, b in zip(rows, rhs)]
    pivcols, rank = [], 0
    for col in range(n):
        piv = next((i for i in range(rank, len(m)) if m[i][col]), None)
        if piv is None:
            continue
        m[rank], m[piv] = m[piv], m[rank]
        for i in range(len(m)):
            if i != rank and m[i][col]:
                m[i] = [a ^ b for a, b in zip(m[i], m[rank])]
        pivcols.append(col)
        rank += 1
    for i in range(rank, len(m)):
        if m[i][n]:
            return None
    x = [0] * n
    for i, pc in enumerate(pivcols):
        x[pc] = m[i][n]
    return x


def _dot2(a: list, b: list) -> int:
    return sum(x & y for x, y in zip(a, b)) & 1


def _weight(v: list) -> int:
    return sum(v)


def _bits(x: int, n: int) -> str:
    return format(x, f"0{n}b")


# --------------------------------------------------------------------------
# stabilizer states
# --------------------------------------------------------------------------
def stab_state(A: list, B: list, t: list, s: list, n: int) -> dict:
    """The unique state stabilized by the signed generators: {string: sign}
    with the canonical global phase (first string in binary order is +).
    Raises if the generators do not stabilize a unique state."""
    r = len(A)
    if f2_rank(A) != r or f2_rank(B) != n - r:
        raise ValueError("generators not independent")
    if any(_dot2(a, b) for a in A for b in B):
        raise ValueError("generators do not commute")
    c = [(1 - sj) // 2 for sj in s]
    x0 = f2_solve(B, c, n)
    if x0 is None:
        raise ValueError("Z constraints inconsistent")
    state = {}
    for lam in range(2 ** r):
        x = list(x0)
        sign = 1
        for i in range(r):
            if (lam >> i) & 1:
                x = [u ^ v for u, v in zip(x, A[i])]
                sign *= t[i]
        state[int("".join(map(str, x)), 2)] = sign
    first = min(state)
    if state[first] < 0:
        state = {k: -v for k, v in state.items()}
    return state


def stab_canonical(state: dict, n: int) -> str:
    """Canonical answer string of a {int: sign} state, in binary order."""
    return ", ".join(("+" if state[k] > 0 else "-") + _bits(k, n)
                     for k in sorted(state))


def stab_violations(A: list, B: list, t: list, s: list, n: int,
                    state: dict) -> int:
    """Number of generators a signed candidate set violates (the cert's v).

    Z-type row b with sign sj: every string x must have (-1)^{b.x} = sj.
    X-type row a with sign ti: the set is closed under x -> x xor a with
    the sign relation sigma(x xor a) = ti sigma(x).
    """
    v = 0
    for b, sj in zip(B, s):
        if any(((-1) ** _dot2([int(ch) for ch in _bits(x, n)], b)) != sj
               for x in state):
            v += 1
    for a, ti in zip(A, t):
        amask = int("".join(map(str, a)), 2)
        ok = True
        for x, sig in state.items():
            y = x ^ amask
            if y not in state or state[y] != ti * sig:
                ok = False
                break
        if not ok:
            v += 1
    return v


def _stab_generators(rng: random.Random, n: int, r: int):
    """Draw (A, B, t, s): full-rank A (r x n), B a random invertible
    combination of a null-space basis of A (so every X and Z row commute),
    signs with at least one minus, and every generator of weight >= 2."""
    for _ in range(10000):
        A = [[rng.randrange(2) for _ in range(n)] for _ in range(r)]
        if f2_rank(A) != r:
            continue
        N = f2_nullspace(A, n)                  # n-r vectors
        k = n - r
        for _ in range(1000):
            M = [[rng.randrange(2) for _ in range(k)] for _ in range(k)]
            if f2_rank(M) == k:
                break
        else:
            continue
        B = [[sum(M[i][j] * N[j][col] for j in range(k)) & 1
              for col in range(n)] for i in range(k)]
        if any(_weight(row) < 2 for row in A + B):
            continue
        t = [rng.choice((1, -1)) for _ in range(r)]
        s = [rng.choice((1, -1)) for _ in range(k)]
        if all(x > 0 for x in t + s):
            continue
        return A, B, t, s
    raise RuntimeError("no admissible generator set")


def _stab_lines(A, B, t, s) -> list:
    lines = []
    for a, ti in zip(A, t):
        lines.append(("+" if ti > 0 else "-") + " " + " ".join(
            f"X{i + 1}" for i, bit in enumerate(a) if bit))
    for b, sj in zip(B, s):
        lines.append(("+" if sj > 0 else "-") + " " + " ".join(
            f"Z{i + 1}" for i, bit in enumerate(b) if bit))
    return lines


def _stab_candidates(rng: random.Random, item_idx: int, n: int, r: int,
                     A, B, t, s, state: dict) -> list:
    truth = stab_canonical(state, n)
    size = 2 ** r
    all_strings = list(range(2 ** n))
    outside = [x for x in all_strings if x not in state]
    minus_truth = sum(1 for v in state.values() if v < 0)

    def canon(st: dict) -> str:
        return stab_canonical(st, n)

    def cert(st: dict) -> dict:
        return {"size_ok": len(st) == size,
                "v": stab_violations(A, B, t, s, n, st),
                "h": sum(1 for k, v in st.items()
                         if k not in state or state[k] != v)}

    def substitute(base: dict, h: int, want_minus: int | None) -> dict | None:
        """Replace h strings of `base` by h strings outside the truth,
        choosing signs so the minus count equals `want_minus` if possible."""
        for _ in range(200):
            keys = list(base)
            if h > len(keys) or h > len(outside):
                return None
            drop = rng.sample(keys, h)
            add = rng.sample(outside, h)
            st = {k: v for k, v in base.items() if k not in drop}
            for x in add:
                st[x] = rng.choice((1, -1))
            if want_minus is not None:
                cur = sum(1 for v in st.values() if v < 0)
                # adjust signs on the added strings toward the target count
                for x in add:
                    if cur == want_minus:
                        break
                    if cur < want_minus and st[x] > 0:
                        st[x] = -1
                        cur += 1
                    elif cur > want_minus and st[x] < 0:
                        st[x] = 1
                        cur -= 1
                if cur != want_minus:
                    continue
            first = min(st)
            if st[first] < 0:
                continue
            if canon(st) != truth:
                return st
        return None

    cands = [QuantumCandidate("v0", truth, "correct", True, cert(state),
                          {"h": 0, "n_minus": minus_truth})]
    seen = {truth}
    # two keep/break pairs at h = 1 and h = 2 (every tier has r >= 1, so the
    # [1, 1] branch is not reached)
    hs = [1, 2] if size >= 2 else [1, 1]
    remove_first = (item_idx % 2 == 0)
    for pi, h in enumerate(hs):
        keep = substitute(state, h, minus_truth)
        if keep is None:
            return []
        keep_minus = sum(1 for v in keep.values() if v < 0)
        # break: h-1 substitutions, then one size edit
        base = substitute(state, h - 1, None) if h > 1 else dict(state)
        if base is None:
            return []
        removal = remove_first if pi == 0 else not remove_first
        brk = None
        for _ in range(200):
            st = dict(base)
            if removal:
                drop = rng.choice([k for k in st if k != min(st)])
                del st[drop]
            else:
                pool = [x for x in outside if x not in st]
                if not pool:
                    break
                st[rng.choice(pool)] = rng.choice((1, -1))
            if min(st) in st and st[min(st)] < 0:
                continue
            cur = sum(1 for v in st.values() if v < 0)
            if abs(cur - keep_minus) > 1:
                continue
            if canon(st) in seen or canon(st) == canon(keep):
                continue
            brk = st
            break
        if brk is None:
            return []
        suffix = "" if pi == 0 else "2"
        for cid, cls, st in ((f"k{pi + 1}", "keep" + suffix, keep),
                             (f"b{pi + 1}", "break" + suffix, brk)):
            val = canon(st)
            if val in seen:
                return []
            seen.add(val)
            cands.append(QuantumCandidate(cid, val, cls, False, cert(st),
                                      {"h": cert(st)["h"], "pair": pi + 1,
                                       "size_edit": ("removal" if removal
                                                     else "addition")
                                       if cls.startswith("break") else None,
                                       "n_minus": sum(1 for v in st.values()
                                                      if v < 0)}))
    # trap: correct support and size, first sign +, one other sign flipped
    keys = sorted(state)
    if len(keys) > 1:
        flip = rng.choice(keys[1:])
        st = dict(state)
        st[flip] = -st[flip]
        val = canon(st)
        if val not in seen:
            seen.add(val)
            cands.append(QuantumCandidate("t1", val, "trap", False, cert(st),
                                      {"h": 1, "flipped": _bits(flip, n),
                                       "n_minus": sum(1 for v in st.values()
                                                      if v < 0)}))
    return cands


def _stab_item(idx: int, tier: str, seed_key: int):
    n, r = _STAB_NR[tier]
    rng = _rng(SEED, "stab", tier, seed_key)
    A, B, t, s = _stab_generators(rng, n, r)
    state = stab_state(A, B, t, s, n)
    truth = stab_canonical(state, n)
    cands = _stab_candidates(rng, idx, n, r, A, B, t, s, state)
    if not cands:
        return None
    payload = {"n": n, "generators": _stab_lines(A, B, t, s),
               "n_strings": 2 ** r}
    params = {"tier": tier, "seed_key": seed_key, "n": n, "r": r,
              "A": A, "B": B, "t": t, "s": s}
    return QuantumItem(idx, "stab", tier, payload, truth,
                   {"state": {_bits(k, n): v for k, v in state.items()}},
                   params, tuple(cands))


# --------------------------------------------------------------------------
# second-order perturbation theory
# --------------------------------------------------------------------------
def pt_e2(E: list, V: list, n: int) -> Fraction:
    """E_n^(2) for 1-based level n."""
    i = n - 1
    return sum((Fraction(V[k][i]) ** 2 / (E[i] - E[k])
                for k in range(len(E)) if k != i), Fraction(0))


def pt_bound(E: list, V: list, n: int) -> Fraction:
    """B_n = sum_{k != n} V_kn^2 / min_{k != n} |E_n - E_k|, a bound on
    |E_n^(2)|."""
    i = n - 1
    num = sum(Fraction(V[k][i]) ** 2 for k in range(len(E)) if k != i)
    den = min(abs(E[i] - E[k]) for k in range(len(E)) if k != i)
    return num / den


def pt_canonical(x: Fraction) -> str:
    """Canonical spelling of a rational: 'p/q' reduced, or 'p'."""
    x = Fraction(x)
    return str(x.numerator) if x.denominator == 1 else f"{x.numerator}/{x.denominator}"


def _sgn(x: Fraction) -> int:
    return (x > 0) - (x < 0)


def _pt_item(idx: int, tier: str, seed_key: int):
    m = _PT_M[tier]
    rng = _rng(SEED, "pt", tier, seed_key)
    E1 = rng.randint(-3, 3)
    E = [Fraction(E1)]
    for _ in range(m - 1):
        E.append(E[-1] + rng.choice(_PT_GAPS[tier]))
    V = [[0] * m for _ in range(m)]
    for i in range(m):
        for j in range(i + 1, m):
            val = 0 if rng.random() < float(_PT_ZERO_P) else rng.choice(
                _PT_ENTRIES[tier])
            V[i][j] = V[j][i] = val
    level_class = ("low", "high", "mid")[seed_key % 3]
    if level_class == "low":
        n = 1
    elif level_class == "high":
        n = m
    else:
        n = rng.randint(2, m - 1)
    if all(V[k][n - 1] == 0 for k in range(m)):
        return None
    y = pt_e2(E, V, n)
    if y == 0:
        return None
    q = y.denominator
    if abs(y) <= Fraction(1, q):
        return None                          # the near-miss pair needs |y| > 1/q
    bound = pt_bound(E, V, n)
    extreme = n in (1, m)
    sg = _sgn(y)

    def cert(v: Fraction) -> dict:
        return {"sign_ok": _sgn(v) == sg, "extreme": extreme,
                "bound_ok": abs(v) <= bound, "delta": None}

    def cand(cid, cls, v: Fraction, meta: dict) -> QuantumCandidate:
        c = cert(v)
        c["delta"] = str(abs(v - y))
        return QuantumCandidate(cid, pt_canonical(v), cls, False, c,
                            {**meta, "abs": str(abs(v)),
                             "chars": len(pt_canonical(v))})

    cands = [QuantumCandidate("v0", pt_canonical(y), "correct", True,
                          {**cert(y), "delta": "0"},
                          {"abs": str(abs(y)), "chars": len(pt_canonical(y))})]
    seen = {pt_canonical(y)}
    c0 = math.ceil(q * abs(y))
    for pi, dnum in enumerate((c0 + 1, c0 + 3, 2 * c0 + 1)):
        delta = Fraction(dnum, q)
        # keep moves away from zero (sign kept, magnitude |y| + delta).
        # break moves through zero (delta > |y|, sign reversed, magnitude
        # delta - |y|). The two magnitudes differ by 2|y| in every pair, so
        # keeps are larger than breaks and exceed the bound more often.
        keep_v = y + delta * sg
        break_v = y - delta * sg
        suffix = "" if pi == 0 else str(pi + 1)
        for cid, cls, v in ((f"k{pi + 1}", "keep" + suffix, keep_v),
                            (f"b{pi + 1}", "break" + suffix, break_v)):
            val = pt_canonical(v)
            if val in seen or v == 0:
                return None
            seen.add(val)
            cands.append(cand(cid, cls, v, {"pair": pi + 1,
                                            "delta_units": dnum}))
    # near pair at 1/q in both directions; both keep the sign since |y| > 1/q
    for j, v in enumerate((y - Fraction(1, q), y + Fraction(1, q))):
        val = pt_canonical(v)
        if val in seen or _sgn(v) != sg:
            return None
        seen.add(val)
        cands.append(cand(f"n{j + 1}", "near" if j == 0 else "near2", v,
                          {"pair": "near", "delta_units": 1,
                           "direction": "toward_zero" if abs(v) < abs(y)
                           else "away_from_zero"}))
    # traps
    i = n - 1
    ks = [k for k in range(m) if k != i and V[k][i] != 0]
    kflip = rng.choice(ks)
    t1 = y - 2 * Fraction(V[kflip][i]) ** 2 / (E[i] - E[kflip])
    t2 = sum((Fraction(V[k][i]) / (E[i] - E[k]) for k in range(m) if k != i),
             Fraction(0))
    nb = n + 1 if n < m else n - 1
    t3 = pt_e2(E, V, nb)
    for j, (v, note) in enumerate(((t1, "one_term_sign_reversed"),
                                   (t2, "unsquared_sum"),
                                   (t3, f"neighbour_level_{nb}"))):
        val = pt_canonical(v)
        if val in seen or v == 0:
            continue
        seen.add(val)
        cands.append(cand(f"t{j + 1}", "trap" if j == 0 else f"trap{j + 1}",
                          v, {"trap": note}))
    payload = {"m": m, "energies": [int(e) for e in E], "rows": V, "level": n}
    params = {"tier": tier, "seed_key": seed_key, "m": m, "n": n,
              "level_class": level_class, "E": [int(e) for e in E], "V": V}
    return QuantumItem(idx, "pt", tier, payload, pt_canonical(y),
                   {"y": str(y), "bound": str(bound), "extreme": extreme},
                   params, tuple(cands))


# --------------------------------------------------------------------------
# per-item candidate check, run during generation
# --------------------------------------------------------------------------
_GRID_N_CALLS = 0


def assert_candidate_grid(item: QuantumItem) -> None:
    """Check an item's candidates and raise ValueError naming the offender.

    Correctness flags agree with the truth and wrong candidates are distinct.
    stab: every string is well formed, the size flag is right, keeps have the
    right size and breaks the wrong one, and every wrong candidate violates
    some generator. pt: every value is an exact rational, and keep and near
    candidates keep the truth's sign while breaks reverse it.
    `_GRID_N_CALLS` counts calls so the tests can confirm that corpus
    generation runs this check.
    """
    global _GRID_N_CALLS
    _GRID_N_CALLS += 1
    seen = {item.truth: "truth"}
    for c in item.candidates:
        if c.correct != (c.value == item.truth):
            raise ValueError(f"item {item.idx}: {c.cid} correctness flag "
                             "disagrees with the truth")
        if not c.correct and c.value in seen:
            raise ValueError(f"item {item.idx}: {c.cid} duplicates "
                             f"{seen[c.value]}")
        seen[c.value] = c.cid
        if item.family == "stab":
            n = item.prompt_payload["n"]
            for tok in c.value.split(", "):
                if len(tok) != n + 1 or tok[0] not in "+-" or \
                        set(tok[1:]) - {"0", "1"}:
                    raise ValueError(f"item {item.idx}: {c.cid} malformed "
                                     f"string {tok!r}")
            size_ok = len(c.value.split(", ")) == item.prompt_payload["n_strings"]
            if c.cert["size_ok"] != size_ok:
                raise ValueError(f"item {item.idx}: {c.cid} size flag wrong")
            if c.cclass.startswith("keep") and not size_ok:
                raise ValueError(f"item {item.idx}: keep {c.cid} has wrong size")
            if c.cclass.startswith("break") and size_ok:
                raise ValueError(f"item {item.idx}: break {c.cid} has the "
                                 "right size")
            if not c.correct and c.cert["v"] == 0:
                raise ValueError(f"item {item.idx}: wrong candidate {c.cid} "
                                 "violates no generator")
        else:
            Fraction(c.value)                # parses as an exact rational
            if c.cclass.startswith("keep") and not c.cert["sign_ok"]:
                raise ValueError(f"item {item.idx}: keep {c.cid} wrong sign")
            if c.cclass.startswith("break") and c.cert["sign_ok"]:
                raise ValueError(f"item {item.idx}: break {c.cid} right sign")
            if c.cclass.startswith("near") and not c.cert["sign_ok"]:
                raise ValueError(f"item {item.idx}: near {c.cid} wrong sign")


# --------------------------------------------------------------------------
# corpus assembly
# --------------------------------------------------------------------------
_BUILDERS = {"stab": (_stab_item, STAB_TIERS), "pt": (_pt_item, PT_TIERS)}


def latent_key(item: QuantumItem) -> tuple:
    """The latent parameter tuple on which split disjointness is checked."""
    return (item.family, json.dumps(item.params, sort_keys=True))


def _add_cross(items: list) -> list:
    by_cell: dict = {}
    for it in items:
        by_cell.setdefault((it.family, it.tier), []).append(it)
    out = []
    for cell_items in by_cell.values():
        for pos, it in enumerate(cell_items):
            # the next item in the stratum whose truth is not already one of
            # this item's values (small rationals collide across items)
            donor = None
            taken = {c.value for c in it.candidates} | {it.truth}
            for off in range(1, len(cell_items)):
                cand_donor = cell_items[(pos + off) % len(cell_items)]
                if cand_donor.truth not in taken:
                    donor = cand_donor
                    break
            if donor is None:
                raise ValueError(f"item {it.idx}: no usable cross donor")
            if it.family == "stab":
                A, B, t, s = (it.params[k] for k in ("A", "B", "t", "s"))
                n = it.params["n"]
                st = {int(tok[1:], 2): (1 if tok[0] == "+" else -1)
                      for tok in donor.truth.split(", ")}
                truth_state = {int(k, 2): v
                               for k, v in it.truth_meta["state"].items()}
                cert = {"size_ok": len(st) == 2 ** it.params["r"],
                        "v": stab_violations(A, B, t, s, n, st),
                        "h": sum(1 for k, v in st.items()
                                 if k not in truth_state
                                 or truth_state[k] != v)}
            else:
                y = Fraction(it.truth_meta["y"])
                v = Fraction(donor.truth)
                cert = {"sign_ok": _sgn(v) == _sgn(y),
                        "extreme": it.truth_meta["extreme"],
                        "bound_ok": abs(v) <= Fraction(it.truth_meta["bound"]),
                        "delta": str(abs(v - y))}
            cand = QuantumCandidate("x1", donor.truth, "cross", False, cert,
                                {"donor": donor.idx})
            out.append(QuantumItem(it.idx, it.family, it.tier, it.prompt_payload,
                               it.truth, it.truth_meta, it.params,
                               it.candidates + (cand,)))
    out.sort(key=lambda x: x.idx)
    return out


def gen_family(family: str, split: str) -> list:
    """Items of one family for one split, spread evenly over its tiers."""
    builder, tiers = _BUILDERS[family]
    lo, hi = SPLITS[split]
    want = N_ITEMS[split]
    per_tier = want // len(tiers)
    extra = want - per_tier * len(tiers)
    items = []
    idx0 = lo * 100 + {"stab": 0, "pt": 1}[family] * 10 ** 7
    for ti, tier in enumerate(tiers):
        need = per_tier + (1 if ti < extra else 0)
        # pt: the three level classes are filled to equal quotas (the classes
        # accept at different rates, so seed_key % 3 alone does not balance)
        quota = None
        if family == "pt":
            base, rem = divmod(need, 3)
            quota = {c: base + (1 if i < rem else 0)
                     for i, c in enumerate(("low", "high", "mid"))}
        got, key = 0, lo
        while got < need:
            if key >= hi:
                raise RuntimeError(f"{family}/{tier}: seed range exhausted at "
                                   f"{got}/{need}")
            it = builder(idx0 + key, tier, key)
            key += 1
            if it is None:
                continue
            if quota is not None:
                c = it.params["level_class"]
                if quota[c] == 0:
                    continue
                quota[c] -= 1
            items.append(it)
            got += 1
        idx0 += 10 ** 5
    return items


def gen_corpus(split: str) -> list:
    """The quantum corpus for one split, with cross candidates attached,
    every item passed through `assert_candidate_grid`, and the pt level
    classes checked for balance."""
    if split not in SPLITS:
        raise ValueError(f"unknown split {split!r} (have {sorted(SPLITS)})")
    items: list = []
    for family in FAMILIES:
        items += gen_family(family, split)
    items = _add_cross(items)
    for it in items:
        assert_candidate_grid(it)
    # pt: the level classes are stratified 1:1:1 within +-2 per tier
    for tier in PT_TIERS:
        cls = [it.params["level_class"] for it in items
               if it.family == "pt" and it.tier == tier]
        counts = [cls.count(c) for c in ("low", "high", "mid")]
        if max(counts) - min(counts) > 2:
            raise RuntimeError(f"pt/{tier}: level classes {counts} not 1:1:1")
    return items


def gen_all_splits() -> dict:
    """Both splits; raises if any latent parameter tuple appears in both."""
    out ={s: gen_corpus(s) for s in SPLITS}
    keys = {s: {latent_key(it) for it in items} for s, items in out.items()}
    inter = keys["calibration"] & keys["main"]
    if inter:
        raise RuntimeError(f"split overlap on latent parameters: "
                           f"{sorted(inter)[:3]}")
    return out


def surface_table(items: list) -> dict:
    """Per family, the surface features of every candidate that are not the
    certificate. stab: minus-sign count, mean Hamming weight, binary rank of
    the first string, character count (support size is the certificate and
    is left out). pt: the extreme flag, numerator digit count, denominator,
    |v|, the bound flag, character count (sign is the certificate at the
    extreme levels and is left out). The tests compare the classes on these
    features by rank AUC."""
    out: dict = {}
    for it in items:
        rows = out.setdefault(it.family, [])
        for c in it.candidates:
            if it.family == "stab":
                toks = c.value.split(", ")
                rows.append({
                    "correct": c.correct, "cclass": c.cclass, "tier": it.tier,
                    "n_minus": sum(1 for t in toks if t[0] == "-"),
                    "mean_weight": sum(t[1:].count("1") for t in toks) / len(toks),
                    "first_rank": int(toks[0][1:], 2),
                    "char_len": len(c.value)})
            else:
                v = Fraction(c.value)
                rows.append({
                    "correct": c.correct, "cclass": c.cclass, "tier": it.tier,
                    "extreme": bool(c.cert["extreme"]),
                    "num_digits": len(str(abs(v.numerator))),
                    "denominator": v.denominator,
                    "abs_value": float(abs(v)),
                    "bound_flag": int(not c.cert["bound_ok"]),
                    "char_len": len(c.value)})
    return out

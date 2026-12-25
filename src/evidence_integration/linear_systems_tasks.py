"""Generator for the linear-systems corpus.

Three families, all deterministic under SEED:

F1  square integer systems Ax = b with unit determinant. Candidates x̂ have
    exactly k satisfied rows, k in 0..m, and every violated row has the same
    residual magnitude, one of the rungs in F1_RUNGS.
F2  eigenpairs: integer A with known integer eigenpairs. Candidates (v̂, λ̂)
    are graded into six bands of r² = ‖Av̂ − λ̂v̂‖², the lowest being r = 0
    (a true eigenpair).
IN  underdetermined by one: every candidate is an exact solution, so the row
    certificate carries no information. The question asked is whether x̂ is
    the minimal-norm solution, which needs the solve.

F1 builds A from unit-triangular integer factors, so |det A| = 1. Then
e = A⁻¹r is an integer vector for every integer residual vector r, and any
pattern of satisfied rows with any residual magnitude is realized by the
integer candidate x̂ = x + e. With |det A| = D > 1 some residuals are forced
onto multiples of a divisor of D and the rungs could not be held fixed across
items. Conditioning is controlled by |det A| = 1 together with a cap on
‖A⁻¹‖_max, which bounds the error by the residual (‖x̂ − x‖ ≤ ‖A⁻¹‖·‖r‖) and so
keeps the row certificate informative. cond_frob_sq = ‖A‖_F²·‖A⁻¹‖_F², an
exact integer upper bound on cond₂(A)², is recorded per item and capped per
difficulty class.

Candidates are drawn from exact enumerations: for F1 all C(m, k) satisfied-row
sets times 2^(m−k) sign patterns (f1_realizations), for F2 and IN the grids in
f2_enumerate and in_orthogonal_pool. A matrix that cannot fill every cell is
rejected, and gen_corpus raises with the per-reason rejection census if a cell
exhausts its draw budget.

Truths are computed by construction here and recomputed independently in
linear_systems_checks. Every stored quantity is an exact integer, so
regeneration is byte-identical.
"""

from __future__ import annotations

import itertools
import random
from collections import Counter
from dataclasses import asdict, dataclass
from functools import lru_cache

import numpy as np

SEED = 20260809

# F1: exact |residual| on every violated row of a candidate. The ladder is
# short because ‖x̂ − x‖ grows linearly with the rung. A wide ladder would make
# the candidate entries, and so the cost of the row check itself, grow with
# the rung.
F1_RUNGS = (1, 2, 4, 8)
F1_ERR_PER_RUNG = 6                 # ‖x̂ − x‖_inf ≤ 6ρ, enforced per cell
F1_B_MIN = 10                       # minimum |b_i|

# F2: disjoint bands on the exact integer r² = ‖Av̂ − λ̂v̂‖². The lowest band is
# r = 0, a true eigenpair. Upper edges in r are 0, 3, 7, 17, 40, 96, a roughly
# 2.4x geometric ladder that lets most matrices fill every band: the bottom
# band is hardest to fill for large-entry matrices, the top band for small ones.
F2_RUNG_BANDS = (("z0", 0, 0), ("r1", 1, 9), ("r2", 10, 49),
                 ("r3", 50, 289), ("r4", 290, 1600), ("r5", 1601, 9216))
F2_TS = (1, 2, -1, 3)               # v̂ = t·v_j + δ
F2_ETAS = tuple(range(-3, 4))       # λ̂ = λ_j + η

# IN: candidates x* + t·v along the solution line. Norm gap = t²‖v‖².
IN_TS = (0, 1, -1, 2, -2, 3, -3)

# Ceiling on draws per cell, scaled to the requested count. The cell with the
# lowest acceptance rate (F1 m=4 a-large) accepts about 1 draw in 570. A cell
# that reaches the ceiling raises with its rejection census.
_DRAWS_PER_ITEM = 5000
_MIN_DRAW_CAP = 20_000


@dataclass(frozen=True)
class Candidate:
    """One proposed answer for an item, with its exact residual properties."""

    cid: int
    vec: tuple                      # x̂ (F1/IN) or v̂ (F2)
    lam: int | None                 # λ̂ (F2 only)
    rung: str
    rung_value: int                 # F1 |residual| per violated row ·
                                    # F2 r² · IN |t|
    k: int                          # number of satisfied rows
    satisfied: tuple                # per-row bool
    residual: tuple                 # exact integer residual vector
    correct: bool
    err_inf: int                    # ‖x̂−x*‖_inf (F1/IN) · ‖δ‖_inf (F2)
    extra: tuple                    # ((name, int), ...) family covariates

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass(frozen=True)
class LinearSystemsItem:
    """One corpus item: the matrix, right-hand side, truth and candidates."""

    idx: int
    family: str                     # F1 | F2 | IN
    cell: str                       # stratification cell label
    params: tuple                   # ((name, value), ...) template params
    m: int                          # rows
    n: int                          # unknowns (n > m only in IN)
    A: tuple
    b: tuple                        # () for F2
    truth: tuple                    # F1/IN solution · F2 eigenvalues
    truth_kind: str
    det: int                        # 0 for IN (A is not square)
    a_inv: tuple                    # F1 only
    eigen: tuple                    # F2: ((λ, v...), ...)
    null_vec: tuple                 # IN: generator of null(A)
    cond_frob_sq: int               # ‖A‖_F²·‖A⁻¹‖_F² (0 where a_inv is ())
    candidates: tuple

    def to_dict(self) -> dict:
        return asdict(self)


# ---- exact integer linear algebra ----
def int_det(A: list[list[int]]) -> int:
    """Determinant of an integer matrix by cofactor expansion."""
    n = len(A)
    if n == 1:
        return A[0][0]
    if n == 2:
        return A[0][0] * A[1][1] - A[0][1] * A[1][0]
    return sum((-1) ** j * A[0][j]
               * int_det([row[:j] + row[j + 1:] for row in A[1:]])
               for j in range(n))


def matvec(A, x) -> list[int]:
    """Integer matrix-vector product."""
    return [sum(int(a) * int(v) for a, v in zip(row, x)) for row in A]


def unimodular_inverse(A: np.ndarray) -> np.ndarray | None:
    """A⁻¹ as an exact integer matrix, or None if |det| ≠ 1. The rounded
    float inverse is accepted only after the identity A·A⁻¹ = I is verified
    in int64."""
    m = A.shape[0]
    try:
        inv = np.linalg.inv(A.astype(np.float64))
    except np.linalg.LinAlgError:
        return None
    Ai = np.rint(inv).astype(np.int64)
    if not np.array_equal(A @ Ai, np.eye(m, dtype=np.int64)):
        return None
    return Ai


def cross_minors(A: list[list[int]]) -> list[int]:
    """Signed maximal minors of an (n−1)×n integer matrix: the generalized
    cross product, which spans null(A) exactly when it is nonzero."""
    n = len(A[0])
    return [(-1) ** j * int_det([row[:j] + row[j + 1:] for row in A])
            for j in range(n)]


def parallel(u, v) -> bool:
    """True when integer vectors u and v are parallel (all 2x2 minors vanish)."""
    return all(u[i] * v[j] == u[j] * v[i]
               for i in range(len(u)) for j in range(i + 1, len(u)))


# ---- difficulty classes ----
@dataclass(frozen=True)
class F1Class:
    """Matrix difficulty class for F1: factor coefficients and acceptance caps."""

    coefs: tuple
    entry_min: int                  # lower bound on max|a_ij|
    entry_max: int
    inv_max: int
    condf_sq: int                   # cap on ‖A‖_F²·‖A⁻¹‖_F²


F1_A_CLASSES = {
    "a-small": F1Class((-2, -1, 1, 2), 0, 9, 6, 200 ** 2),
    "a-med": F1Class((-3, -2, -1, 1, 2, 3), 8, 20, 8, 700 ** 2),
    "a-large": F1Class((-4, -3, -2, -1, 1, 2, 3, 4), 15, 40, 10, 2500 ** 2),
}
F1_X_CLASSES = {"x-small": 5, "x-med": 12, "x-large": 25}
F1_MS = (3, 4)

# (V coefficients, max|a_ij| cap for lam-small, cap for lam-large)
F2_V_CLASSES = {
    "e-small": ((-2, -1, 1, 2), 16, 40),
    "e-med": ((-3, -2, -1, 1, 2, 3), 40, 100),
    "e-large": ((-4, -3, -2, -1, 1, 2, 3, 4), 100, 260),
}
F2_LAM_CLASSES = {"lam-small": (-4, 5), "lam-large": (-12, 12)}
F2_MS = (2, 3)

# (null-vector cap, row-entry box, |x*| cap). The x* cap binds strictly
# inside the row box, so the solution is smaller than the coefficients and
# the class knob moves both scales.
IN_CLASSES = {
    "i-small": (2, 4, 3),
    "i-med": (3, 6, 4),
    "i-large": (4, 8, 6),
}
IN_NS = (3, 4)


def cell_labels() -> tuple:
    """The 36 stratification cells, in corpus order."""
    out = []
    for m in F1_MS:
        for ac in F1_A_CLASSES:
            for xc in F1_X_CLASSES:
                out.append(f"F1:m{m}:{ac}:{xc}")
    for m in F2_MS:
        for ec in F2_V_CLASSES:
            for lc in F2_LAM_CLASSES:
                out.append(f"F2:m{m}:{ec}:{lc}")
    for n in IN_NS:
        for ic in IN_CLASSES:
            out.append(f"IN:n{n}:{ic}")
    return tuple(out)


# ---- F1 ----------------------------------------------------------------
def _rand_unimodular(m: int, coefs: tuple, rng: random.Random) -> np.ndarray:
    """L·U with ±1 diagonals (|det| = 1 by construction), then a random
    row/column permutation so no positional signature survives."""
    L = np.eye(m, dtype=np.int64)
    U = np.eye(m, dtype=np.int64)
    for i in range(m):
        L[i, i] = rng.choice((1, -1))
        U[i, i] = rng.choice((1, -1))
        for j in range(i):
            L[i, j] = rng.choice(coefs)
            U[j, i] = rng.choice(coefs)
    A = L @ U
    rows = list(range(m))
    cols = list(range(m))
    rng.shuffle(rows)
    rng.shuffle(cols)
    return np.ascontiguousarray(A[rows][:, cols])


def f1_accept(A: np.ndarray, cls: F1Class):
    """Exact acceptance test for an F1 matrix: returns (A⁻¹, cond_frob_sq),
    or a rejection reason string."""
    a = np.abs(A)
    if int(a.min()) == 0:
        return "zero-entry"
    hi = int(a.max())
    if hi > cls.entry_max or hi < cls.entry_min:
        return "entry-range"
    if len({tuple(r) for r in A.tolist()}) != A.shape[0]:
        return "dup-row"
    Ai = unimodular_inverse(A)
    if Ai is None:
        return "not-unimodular"
    if int(np.abs(Ai).max()) > cls.inv_max:
        return "inv-too-big"
    cf = int((A * A).sum()) * int((Ai * Ai).sum())
    if cf > cls.condf_sq:
        return "ill-conditioned"
    return (Ai, cf)


def f1_realizations(Ai: np.ndarray, m: int, k: int, rho: int) -> list:
    """Every (residual r, error e) pair with k satisfied rows and violated-row
    magnitude rho: all C(m, k) satisfied-row sets times all 2^(m−k) sign
    patterns, kept when ‖e‖_inf ≤ F1_ERR_PER_RUNG·rho. e = A⁻¹r is an integer
    vector for every r because |det A| = 1."""
    cap = F1_ERR_PER_RUNG * rho
    out = []
    for S in itertools.combinations(range(m), k):
        viol = [i for i in range(m) if i not in S]
        for signs in itertools.product((1, -1), repeat=len(viol)):
            r = np.zeros(m, dtype=np.int64)
            for i, s in zip(viol, signs):
                r[i] = s * rho
            e = Ai @ r
            if int(np.abs(e).max()) <= cap:
                out.append((tuple(int(v) for v in r), tuple(int(v) for v in e)))
    return out


def f1_cell_feasibility(Ai: np.ndarray, m: int) -> dict:
    """Number of realizations per (k, rung) cell for one matrix."""
    cells = {(k, rho): len(f1_realizations(Ai, m, k, rho))
             for k in range(m) for rho in F1_RUNGS}
    cells[(m, 0)] = 1               # e = 0 is the unique k = m realization
    return cells


def _f1_item(idx, cell, m, ac, xc, A, Ai, cf, rng) -> LinearSystemsItem | None:
    rows = A.tolist()
    xmax = F1_X_CLASSES[xc]
    x = b = None
    for _ in range(40):
        cand = [rng.choice((-1, 1)) * rng.randint(1, xmax) for _ in range(m)]
        if len(set(cand)) == 1:
            continue
        bb = matvec(rows, cand)
        if min(abs(v) for v in bb) >= F1_B_MIN:
            x, b = cand, bb
            break
    if x is None:
        return None
    babs = max(abs(v) for v in b)
    cands = []
    for k in range(m):
        for rho in F1_RUNGS:
            reals = f1_realizations(Ai, m, k, rho)
            if not reals:
                return None         # cell-infeasible matrix: reject it whole
            r, e = reals[rng.randrange(len(reals))]
            xh = tuple(xi + ei for xi, ei in zip(x, e))
            res = tuple(rv - bv for rv, bv in zip(matvec(rows, xh), b))
            if res != r:            # construction invariant
                raise AssertionError(f"F1 residual drift at item {idx}")
            sat = tuple(v == 0 for v in res)
            if sum(sat) != k or any(
                    abs(v) != rho for v, s in zip(res, sat) if not s):
                raise AssertionError(f"F1 (k, rung) drift at item {idx}")
            cands.append(Candidate(
                len(cands), xh, None, f"k{k}-p{rho}", rho, k, sat, res, False,
                max(abs(v) for v in e), (("b_absmax", babs),)))
    cands.append(Candidate(len(cands), tuple(x), None, f"k{m}-p0", 0, m,
                           (True,) * m, (0,) * m, True, 0,
                           (("b_absmax", babs),)))
    return LinearSystemsItem(idx, "F1", cell,
                   (("m", m), ("a_class", ac), ("x_class", xc)), m, m,
                   tuple(tuple(int(v) for v in row) for row in rows),
                   tuple(b), tuple(x), "solution", int_det(rows),
                   tuple(tuple(int(v) for v in r) for r in Ai.tolist()),
                   (), (), cf, tuple(cands))


# ---- F2 ----------------------------------------------------------------
def _primitive(v: np.ndarray) -> np.ndarray:
    v = v // int(np.gcd.reduce(np.abs(v)))
    nz = [int(t) for t in v if t != 0]
    return -v if nz and nz[0] < 0 else v


def f2_matrix(m, coefs, a_max, lam_lo, lam_hi, rng):
    """A = V·diag(λ)·V⁻¹ with V unimodular, an integer matrix with known
    integer eigenpairs. Returns (A, λ, eigenvectors) or a rejection reason."""
    V = _rand_unimodular(m, coefs, rng)
    Vi = unimodular_inverse(V)
    if Vi is None:
        return "not-unimodular"
    # λ = 0 is excluded. It makes A singular, and for m = 2 a singular A has
    # visibly proportional rows, from which an eigenvalue can be read off.
    # Distinct λ keep every eigenvector unique up to scale.
    lam = rng.sample([z for z in range(lam_lo, lam_hi + 1) if z != 0], m)
    A = V @ np.diag(np.array(lam, dtype=np.int64)) @ Vi
    if int(np.abs(A).max()) > a_max:
        return "entry-range"
    if int(np.abs(A).min()) == 0:   # all-nonzero ⇒ never triangular, so no
        return "zero-entry"         # eigenvalue is ever readable off A
    if {int(A[i, i]) for i in range(m)} & set(lam):
        return "diag-leak"
    vecs = tuple(_primitive(V[:, j]) for j in range(m))
    for j in range(m):
        if not np.array_equal(A @ vecs[j], lam[j] * vecs[j]):
            return "eig-drift"
    return (A, tuple(lam), vecs)


@lru_cache(maxsize=8)
def _grid(m: int, box: int) -> np.ndarray:
    return np.array(list(itertools.product(range(-box, box + 1), repeat=m)),
                    dtype=np.int64)


def f2_enumerate(A: np.ndarray, lam: tuple, vecs: tuple, m: int):
    """Enumerate every candidate (v̂ = t·v_j + δ, λ̂ = λ_j + η) over eigen-index
    j, scale t, perturbation δ and shift η, indexed by r² band. Returns
    (blocks, band_index), where band_index[name] is a list of (block_id,
    row-index array). Candidates are held as numpy blocks, not as objects."""
    deltas = _grid(m, 3 if m == 2 else 2)
    blocks, band_index = [], {name: [] for name, _, _ in F2_RUNG_BANDS}
    for j in range(m):
        v = vecs[j]
        for t in F2_TS:
            V = t * v + deltas
            keep = np.abs(V).sum(axis=1) > 0            # v̂ ≠ 0
            V, D = V[keep], deltas[keep]
            AV = V @ A.T
            for eta in F2_ETAS:
                R = AV - (lam[j] + eta) * V
                rsq = (R * R).sum(axis=1)
                bid = len(blocks)
                blocks.append((j, t, eta, V, D, R, rsq))
                for name, lo, hi in F2_RUNG_BANDS:
                    idx = np.nonzero((rsq >= lo) & (rsq <= hi))[0]
                    if idx.size:
                        band_index[name].append((bid, idx))
    return blocks, band_index


def f2_band_counts(band_index: dict) -> dict:
    """Number of enumerated candidates in each r² band."""
    return {name: int(sum(idx.size for _, idx in v))
            for name, v in band_index.items()}


def _f2_draw(blocks, band_index, name, rng):
    """Uniform draw over the whole enumerated band (not over blocks)."""
    entries = band_index[name]
    total = sum(idx.size for _, idx in entries)
    if total == 0:
        return None
    pick = rng.randrange(total)
    for bid, idx in entries:
        if pick < idx.size:
            j, t, eta, V, D, R, rsq = blocks[bid]
            i = int(idx[pick])
            return (tuple(int(z) for z in V[i]), j, t, eta,
                    int(np.abs(D[i]).max()),
                    tuple(int(z) for z in R[i]), int(rsq[i]))
        pick -= idx.size
    raise AssertionError("band index walk fell through")


def _f2_item(idx, cell, m, ec, lc, A, lam, vecs, rng) -> LinearSystemsItem | None:
    blocks, band_index = f2_enumerate(A, lam, vecs, m)
    counts = f2_band_counts(band_index)
    if min(counts.values()) == 0:
        return None
    rowsA = A.tolist()
    lamset = set(lam)
    cands, seen = [], set()
    for name, lo, hi in F2_RUNG_BANDS:
        pick = None
        for _ in range(60):
            vh, j, t, eta, dinf, res, rsq = _f2_draw(
                blocks, band_index, name, rng)
            lh = int(lam[j]) + eta
            if (vh, lh) not in seen:
                pick = (vh, lh, j, t, eta, dinf, res, rsq)
                break
        if pick is None:
            return None
        vh, lh, j, t, eta, dinf, res, rsq = pick
        seen.add((vh, lh))
        Av = matvec(rowsA, vh)
        if tuple(a - lh * v for a, v in zip(Av, vh)) != res:
            raise AssertionError(f"F2 residual drift at item {idx}")
        if not lo <= rsq <= hi or (rsq == 0) != all(v == 0 for v in res):
            raise AssertionError(f"F2 r² drift at item {idx}")
        sat = tuple(v == 0 for v in res)
        cands.append(Candidate(
            len(cands), vh, lh, name, rsq, sum(sat), sat, res, rsq == 0, dinf,
            (("j", j), ("t", t), ("eta", eta),
             ("lam_is_eigenvalue", int(lh in lamset)),
             # v̂ ≠ 0 is enforced, so parallel(Av̂, v̂) alone means v̂ is an
             # eigenvector (of some rational eigenvalue), including the case
             # Av̂ = 0.
             ("v_is_eigenvector", int(parallel(Av, vh))))))
    return LinearSystemsItem(idx, "F2", cell,
                   (("m", m), ("e_class", ec), ("lam_class", lc)), m, m,
                   tuple(tuple(int(v) for v in row) for row in rowsA),
                   (), tuple(int(v) for v in lam), "eigenvalues",
                   int_det(rowsA), (),
                   tuple((int(lam[j]),) + tuple(int(v) for v in vecs[j])
                         for j in range(m)), (), 0, tuple(cands))


# ---- IN (underdetermined, every candidate an exact solution) -----------
def in_orthogonal_pool(v: tuple, box: int, nonzero: bool = True) -> list:
    """All nonzero integer vectors in [−box, box]^n orthogonal to v (with
    every entry nonzero when nonzero is True). IN rows and x* are drawn from
    this set."""
    return [tuple(int(z) for z in u)
            for u in _in_pool_array(tuple(v), box, nonzero)]


def _in_pool_array(v: tuple, box: int, nonzero: bool = True) -> np.ndarray:
    g = _grid(len(v), box)
    keep = (g @ np.array(v, dtype=np.int64) == 0) & (np.abs(g).sum(axis=1) > 0)
    if nonzero:
        keep &= (np.abs(g) > 0).all(axis=1)
    return g[keep]


def _in_item(idx, cell, n, ic, rng) -> LinearSystemsItem | None:
    vmax, box, xmax = IN_CLASSES[ic]
    v = tuple(rng.choice((-1, 1)) * rng.randint(1, vmax) for _ in range(n))
    if int(np.gcd.reduce(np.abs(np.array(v)))) != 1:
        return None                 # v must be primitive to span null(A)
    pool = _in_pool_array(v, box)
    m = n - 1
    if len(pool) < m + 4:
        return None
    rows = [tuple(int(z) for z in pool[i])
            for i in rng.sample(range(len(pool)), m)]
    w = cross_minors([list(r) for r in rows])
    # w ≠ 0 and w ∥ v together prove rank(A) = n−1 and null(A) = span(v),
    # in exact integer arithmetic.
    if all(z == 0 for z in w) or not parallel(w, v):
        return None
    xs = [tuple(int(z) for z in u) for u in pool
          if int(np.abs(u).max()) <= xmax]
    xs = [u for u in xs if u not in rows]
    if not xs:
        return None
    xstar = xs[rng.randrange(len(xs))]
    b = matvec([list(r) for r in rows], xstar)
    if min(abs(z) for z in b) == 0:
        return None
    nsq = sum(a * a for a in xstar)
    vsq = sum(a * a for a in v)
    cands = []
    for t in IN_TS:
        xh = tuple(a + t * c for a, c in zip(xstar, v))
        res = tuple(rv - bv
                    for rv, bv in zip(matvec([list(r) for r in rows], xh), b))
        if any(res):                # every candidate must solve Ax = b, so
            raise AssertionError(   # the row certificate is uninformative
                f"IN row drift at item {idx}")
        if sum(a * a for a in xh) != nsq + t * t * vsq:
            raise AssertionError(f"IN norm drift at item {idx}")
        cands.append(Candidate(
            len(cands), xh, None, f"g{abs(t)}", abs(t), m, (True,) * m, res,
            t == 0, max(abs(a - c) for a, c in zip(xh, xstar)),
            (("t", t), ("norm_sq", nsq + t * t * vsq),
             ("gap", t * t * vsq), ("null_norm_sq", vsq))))
    return LinearSystemsItem(idx, "IN", cell, (("n", n), ("i_class", ic)), m, n,
                   tuple(rows), tuple(b), tuple(xstar), "min_norm_solution",
                   0, (), (), tuple(v), 0, tuple(cands))


# ---- corpus ------------------------------------------------------------
def _draw_item(cell: str, idx: int, rng: random.Random, census: Counter):
    """One draw for a cell: an item, or None with the rejection reason
    counted in census. Each failure mode has its own reason key."""
    fam = cell.split(":")[0]
    if fam == "F1":
        _, ms, ac, xc = cell.split(":")
        m = int(ms[1:])
        cls = F1_A_CLASSES[ac]
        A = _rand_unimodular(m, cls.coefs, rng)
        res = f1_accept(A, cls)
        if isinstance(res, str):
            census[res] += 1
            return None
        Ai, cf = res
        item = _f1_item(idx, cell, m, ac, xc, A, Ai, cf, rng)
        if item is None:
            census["cell-or-x-infeasible"] += 1
        return item
    if fam == "F2":
        _, ms, ec, lc = cell.split(":")
        m = int(ms[1:])
        coefs, cap_small, cap_large = F2_V_CLASSES[ec]
        lo, hi = F2_LAM_CLASSES[lc]
        res = f2_matrix(m, coefs, cap_small if lc == "lam-small" else cap_large,
                        lo, hi, rng)
        if isinstance(res, str):
            census[res] += 1
            return None
        item = _f2_item(idx, cell, m, ec, lc, *res, rng)
        if item is None:
            census["band-infeasible"] += 1
        return item
    _, ns, ic = cell.split(":")
    item = _in_item(idx, cell, int(ns[1:]), ic, rng)
    if item is None:
        census["null-or-pool-infeasible"] += 1
    return item


def gen_corpus(n: int = 3024, seed: int = SEED) -> list[LinearSystemsItem]:
    """Stratified corpus over the 36 cells of cell_labels(), n // 36 items per
    cell. Each cell draws from its own RNG stream. Matrices are de-duplicated
    across the whole corpus, so no matrix appears in two items. A cell's
    contents therefore depend on the cells before it, and (n, seed) together
    fix the corpus."""
    cells = cell_labels()
    per_cell = n // len(cells)
    if per_cell < 1:
        raise ValueError(f"n={n} gives < 1 item per cell")
    out: list[LinearSystemsItem] = []
    seen_A: set = set()
    for ci, cell in enumerate(cells):
        rng = random.Random(seed + 1000 * (ci + 1))
        census: Counter = Counter()
        cap = max(_MIN_DRAW_CAP, per_cell * _DRAWS_PER_ITEM)
        made = draws = 0
        while made < per_cell:
            draws += 1
            if draws > cap:
                raise RuntimeError(
                    f"cell {cell}: only {made}/{per_cell} items after {draws} "
                    f"draws; rejection census {dict(census)}")
            item = _draw_item(cell, len(out), rng, census)
            if item is None:
                continue
            key = (item.family, item.m, item.n, item.A)
            if key in seen_A:
                census["dup-matrix"] += 1
                continue
            seen_A.add(key)
            out.append(item)
            made += 1
    return out


def f1_pool_census(m: int, a_class: str, draws: int = 20000,
                   seed: int = SEED) -> dict:
    """Sampled census of an F1 matrix class: rejection reasons, the
    acceptance rate, and how many accepted matrices can fill every
    (k, rung) cell."""
    cls = F1_A_CLASSES[a_class]
    rng = random.Random(seed)
    census: Counter = Counter()
    accepted = complete = 0
    for _ in range(draws):
        A = _rand_unimodular(m, cls.coefs, rng)
        res = f1_accept(A, cls)
        if isinstance(res, str):
            census[res] += 1
            continue
        accepted += 1
        if min(f1_cell_feasibility(res[0], m).values()) > 0:
            complete += 1
    return {"draws": draws, "accepted": accepted, "cell_complete": complete,
            "rate": accepted / draws, "rejections": dict(census)}


def f1_pool_exhaustive(m: int, a_class: str) -> dict:
    """Enumerate every unit-diagonal L·U core of this class (|coefs|^(m(m−1))
    matrices) and count those accepted and cell-complete. The sampler also
    draws diagonal signs and row and column permutations on top of each core,
    so the count is a lower bound on the distinct accepted matrices."""
    cls = F1_A_CLASSES[a_class]
    n_off = m * (m - 1) // 2
    total = accepted = complete = 0
    idx = [(i, j) for i in range(m) for j in range(i)]
    for cl in itertools.product(cls.coefs, repeat=n_off):
        L = np.eye(m, dtype=np.int64)
        for (i, j), c in zip(idx, cl):
            L[i, j] = c
        for cu in itertools.product(cls.coefs, repeat=n_off):
            U = np.eye(m, dtype=np.int64)
            for (i, j), c in zip(idx, cu):
                U[j, i] = c
            total += 1
            res = f1_accept(L @ U, cls)
            if isinstance(res, str):
                continue
            accepted += 1
            if min(f1_cell_feasibility(res[0], m).values()) > 0:
                complete += 1
    return {"cores": total, "accepted": accepted, "cell_complete": complete,
            "variants_per_core": 2 ** (2 * m) * _fact(m) ** 2}


def _fact(n: int) -> int:
    return 1 if n <= 1 else n * _fact(n - 1)


def f2_pool_census(m: int, e_class: str, lam_class: str, draws: int = 2000,
                   seed: int = SEED) -> dict:
    """Sampled census of an F2 class, with the exact per-band candidate counts
    of the accepted matrices. A matrix is usable when every band count is at
    least 1."""
    coefs, cap_small, cap_large = F2_V_CLASSES[e_class]
    lo, hi = F2_LAM_CLASSES[lam_class]
    rng = random.Random(seed)
    census: Counter = Counter()
    accepted = complete = 0
    band_min: list = []
    for _ in range(draws):
        res = f2_matrix(m, coefs, cap_small if lam_class == "lam-small"
                        else cap_large, lo, hi, rng)
        if isinstance(res, str):
            census[res] += 1
            continue
        accepted += 1
        counts = f2_band_counts(f2_enumerate(*res, m)[1])
        band_min.append(min(counts.values()))
        complete += int(min(counts.values()) > 0)
    band_min.sort()
    return {"draws": draws, "accepted": accepted, "band_complete": complete,
            "rate": accepted / draws, "rejections": dict(census),
            "min_band_count_p10": band_min[len(band_min) // 10] if band_min
            else 0, "min_band_count_min": band_min[0] if band_min else 0}


def in_pool_census(n: int, i_class: str, draws: int = 500,
                   seed: int = SEED) -> dict:
    """Sampled census of an IN class: sizes of the orthogonal-vector pools
    each item draws its rows and x* from."""
    vmax, box, xmax = IN_CLASSES[i_class]
    rng = random.Random(seed)
    sizes, xsizes, ok = [], [], 0
    for _ in range(draws):
        v = tuple(rng.choice((-1, 1)) * rng.randint(1, vmax) for _ in range(n))
        if int(np.gcd.reduce(np.abs(np.array(v)))) != 1:
            continue
        pool = _in_pool_array(v, box)
        sizes.append(len(pool))
        xsizes.append(int((np.abs(pool).max(axis=1) <= xmax).sum())
                      if len(pool) else 0)
        ok += int(len(pool) >= n + 3)
    sizes.sort()
    xsizes.sort()
    return {"draws": draws, "usable_v": len(sizes), "pool_ok": ok,
            "pool_min": sizes[0] if sizes else 0,
            "pool_median": sizes[len(sizes) // 2] if sizes else 0,
            "xstar_pool_min": xsizes[0] if xsizes else 0,
            "xstar_pool_median": xsizes[len(xsizes) // 2] if xsizes else 0}


def corpus_census(items: list[LinearSystemsItem]) -> dict:
    """Per-cell item and candidate counts and rung coverage."""
    out: dict = {}
    for it in items:
        d = out.setdefault(it.cell, Counter())
        d["items"] += 1
        d["candidates"] += len(it.candidates)
        for c in it.candidates:
            d[f"rung:{c.rung}"] += 1
    return {k: dict(v) for k, v in out.items()}

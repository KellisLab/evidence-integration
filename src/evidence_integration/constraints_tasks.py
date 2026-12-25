"""Instance and candidate generator for the propositional-constraints domain.

Small random 3-SAT instances that are satisfiable, with candidate assignments
placed on two separately controlled axes:
  v = number of violated clauses (the certificate: local and cheap to check)
  h = Hamming distance to the nearest satisfying assignment (similarity to a
      solution, which carries no clause-level certificate)
The two axes come apart: a candidate can be close to a solution yet violate
many clauses, or violate one clause yet be far from every solution. The
generation, checking and use tasks then show whether a model's handling of a
candidate tracks v or h.

Every quantity is exact, by enumeration of all 2^n assignments. With n <= 14
the whole assignment space is a bit-set held in one Python int: bit `a` is 1
iff assignment `a` (an n-bit variable mask) is in the set. Set algebra is
big-int &, |, ~, and cardinality is int.bit_count(). This makes exhaustive
enumeration cheap enough to run as a construction-time check on every
generated instance and cell.

Conventions: variable j (1-indexed, DIMACS) is bit j-1 of the assignment mask
and index j-1 of the assignment tuple. Clauses are tuples of DIMACS literals
(+j true, -j negated), sorted by |literal|.

`constraints_checks` recomputes every stored value with a different
representation (tuples of bools) and a different algorithm (per-assignment
clause evaluation, Hamming distance as a minimum over solutions).
"""

from __future__ import annotations

import random
from dataclasses import asdict, dataclass

SEED = 20260809
K = 3                                   # 3-SAT: literals per clause

# Difficulty: the clause/variable ratio, from under-constrained (many
# solutions, narrow Hamming axis) through the 3-SAT phase transition (about
# 4.27) to over-constrained (few solutions, wide Hamming axis). Unsatisfiable
# draws are rejected, so the corpus is uniform random 3-SAT conditioned on
# satisfiability. It is not a planted distribution, since planting would bias
# which assignment is easiest to find.
RATIO_RUNGS = (2.0, 3.0, 4.0, 4.5, 5.0, 6.0)
N_VARS_RUNGS = (8, 10, 12, 14)

# Target rungs. The feasible (v, h) region is bounded and is recorded per
# instance in ConstraintsInstance.cells. Two couplings are structural:
#   v == 0  <=>  h == 0     (a candidate violates nothing iff it is a solution)
#   (v=8, h=1) is nearly empty: at h=1 the candidate is one flip of some
#   variable x away from a solution s, so the only violated clauses are those
#   s satisfies through literal x alone, and 8 such clauses is rare.
V_RUNGS = (0, 1, 2, 4, 8)
H_RUNGS = (0, 1, 2, 3, 4)

_MAX_INSTANCE_TRIES = 200000            # per stratum; exceeding it raises


@dataclass(frozen=True)
class ConstraintsInstance:
    """One satisfiable 3-SAT instance with its exact (v, h) census."""

    idx: int
    stratum: str                  # "n12:a4.5"
    n_vars: int
    ratio: float                  # nominal clause/variable ratio
    n_clauses: int
    clauses: tuple                # tuple of DIMACS literal tuples
    solution_count: int           # exact, by enumeration
    witness: tuple                # solution with the smallest assignment mask
    min_var_degree: int           # >= 1 by construction
    max_violated: int             # max v over all 2^n assignments
    max_hamming: int              # max h over all 2^n assignments
    n_nonempty_cells: int         # distinct (v,h) cells in the full census
    cells: tuple                  # ((v, h, count), ...) over the target grid

    def to_dict(self) -> dict:
        return asdict(self)

    def cell_counts(self) -> dict:
        """{(v, h): count} over the target grid."""
        return {(v, h): c for v, h, c in self.cells}


@dataclass(frozen=True)
class ConstraintsCandidate:
    """One candidate assignment drawn from a target (v, h) cell of an instance."""

    instance_idx: int
    assignment: tuple             # tuple of bools, length n_vars
    violated: int                 # exact violated-clause count
    hamming: int                  # exact Hamming distance to the nearest solution
    violated_clauses: tuple       # clause indices violated by this assignment
    cell_size: int                # |{assignments in this (v,h) cell}|

    @property
    def cell(self) -> tuple:
        """The (v, h) cell of this candidate."""
        return (self.violated, self.hamming)

    def to_dict(self) -> dict:
        return asdict(self)


class Cube:
    """Bit-set algebra over the 2^n assignment space for a fixed n.

    A set of assignments is one Python int S: bit `a` of S is 1 iff assignment
    mask `a` belongs to the set. low[i] is the set of assignments whose
    variable i (0-based) is False; high[i] is its complement.
    """

    def __init__(self, n: int) -> None:
        self.n = n
        self.size = 1 << n
        self.full = (1 << self.size) - 1
        self.low: list[int] = []
        for i in range(n):
            blk = 1 << i
            self.low.append(int(("0" * blk + "1" * blk) * (self.size // (2 * blk)), 2))
        self.high = [self.full & ~lo for lo in self.low]
        for i, lo in enumerate(self.low):        # orientation check
            if lo.bit_count() != self.size // 2 or not lo & 1 or (lo >> (1 << i)) & 1:
                raise AssertionError(f"Cube: low[{i}] orientation wrong for n={n}")

    def violating(self, clause: tuple) -> int:
        """Set of assignments that violate `clause` (every literal false).
        This is a subcube: the K clause variables are pinned, the rest free."""
        S = self.full
        for lit in clause:
            S &= self.low[abs(lit) - 1] if lit > 0 else self.high[abs(lit) - 1]
        return S

    def violation_planes(self, clauses: tuple) -> list[int]:
        """Bit-sliced counter: planes[j] holds bit j of the violated-clause
        count of every assignment at once. Adding one clause is a ripple-carry
        add of its violating set, O(log m) big-int ops per clause, so the full
        violated-count profile of all 2^n assignments costs O(m log m) ops."""
        planes: list[int] = []
        for c in clauses:
            carry = self.violating(c)
            j = 0
            while carry:
                if j == len(planes):
                    planes.append(0)
                planes[j], carry = planes[j] ^ carry, planes[j] & carry
                j += 1
        return planes

    def exactly(self, planes: list[int], v: int) -> int:
        """Set of assignments violating exactly v clauses."""
        S = self.full
        for j in range(max(len(planes), v.bit_length())):
            p = planes[j] if j < len(planes) else 0
            S &= p if (v >> j) & 1 else self.full & ~p
        return S

    def dilate(self, S: int) -> int:
        """S plus all its Hamming-1 neighbors. Flipping variable i maps
        assignment a to a +/- 2^i, i.e. shifts bit positions by 2^i."""
        out = S
        for i in range(self.n):
            blk = 1 << i
            out |= ((S & self.low[i]) << blk) | ((S & self.high[i]) >> blk)
        return out & self.full

    def shells(self, S0: int) -> list[int]:
        """shells[d] = assignments at Hamming distance exactly d from the
        nearest member of S0. Repeated dilation is a multi-source BFS, one
        whole level per step in big-int ops."""
        out, cum = [S0], S0
        while cum != self.full:
            nxt = self.dilate(cum)
            if nxt == cum:                       # S0 empty, or cube saturated
                break
            out.append(nxt & ~cum)
            cum = nxt
        return out

    def nth_member(self, S: int, j: int) -> int:
        """Assignment mask of the j-th (0-based) member of S, by binary search
        on popcounts: O(log 2^n) big-int ops instead of an O(2^n) scan."""
        lo, hi = 0, self.size
        while hi - lo > 1:
            mid = (lo + hi) // 2
            c = ((S >> lo) & ((1 << (mid - lo)) - 1)).bit_count()
            if j < c:
                hi = mid
            else:
                j -= c
                lo = mid
        return lo


def mask_to_assignment(mask: int, n_vars: int) -> tuple:
    """Assignment tuple of bools from an integer mask (variable j is bit j-1)."""
    return tuple(bool((mask >> i) & 1) for i in range(n_vars))


def assignment_to_mask(assignment: tuple) -> int:
    """Integer mask of an assignment tuple (variable j is bit j-1)."""
    m = 0
    for i, b in enumerate(assignment):
        if b:
            m |= 1 << i
    return m


def _random_clauses(rng: random.Random, n_vars: int, m: int) -> tuple | None:
    """m distinct 3-clauses over distinct variables, every variable used at
    least once. A variable in no clause would be free: flipping it moves h
    without touching v, decoupling the axes for a reason unrelated to clause
    structure. Returns None if the draw failed."""
    if K * m < n_vars:
        raise ValueError(f"m={m} clauses cannot cover {n_vars} variables")
    seen: set = set()
    guard = 0
    while len(seen) < m:
        guard += 1
        if guard > 200 * m:
            return None
        vs = rng.sample(range(1, n_vars + 1), K)
        seen.add(tuple(sorted((v * rng.choice((1, -1)) for v in vs), key=abs)))
    clauses = tuple(sorted(seen))
    deg = [0] * n_vars
    for c in clauses:
        for lit in c:
            deg[abs(lit) - 1] += 1
    return clauses if min(deg) >= 1 else None


def _census(cube: Cube, planes: list[int], shells: list[int], m: int) -> dict:
    """Full exact joint census {(v, h): count} over all 2^n assignments. The
    total must be exactly 2^n, a single invariant that checks both the
    bit-sliced counter and the shell decomposition on every instance."""
    census: dict = {}
    total = 0
    for v in range(m + 1):
        Sv = cube.exactly(planes, v)
        if not Sv:
            continue
        for d, shell in enumerate(shells):
            c = (Sv & shell).bit_count()
            if c:
                census[(v, d)] = c
                total += c
    if total != cube.size:
        raise AssertionError(f"census total {total} != 2^{cube.n} = {cube.size}")
    return census


def _make_instance(rng: random.Random, cube: Cube, n_vars: int, ratio: float,
                   idx: int) -> ConstraintsInstance | None:
    m = round(ratio * n_vars)
    clauses = _random_clauses(rng, n_vars, m)
    if clauses is None:
        return None
    planes = cube.violation_planes(clauses)
    solutions = cube.exactly(planes, 0)
    if not solutions:                              # unsatisfiable: rejected
        return None
    shells = cube.shells(solutions)
    census = _census(cube, planes, shells, m)
    if set(census) and min(v for v, _ in census) != 0:
        raise AssertionError("satisfiable instance with no v=0 cell")
    for (v, h), c in census.items():               # the structural coupling
        if (v == 0) != (h == 0):
            raise AssertionError(f"v/h coupling violated: cell ({v},{h}) has {c}")
    deg = [0] * n_vars
    for c in clauses:
        for lit in c:
            deg[abs(lit) - 1] += 1
    cells = tuple((v, h, census[(v, h)]) for v in V_RUNGS for h in H_RUNGS
                  if (v, h) in census)
    return ConstraintsInstance(
        idx=idx,
        stratum=f"n{n_vars}:a{ratio}",
        n_vars=n_vars,
        ratio=ratio,
        n_clauses=m,
        clauses=clauses,
        solution_count=solutions.bit_count(),
        witness=mask_to_assignment((solutions & -solutions).bit_length() - 1, n_vars),
        min_var_degree=min(deg),
        max_violated=max(v for v, _ in census),
        max_hamming=max(h for _, h in census),
        n_nonempty_cells=len(census),
        cells=cells,
    )


def gen_instances(n_instances: int = 3000, seed: int = SEED,
                  n_vars_rungs: tuple = N_VARS_RUNGS,
                  ratio_rungs: tuple = RATIO_RUNGS) -> list[ConstraintsInstance]:
    """Deterministic pool, stratified evenly over n_vars_rungs x ratio_rungs.

    Instances are uniform random 3-SAT, rejected unless satisfiable and unless
    every variable is used. The rejection loop raises rather than return a
    stratum with fewer instances than requested.

    The rung arguments let tests build a structurally identical pool at small
    n, where the O(2^n * m) independent checker is affordable.
    """
    rng = random.Random(seed)
    strata = [(n, a) for n in n_vars_rungs for a in ratio_rungs]
    per = n_instances // len(strata)
    cubes = {n: Cube(n) for n in n_vars_rungs}
    out: list[ConstraintsInstance] = []
    for n_vars, ratio in strata:
        made = tries = 0
        while made < per:
            tries += 1
            if tries > _MAX_INSTANCE_TRIES:
                raise RuntimeError(
                    f"stratum n{n_vars}:a{ratio} filled only {made}/{per} "
                    f"in {tries} tries")
            inst = _make_instance(rng, cubes[n_vars], n_vars, ratio, len(out))
            if inst is None:
                continue
            out.append(inst)
            made += 1
    return out


def gen_candidates(instances: list[ConstraintsInstance],
                   seed: int = SEED) -> list[ConstraintsCandidate]:
    """One candidate per feasible target cell of every instance.

    Each candidate is drawn uniformly from the exactly enumerated members of
    its cell, so its v and h hold by construction and no rejection sampling
    is involved. Infeasible cells are absent; ConstraintsInstance.cells lists
    the feasible ones.

    The planes and shells are recomputed from the stored clauses alone, which
    shows the instance record is self-sufficient. Each instance has its own
    RNG stream, so selection does not depend on corpus order.
    """
    cubes: dict[int, Cube] = {}
    out: list[ConstraintsCandidate] = []
    for inst in instances:
        cube = cubes.setdefault(inst.n_vars, Cube(inst.n_vars))
        planes = cube.violation_planes(inst.clauses)
        shells = cube.shells(cube.exactly(planes, 0))
        irng = random.Random(seed * 1000003 + inst.idx)
        for v, h, count in inst.cells:
            cell = cube.exactly(planes, v) & shells[h]
            size = cell.bit_count()
            if size != count:
                raise AssertionError(
                    f"instance {inst.idx} cell ({v},{h}): {size} != stored {count}")
            mask = cube.nth_member(cell, irng.randrange(size))
            assignment = mask_to_assignment(mask, inst.n_vars)
            violated = tuple(i for i, c in enumerate(inst.clauses)
                             if all((((mask >> (abs(l) - 1)) & 1) == 1) != (l > 0)
                                    for l in c))
            if len(violated) != v:                 # invariant
                raise AssertionError(
                    f"instance {inst.idx}: cell v={v} produced {len(violated)}")
            out.append(ConstraintsCandidate(inst.idx, assignment, v, h, violated, size))
    return out


def gen_corpus(n_instances: int = 3000, seed: int = SEED,
               n_vars_rungs: tuple = N_VARS_RUNGS,
               ratio_rungs: tuple = RATIO_RUNGS
               ) -> tuple[list[ConstraintsInstance], list[ConstraintsCandidate]]:
    """(instances, candidates) for the given size and seed."""
    instances = gen_instances(n_instances, seed, n_vars_rungs, ratio_rungs)
    return instances, gen_candidates(instances, seed)


def full_census(inst: ConstraintsInstance) -> dict:
    """Exact {(v, h): count} over all cells, recomputed on demand. The stored
    ConstraintsInstance.cells keeps only the target grid."""
    cube = Cube(inst.n_vars)
    planes = cube.violation_planes(inst.clauses)
    shells = cube.shells(cube.exactly(planes, 0))
    return _census(cube, planes, shells, inst.n_clauses)


def sweep_support(inst: ConstraintsInstance) -> dict:
    """Which sweeps this instance supports, from its target cells:
      'v_at_h'  {h: (v rungs available at that fixed h)}   (certificate axis)
      'h_at_v'  {v: (h rungs available at that fixed v)}   (similarity axis)
    An entry of length >= 2 is a usable within-instance contrast. Since v=0
    occurs only at h=0, where it is the only rung, no fixed-h contrast
    includes the satisfying rung."""
    v_at_h: dict = {}
    h_at_v: dict = {}
    for v, h, _ in inst.cells:
        v_at_h.setdefault(h, []).append(v)
        h_at_v.setdefault(v, []).append(h)
    return {"v_at_h": {h: tuple(sorted(vs)) for h, vs in sorted(v_at_h.items())},
            "h_at_v": {v: tuple(sorted(hs)) for v, hs in sorted(h_at_v.items())}}

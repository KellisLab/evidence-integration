"""Tests for the propositional-constraints generator: determinism, independent
recomputation of every generated quantity, the exact violated-count and exact
Hamming properties, and (v, h) cell feasibility established by enumeration.

The pool used for full independent verification is restricted to n in {8, 10}
because the checker is O(2^n * m) with an O(|solutions|) Hamming inner loop.
n in {12, 14} is spot-checked separately. The pool otherwise has the structure
of the full 3000-instance pool: every ratio rung, the same code path.
"""

import random
from collections import Counter

import pytest

from evidence_integration import constraints_tasks as b1
from evidence_integration import constraints_checks as c1

SMALL = (8, 10)
INSTANCES, CANDIDATES = b1.gen_corpus(n_instances=48, seed=b1.SEED,
                                      n_vars_rungs=SMALL)
BY_INST = {i.idx: i for i in INSTANCES}


# --------------------------------------------------------------- Cube maths --
# Each bit-set primitive of the generator is checked against brute force over
# the whole cube.

@pytest.mark.parametrize("n", [4, 8])
def test_cube_low_masks_exhaustive(n):
    cube = b1.Cube(n)
    for i in range(n):
        for a in range(cube.size):
            assert bool((cube.low[i] >> a) & 1) == (((a >> i) & 1) == 0)
            assert bool((cube.high[i] >> a) & 1) == (((a >> i) & 1) == 1)


def test_cube_violating_matches_brute_force():
    rng = random.Random(7)
    cube = b1.Cube(8)
    for _ in range(40):
        vs = rng.sample(range(1, 9), 3)
        clause = tuple(sorted((v * rng.choice((1, -1)) for v in vs), key=abs))
        S = cube.violating(clause)
        for a in range(cube.size):
            want = c1.clause_is_violated(clause, b1.mask_to_assignment(a, 8))
            assert bool((S >> a) & 1) == want, (clause, a)


def test_cube_planes_match_brute_force():
    """Bit-sliced violated-clause counts vs one-at-a-time evaluation."""
    rng = random.Random(11)
    cube = b1.Cube(8)
    clauses = b1._random_clauses(rng, 8, 30)
    planes = cube.violation_planes(clauses)
    want = Counter()
    for a in range(cube.size):
        want[c1.count_violated(clauses, b1.mask_to_assignment(a, 8))] += 1
    for v in range(len(clauses) + 1):
        S = cube.exactly(planes, v)
        assert S.bit_count() == want[v], v
        for a in range(cube.size):
            got = c1.count_violated(clauses, b1.mask_to_assignment(a, 8))
            assert bool((S >> a) & 1) == (got == v)


def test_cube_shells_match_brute_force():
    """Shell dilation vs explicit min-Hamming over the solution set."""
    rng = random.Random(13)
    cube = b1.Cube(8)
    clauses = b1._random_clauses(rng, 8, 24)
    planes = cube.violation_planes(clauses)
    sols = cube.exactly(planes, 0)
    assert sols, "fixture instance must be satisfiable"
    shells = cube.shells(sols)
    sol_tuples = c1.enumerate_solutions(clauses, 8)
    assert sum(s.bit_count() for s in shells) == cube.size
    for a in range(cube.size):
        want = c1.hamming_to_nearest(sol_tuples, b1.mask_to_assignment(a, 8))
        got = [d for d, s in enumerate(shells) if (s >> a) & 1]
        assert got == [want], (a, got, want)


def test_cube_nth_member():
    cube = b1.Cube(6)
    rng = random.Random(3)
    for _ in range(20):
        members = sorted(rng.sample(range(cube.size), 9))
        S = sum(1 << m for m in members)
        assert [cube.nth_member(S, j) for j in range(len(members))] == members


# ------------------------------------------------------------- determinism --

def test_determinism_byte_identical():
    again_i, again_c = b1.gen_corpus(n_instances=48, seed=b1.SEED,
                                     n_vars_rungs=SMALL)
    assert [i.to_dict() for i in again_i] == [i.to_dict() for i in INSTANCES]
    assert [c.to_dict() for c in again_c] == [c.to_dict() for c in CANDIDATES]


def test_determinism_seed_sensitivity():
    other = b1.gen_instances(n_instances=48, seed=b1.SEED + 1, n_vars_rungs=SMALL)
    assert [i.clauses for i in other] != [i.clauses for i in INSTANCES]


def test_candidate_selection_independent_of_corpus_order():
    """Candidates depend on the instance idx through a per-instance RNG
    stream, not on how many instances were generated before it."""
    subset = b1.gen_candidates(INSTANCES[:5], seed=b1.SEED)
    full = [c for c in CANDIDATES if c.instance_idx in {i.idx for i in INSTANCES[:5]}]
    assert [c.to_dict() for c in subset] == [c.to_dict() for c in full]


# ------------------------------------------- independent recomputation pass --

def test_independent_verification_of_whole_pool():
    """Every stored field of every instance and candidate matches its
    recomputation by constraints_checks, which uses a separate representation
    and algorithm."""
    problems = c1.verify_corpus(INSTANCES, CANDIDATES)
    assert problems == [], problems[:10]


@pytest.mark.parametrize("n_vars", [12, 14])
def test_independent_verification_at_large_n(n_vars):
    """Independent verification at large n, one instance per ratio rung."""
    insts = b1.gen_instances(n_instances=6, seed=b1.SEED, n_vars_rungs=(n_vars,))
    cands = b1.gen_candidates(insts, seed=b1.SEED)
    assert {i.n_vars for i in insts} == {n_vars}
    assert c1.verify_corpus(insts, cands) == []


# ------------------------------------------------- the two controlled axes --

def test_exact_violated_count_property():
    for cand in CANDIDATES:
        inst = BY_INST[cand.instance_idx]
        idx = c1.violated_clause_indices(inst.clauses, cand.assignment)
        assert len(idx) == cand.violated
        assert idx == cand.violated_clauses
        assert cand.violated in b1.V_RUNGS


def test_exact_hamming_property():
    sols = {i.idx: c1.enumerate_solutions(i.clauses, i.n_vars) for i in INSTANCES}
    for cand in CANDIDATES:
        want = c1.hamming_to_nearest(sols[cand.instance_idx], cand.assignment)
        assert want == cand.hamming
        assert cand.hamming in b1.H_RUNGS


def test_v0_candidates_genuinely_satisfy():
    seen = 0
    for cand in CANDIDATES:
        if cand.violated == 0:
            inst = BY_INST[cand.instance_idx]
            assert c1.satisfies(inst.clauses, cand.assignment), cand
            assert cand.hamming == 0
            seen += 1
    assert seen == len(INSTANCES), "every instance must offer a v=0 candidate"


def test_structural_coupling_v0_iff_h0():
    """v == 0 holds exactly when h == 0 (a candidate violates nothing exactly
    when it is a solution), over every cell of every instance, not only over
    emitted candidates."""
    for inst in INSTANCES:
        for v, h, count in inst.cells:
            assert (v == 0) == (h == 0), (inst.idx, v, h, count)
            assert count > 0


def test_axes_are_separable_within_the_feasible_region():
    """Every instance supports, among cells with v >= 1, a sweep over v at
    fixed h and a sweep over h at fixed v."""
    v_sweeps = h_sweeps = 0
    for inst in INSTANCES:
        sup = b1.sweep_support(inst)
        if any(len([v for v in vs if v >= 1]) >= 2
               for h, vs in sup["v_at_h"].items() if h >= 1):
            v_sweeps += 1
        if any(len(hs) >= 2 for v, hs in sup["h_at_v"].items() if v >= 1):
            h_sweeps += 1
    assert v_sweeps == len(INSTANCES), f"fixed-h v-sweep missing in some instances"
    assert h_sweeps == len(INSTANCES), f"fixed-v h-sweep missing in some instances"


def test_cell_feasibility_matches_enumeration():
    """Stored cells equal the independently enumerated cells over the target
    grid, so cell feasibility is a property of the full assignment space."""
    for inst in INSTANCES:
        census = c1.joint_census(inst.clauses, inst.n_vars)
        want = tuple((v, h, census[(v, h)]) for v in b1.V_RUNGS for h in b1.H_RUNGS
                     if (v, h) in census)
        assert inst.cells == want, inst.idx
        assert sum(census.values()) == 2 ** inst.n_vars


def test_emitted_candidates_cover_every_feasible_cell():
    by_inst = {}
    for cand in CANDIDATES:
        by_inst.setdefault(cand.instance_idx, set()).add(cand.cell)
    for inst in INSTANCES:
        assert by_inst[inst.idx] == {(v, h) for v, h, _ in inst.cells}


def test_v8_h1_cell_is_structurally_near_empty():
    """The (v=8, h=1) cell is feasible in fewer than 10% of instances. At h=1
    the candidate is one flip of some variable x from a solution s, so it can
    violate only clauses that s satisfies through x alone, and eight such
    clauses rarely co-occur. The v rungs therefore do not reach v=8 at h=1."""
    both = [i for i in INSTANCES if (8, 1) in {(v, h) for v, h, _ in i.cells}]
    assert len(both) / len(INSTANCES) < 0.10, len(both)
    # v=8 is still reachable at h >= 2
    at_h_ge2 = [i for i in INSTANCES
                if any(v == 8 and h >= 2 for v, h, _ in i.cells)]
    assert len(at_h_ge2) > 0


# --------------------------------------------------------- pool structure --

def test_pool_stratification():
    counts = Counter(i.stratum for i in INSTANCES)
    assert len(counts) == len(SMALL) * len(b1.RATIO_RUNGS)
    assert min(counts.values()) == max(counts.values())
    assert {i.idx for i in INSTANCES} == set(range(len(INSTANCES)))


def test_clause_wellformedness_and_no_free_variables():
    for inst in INSTANCES:
        assert len(inst.clauses) == inst.n_clauses == round(inst.ratio * inst.n_vars)
        assert len(set(inst.clauses)) == len(inst.clauses)
        for clause in inst.clauses:
            assert len(clause) == b1.K
            varsx = [abs(l) for l in clause]
            assert len(set(varsx)) == b1.K
            assert varsx == sorted(varsx)
            assert all(1 <= v <= inst.n_vars for v in varsx)
        # a variable in no clause could move h without moving v, decoupling
        # the axes for a reason unrelated to certificate structure
        assert inst.min_var_degree >= 1
        assert min(c1.var_degrees(inst.clauses, inst.n_vars)) == inst.min_var_degree


def test_witness_is_lexicographically_smallest_solution():
    for inst in INSTANCES:
        sols = c1.enumerate_solutions(inst.clauses, inst.n_vars)
        assert c1.satisfies(inst.clauses, inst.witness)
        assert (c1.assignment_mask(inst.witness)
                == min(c1.assignment_mask(s) for s in sols))
        assert len(sols) == inst.solution_count >= 1


def test_difficulty_knob_is_real():
    """As the clause/variable ratio rises, the median solution count falls and
    the median maximum Hamming distance grows."""
    import statistics
    by_ratio = {}
    for inst in INSTANCES:
        by_ratio.setdefault(inst.ratio, []).append(inst)
    med_sols = {r: statistics.median(i.solution_count for i in v)
                for r, v in by_ratio.items()}
    med_h = {r: statistics.median(i.max_hamming for i in v)
             for r, v in by_ratio.items()}
    assert med_sols[2.0] > 4 * med_sols[6.0]
    assert med_h[6.0] > med_h[2.0]
    # the ratio rungs straddle the 3-SAT phase transition (about 4.27)
    assert min(b1.RATIO_RUNGS) < 4.27 < max(b1.RATIO_RUNGS)


def test_no_true_count_shortcut_across_v_rungs():
    """The mean fraction of true variables in a candidate does not vary with
    its violated-clause rung (spread below 0.06, each mean in (0.4, 0.6)), so
    counting true values gives no shortcut to the number of violated clauses."""
    import statistics
    inst = b1.gen_instances(240, b1.SEED, n_vars_rungs=SMALL)
    by_v = {}
    for cand in b1.gen_candidates(inst, b1.SEED):
        by_v.setdefault(cand.violated, []).append(
            sum(cand.assignment) / len(cand.assignment))
    means = {v: statistics.mean(xs) for v, xs in by_v.items()}
    assert set(means) == set(b1.V_RUNGS)
    assert max(means.values()) - min(means.values()) < 0.06, means
    assert all(0.4 < m < 0.6 for m in means.values()), means


def test_candidate_assignments_unique_within_instance():
    """No assignment appears twice among one instance's candidates. (v, h) is
    a function of the assignment, so distinct cells hold distinct assignments."""
    seen = {}
    for cand in CANDIDATES:
        key = (cand.instance_idx, cand.assignment)
        assert key not in seen, (key, seen.get(key), cand.cell)
        seen[key] = cand.cell


def test_full_census_helper_agrees_with_stored_summary():
    for inst in INSTANCES[:12]:
        census = b1.full_census(inst)
        assert sum(census.values()) == 2 ** inst.n_vars
        assert max(v for v, _ in census) == inst.max_violated
        assert max(h for _, h in census) == inst.max_hamming
        assert len(census) == inst.n_nonempty_cells


def test_generator_raises_rather_than_underfilling(monkeypatch):
    """A stratum that cannot be filled raises RuntimeError instead of returning
    a short corpus. The retry budget is reduced only to keep the test fast."""
    monkeypatch.setattr(b1, "_MAX_INSTANCE_TRIES", 200)
    with pytest.raises(RuntimeError, match="filled only"):
        b1.gen_instances(n_instances=2, seed=b1.SEED, n_vars_rungs=(8,),
                         ratio_rungs=(20.0,))       # almost never satisfiable


def test_clause_count_must_cover_all_variables():
    with pytest.raises(ValueError, match="cannot cover"):
        b1._random_clauses(random.Random(0), 12, 3)

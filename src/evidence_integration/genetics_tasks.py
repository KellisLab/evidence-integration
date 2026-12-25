"""Item generator for the genetics domain: pedigree genotype assignment
(family `ped`, domain key `gen1-ped`), one of the held-out science domains,
with an exact brute-force oracle.

Each item is a three-generation autosomal pedigree with complete penetrance
and the mode stated in the prompt (recessive: affected iff aa; dominant:
affected iff AA or Aa). Tiers have 6, 8, 10 or 12 individuals. Founders are
unrelated, every non-founder has both parents in the pedigree, and there is
no consanguinity. The answer is a genotype (AA, Aa, aa) for every individual
that is consistent with Mendelian transmission and every stated phenotype.
The oracle enumerates all 3^N assignments, and an instance is kept only when
2 to 64 assignments are valid, so the task has more than one correct answer
but is still constrained.

There are two clause types: phenotype clauses (one per individual with a
known phenotype) and inheritance clauses (one per non-founder, one allele
from each parent). Checking an assignment is one pass over individuals and
one over parent-child trios. The certificate is "every phenotype clause is
satisfied", which needs no reasoning across generations.

Candidate grid. Candidates are placed by v (clauses violated) and h (Hamming
distance to the nearest valid assignment):
  v0      correct: the anchor, one valid assignment chosen at random.
  k1, b1, k2, b2
          two keep/break pairs, each at equal (v, h). A keep satisfies every
          phenotype clause and violates only inheritance clauses. A break
          violates at least one phenotype clause. Pairs are chosen so the
          keep-minus-break genotype counts stay near zero over each tier.
  t1      trap: every phenotype clause satisfied and exactly one impossible
          transmission (v = 1).
  x1      cross: another item's anchor from the same tier. The structure is
          fixed per tier, so the labels align.
Each candidate records its nearest valid assignment. A reply that gives some
other valid assignment is a correct answer, and the checker recognizes it
from the valid set it recomputes.

Layout: one individual per line, 'II-1: parents I-1 x I-2, affected', with
founders as 'founder' and hidden phenotypes as 'phenotype unknown'. The only
integers in the prompt are individual indices. The answer is
'I-1 Aa, I-2 Aa, II-1 aa, ...' in pedigree order.
"""

from __future__ import annotations

import hashlib
import itertools
import json
import random
from dataclasses import dataclass, field

import numpy as np

SEED = 20260902
FAMILIES = ("ped",)
DOMAIN_OF = {"ped": "gen1-ped"}
ROLE = {"gen1-ped": "test"}
SPLITS = {"calibration": (0, 4000), "main": (4000, 40000)}
N_ITEMS = {"calibration": 120, "main": 1200}
PED_TIERS = ("n6", "n8", "n10h", "n12h")
GENOTYPES = ("AA", "Aa", "aa")
_G_INDEX = {g: i for i, g in enumerate(GENOTYPES)}
VALID_RANGE = (2, 64)

# Fixed pedigree structure per tier: (label, mother, father) with None for
# founders. Generation I is one founder couple; generation II holds their
# children and the founders who marry in; generation III holds the
# grandchildren. No consanguinity: every couple pairs a lineal descendant
# with a married-in founder or the two original founders.
_STRUCTURE = {
    "n6": [("I-1", None, None), ("I-2", None, None),
           ("II-1", "I-1", "I-2"), ("II-2", "I-1", "I-2"),
           ("II-3", None, None), ("III-1", "II-2", "II-3")],
    "n8": [("I-1", None, None), ("I-2", None, None),
           ("II-1", "I-1", "I-2"), ("II-2", "I-1", "I-2"),
           ("II-3", None, None), ("III-1", "II-2", "II-3"),
           ("III-2", "II-2", "II-3"), ("III-3", "II-2", "II-3")],
    "n10h": [("I-1", None, None), ("I-2", None, None),
             ("II-1", "I-1", "I-2"), ("II-2", "I-1", "I-2"),
             ("II-3", "I-1", "I-2"), ("II-4", None, None),
             ("II-5", None, None), ("III-1", "II-1", "II-4"),
             ("III-2", "II-1", "II-4"), ("III-3", "II-3", "II-5")],
    "n12h": [("I-1", None, None), ("I-2", None, None),
             ("II-1", "I-1", "I-2"), ("II-2", "I-1", "I-2"),
             ("II-3", "I-1", "I-2"), ("II-4", None, None),
             ("II-5", None, None), ("III-1", "II-1", "II-4"),
             ("III-2", "II-1", "II-4"), ("III-3", "II-3", "II-5"),
             ("III-4", "II-3", "II-5"), ("III-5", "II-3", "II-5")],
}
HIDDEN_FRACTION = {"n6": 0.0, "n8": 0.0, "n10h": 0.25, "n12h": 0.25}


@dataclass(frozen=True)
class GeneticsCandidate:
    """One candidate assignment with its class, correctness and certificate."""

    cid: str
    value: str
    cclass: str           # correct | keep | keep2 | break | break2 | trap | cross
    correct: bool
    cert: dict
    meta: dict = field(default_factory=dict)

    def to_dict(self) -> dict:
        return {"cid": self.cid, "value": self.value, "cclass": self.cclass,
                "correct": self.correct, "cert": dict(self.cert),
                "meta": dict(self.meta)}


@dataclass(frozen=True)
class Gen1Item:
    """One pedigree item: the prompt payload, the anchor and its candidates."""

    idx: int
    family: str
    tier: str
    prompt_payload: dict
    truth: str            # the anchor, one valid assignment
    truth_meta: dict      # the full valid set, never rendered
    params: dict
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


def covariates(item: Gen1Item) -> dict:
    """Per-item covariates: number of individuals, mode, hidden phenotypes, tier."""
    p =item.prompt_payload
    return {"n_ind": len(p["individuals"]), "mode": p["mode"],
            "hidden": sum(1 for i in p["individuals"]
                          if i["phenotype"] == "unknown"),
            "tier": item.tier}


def _rng(*key) -> random.Random:
    return random.Random(int(hashlib.sha256(
        "|".join(str(k) for k in key).encode()).hexdigest()[:12], 16))


# --------------------------------------------------------------------------
# genetics
# --------------------------------------------------------------------------
def affected(genotype: str, mode: str) -> bool:
    """Whether `genotype` is affected under `mode` (recessive or dominant)."""
    return genotype == "aa" if mode == "recessive" else genotype != "aa"


# _TRANS[m, f, c] is True when a child of genotype index c can come from a
# mother of index m and a father of index f.
_TRANS = np.zeros((3, 3, 3), dtype=bool)
for _m in range(3):
    for _f in range(3):
        alleles_m = GENOTYPES[_m]
        alleles_f = GENOTYPES[_f]
        for am in alleles_m:
            for af in alleles_f:
                child = "".join(sorted(am + af, key=lambda ch: ch != "A"))
                _TRANS[_m, _f, _G_INDEX[child]] = True


def _all_assignments(n: int) -> np.ndarray:
    return np.array(list(itertools.product(range(3), repeat=n)), dtype=np.int8)


_ASSIGN_CACHE: dict = {}


def all_assignments(n: int) -> np.ndarray:
    """All 3^n assignments as rows of genotype indices, cached per n."""
    if n not in _ASSIGN_CACHE:
        _ASSIGN_CACHE[n] = _all_assignments(n)
    return _ASSIGN_CACHE[n]


def valid_mask(structure: list, mode: str, phenotypes: list) -> np.ndarray:
    """Boolean mask over all_assignments(N) of the assignments satisfying
    every phenotype clause and every inheritance clause."""
    n = len(structure)
    A = all_assignments(n)
    mask = np.ones(len(A), dtype=bool)
    label_ix = {lab: i for i, (lab, _, _) in enumerate(structure)}
    for i, ph in enumerate(phenotypes):
        if ph == "unknown":
            continue
        want_aff = (ph == "affected")
        g_aff = np.array([affected(g, mode) for g in GENOTYPES])
        mask &= (g_aff[A[:, i]] == want_aff)
    for i, (lab, mo, fa) in enumerate(structure):
        if mo is None:
            continue
        mask &= _TRANS[A[:, label_ix[mo]], A[:, label_ix[fa]], A[:, i]]
    return mask


def clause_violations(structure: list, mode: str, phenotypes: list,
                      geno: tuple) -> tuple:
    """(phenotype clauses violated, inheritance clauses violated) for one
    assignment given as a tuple of genotype strings."""
    label_ix = {lab: i for i, (lab, _, _) in enumerate(structure)}
    vp = sum(1 for i, ph in enumerate(phenotypes)
             if ph != "unknown" and affected(geno[i], mode) != (ph == "affected"))
    vi = sum(1 for i, (lab, mo, fa) in enumerate(structure) if mo is not None
             and not _TRANS[_G_INDEX[geno[label_ix[mo]]],
                            _G_INDEX[geno[label_ix[fa]]], _G_INDEX[geno[i]]])
    return vp, vi


def canonical(structure: list, geno: tuple) -> str:
    """The canonical answer string, 'I-1 Aa, I-2 Aa, ...', in pedigree order."""
    return ", ".join(f"{lab} {g}" for (lab, _, _), g in zip(structure, geno))


def _hamming(a: tuple, b: tuple) -> int:
    return sum(1 for x, y in zip(a, b) if x != y)


# --------------------------------------------------------------------------
# item construction
# --------------------------------------------------------------------------
def _perturbations(anchor: tuple, n: int):
    """Every single and double genotype change of the anchor."""
    for k in (1, 2):
        for pos in itertools.combinations(range(n), k):
            for repl in itertools.product(range(3), repeat=k):
                g = list(anchor)
                ok = True
                for p_, r_ in zip(pos, repl):
                    if GENOTYPES[r_] == anchor[p_]:
                        ok = False
                        break
                    g[p_] = GENOTYPES[r_]
                if ok:
                    yield tuple(g)


def _counts(g: tuple) -> tuple:
    return tuple(g.count(x) for x in GENOTYPES)


def _ped_core(idx: int, tier: str, seed_key: int):
    """The instance, its valid set, the anchor, the trap candidates, and every
    admissible keep/break pair per (v, h) cell, each with its keep-minus-break
    genotype-count vector. Returns None when the instance is rejected.

    The pairs are chosen later by `_finalize`, against a running count over
    the items generated so far."""
    structure = _STRUCTURE[tier]
    n = len(structure)
    rng = _rng(SEED, "ped", tier, seed_key)
    mode = "recessive" if seed_key % 2 == 0 else "dominant"
    label_ix = {lab: i for i, (lab, _, _) in enumerate(structure)}
    geno: list = [None] * n
    for i, (lab, mo, fa) in enumerate(structure):
        if mo is None:
            geno[i] = rng.choice(("AA", "Aa", "Aa", "aa"))
        else:
            am = rng.choice(geno[label_ix[mo]])
            af = rng.choice(geno[label_ix[fa]])
            geno[i] = "".join(sorted(am + af, key=lambda ch: ch != "A"))
    geno = tuple(geno)
    phen = ["affected" if affected(g, mode) else "unaffected" for g in geno]
    n_hidden = round(HIDDEN_FRACTION[tier] * n)
    if n_hidden:
        for i in rng.sample(range(n), n_hidden):
            phen[i] = "unknown"
    known = [p for p in phen if p != "unknown"]
    if len(set(known)) < 2:
        return None
    mask = valid_mask(structure, mode, phen)
    n_valid = int(mask.sum())
    if not VALID_RANGE[0] <= n_valid <= VALID_RANGE[1]:
        return None
    A = all_assignments(n)
    valid = [tuple(GENOTYPES[g] for g in row) for row in A[mask]]
    valid_set = set(valid)
    anchor = valid[rng.randrange(len(valid))]

    def cert(g: tuple) -> dict:
        vp, vi = clause_violations(structure, mode, phen, g)
        return {"pheno_ok": vp == 0, "v": vp + vi, "v_pheno": vp,
                "v_inherit": vi, "h": min(_hamming(g, v) for v in valid)}

    pool: dict = {}
    certs: dict = {}
    for g in _perturbations(anchor, n):
        if g in valid_set:
            continue
        c = cert(g)
        certs[g] = c
        pool.setdefault((c["v"], c["h"], c["pheno_ok"]), []).append(g)
    options = []          # (cell, keep, break, d) for every admissible pair
    for (v, h, ok), keeps in pool.items():
        if not ok:
            continue
        breaks = pool.get((v, h, False), [])
        if not breaks:
            continue
        ks = list(keeps)
        bs = list(breaks)
        rng.shuffle(ks)
        rng.shuffle(bs)
        for kg in ks[:12]:
            for bg in bs[:12]:
                d = tuple(a - b for a, b in zip(_counts(kg), _counts(bg)))
                options.append(((v, h), kg, bg, d))
    if len({o[0] for o in options}) < 1 or len(options) < 2:
        return None
    ca = _counts(anchor)
    traps = [g for (v, h, ok), gs in pool.items() if ok and v == 1 for g in gs]
    rng.shuffle(traps)
    traps.sort(key=lambda g: _counts(g) != ca)     # count-preserving first
    return {"idx": idx, "tier": tier, "seed_key": seed_key, "mode": mode,
            "structure": structure, "geno": geno, "phen": phen,
            "valid": valid, "n_valid": n_valid, "anchor": anchor,
            "options": options, "traps": traps, "certs": certs,
            "cert": cert}


def _finalize(core: dict, running: list) -> "Gen1Item":
    """Build the item: choose the two keep/break pairs, then the trap.

    Exact genotype-count matching within a pair is usually impossible in the
    small pedigrees, so each pair is chosen to keep the running sum of
    keep-minus-break genotype counts near zero instead. `running` holds that
    sum and is updated in place. Returns None when no two pairs with distinct
    values exist."""
    structure = core["structure"]
    valid = core["valid"]
    cert = core["cert"]
    anchor = core["anchor"]
    truth = canonical(structure, anchor)

    def nearest(g: tuple) -> str:
        best = min(valid, key=lambda v: (_hamming(g, v), v))
        return canonical(structure, best)

    def score(opt):
        d = opt[3]
        after = [abs(s + x) for s, x in zip(running, d)]
        return (sum(after), sum(abs(x) for x in d))

    options = list(core["options"])
    chosen = []
    used_cells: set = set()
    used_vals = {truth}
    for _ in range(2):
        pref = [o for o in options if o[0] not in used_cells
                and canonical(structure, o[1]) not in used_vals
                and canonical(structure, o[2]) not in used_vals]
        if not pref:
            pref = [o for o in options
                    if canonical(structure, o[1]) not in used_vals
                    and canonical(structure, o[2]) not in used_vals]
        if not pref:
            return None
        best = min(pref, key=score)
        chosen.append(best)
        used_cells.add(best[0])
        used_vals.add(canonical(structure, best[1]))
        used_vals.add(canonical(structure, best[2]))
        for i in range(3):
            running[i] += best[3][i]
    cands = [GeneticsCandidate("v0", truth, "correct", True, cert(anchor),
                           {"nearest_valid": truth, "counts": _counts(anchor),
                            "n_valid": core["n_valid"]})]
    for pi, ((v, h), kg, bg, d) in enumerate(chosen):
        suffix = "" if pi == 0 else "2"
        for cid, cls, g in ((f"k{pi + 1}", "keep" + suffix, kg),
                            (f"b{pi + 1}", "break" + suffix, bg)):
            cands.append(GeneticsCandidate(cid, canonical(structure, g), cls,
                                       False, cert(g),
                                       {"nearest_valid": nearest(g),
                                        "counts": _counts(g), "pair": pi + 1,
                                        "cell": [v, h],
                                        "d_counts": list(d)}))
    for g in core["traps"]:
        val = canonical(structure, g)
        if val in used_vals:
            continue
        cands.append(GeneticsCandidate("t1", val, "trap", False, cert(g),
                                   {"nearest_valid": nearest(g),
                                    "counts": _counts(g)}))
        break
    phen = core["phen"]
    individuals = [{"label": lab, "mother": mo, "father": fa,
                    "phenotype": phen[i]}
                   for i, (lab, mo, fa) in enumerate(structure)]
    payload = {"mode": core["mode"], "individuals": individuals}
    params = {"tier": core["tier"], "seed_key": core["seed_key"],
              "mode": core["mode"], "geno": list(core["geno"]), "phen": phen}
    return Gen1Item(core["idx"], "ped", core["tier"], payload, truth,
                    {"valid": [canonical(structure, v) for v in valid],
                     "n_valid": core["n_valid"]},
                    params, tuple(cands))


def _ped_item(idx: int, tier: str, seed_key: int, running=None):
    """One item with pairs chosen against `running`. When `running` is None
    the item is built on its own against zero counts."""
    core = _ped_core(idx, tier, seed_key)
    if core is None:
        return None
    return _finalize(core, running if running is not None else [0, 0, 0])


# --------------------------------------------------------------------------
# grid check, cross candidates, corpus
# --------------------------------------------------------------------------
_GRID_N_CALLS = 0


def assert_candidate_grid(item: Gen1Item) -> None:
    """Raise ValueError unless every candidate is a well-formed assignment in
    pedigree order, no wrong candidate is valid or repeats another value, and
    each class satisfies its certificate definition."""
    global _GRID_N_CALLS
    _GRID_N_CALLS += 1
    n = len(item.prompt_payload["individuals"])
    labels = [i["label"] for i in item.prompt_payload["individuals"]]
    seen = {item.truth: "truth"}
    valid = set(item.truth_meta["valid"])
    for c in item.candidates:
        parts = c.value.split(", ")
        if len(parts) != n:
            raise ValueError(f"item {item.idx}: {c.cid} arity {len(parts)}")
        for part, lab in zip(parts, labels):
            l2, g = part.split(" ")
            if l2 != lab or g not in GENOTYPES:
                raise ValueError(f"item {item.idx}: {c.cid} malformed {part!r}")
        if c.correct != (c.value == item.truth):
            raise ValueError(f"item {item.idx}: {c.cid} correctness flag")
        if not c.correct and c.value in seen:
            raise ValueError(f"item {item.idx}: {c.cid} duplicates {seen[c.value]}")
        if not c.correct and c.value in valid:
            raise ValueError(f"item {item.idx}: wrong candidate {c.cid} is valid")
        seen[c.value] = c.cid
        if c.cclass.startswith("keep") or c.cclass == "trap":
            if not c.cert["pheno_ok"] or c.cert["v_inherit"] < 1:
                raise ValueError(f"item {item.idx}: {c.cid} is not a "
                                 "phenotype-clean inheritance violation")
        if c.cclass.startswith("break") and c.cert["pheno_ok"]:
            raise ValueError(f"item {item.idx}: break {c.cid} violates no "
                             "phenotype clause")
        if c.cclass == "trap" and c.cert["v"] != 1:
            raise ValueError(f"item {item.idx}: trap {c.cid} has v={c.cert['v']}")


def latent_key(item: Gen1Item) -> tuple:
    """The latent parameters of an item, used to check that splits are disjoint."""
    return (item.family, json.dumps(item.params, sort_keys=True))


def _add_cross(items: list) -> list:
    by_cell: dict = {}
    for it in items:
        by_cell.setdefault((it.family, it.tier), []).append(it)
    out = []
    for cell_items in by_cell.values():
        for pos, it in enumerate(cell_items):
            structure = _STRUCTURE[it.tier]
            taken = {c.value for c in it.candidates} | set(it.truth_meta["valid"])
            donor = None
            for off in range(1, len(cell_items)):
                d = cell_items[(pos + off) % len(cell_items)]
                if d.truth not in taken:
                    donor = d
                    break
            if donor is None:
                raise ValueError(f"item {it.idx}: no usable cross donor")
            g = tuple(part.split(" ")[1] for part in donor.truth.split(", "))
            phen = [i["phenotype"] for i in it.prompt_payload["individuals"]]
            vp, vi = clause_violations(structure, it.prompt_payload["mode"],
                                       phen, g)
            valid = [tuple(part.split(" ")[1] for part in v.split(", "))
                     for v in it.truth_meta["valid"]]
            h = min(_hamming(g, v) for v in valid)
            best = min(valid, key=lambda v: (_hamming(g, v), v))
            cand = GeneticsCandidate("x1", donor.truth, "cross", False,
                                 {"pheno_ok": vp == 0, "v": vp + vi,
                                  "v_pheno": vp, "v_inherit": vi, "h": h},
                                 {"donor": donor.idx,
                                  "nearest_valid": canonical(structure, best),
                                  "counts": tuple(g.count(x) for x in GENOTYPES)})
            out.append(Gen1Item(it.idx, it.family, it.tier, it.prompt_payload,
                                it.truth, it.truth_meta, it.params,
                                it.candidates + (cand,)))
    out.sort(key=lambda x: x.idx)
    return out


def gen_family(family: str, split: str) -> list:
    """The split's items for `family`, spread evenly over the tiers, drawn
    from the split's seed range."""
    lo, hi = SPLITS[split]
    want = N_ITEMS[split]
    tiers = PED_TIERS
    per_tier = want // len(tiers)
    extra = want - per_tier * len(tiers)
    items = []
    idx0 = lo * 100 + 2 * 10 ** 7
    for ti, tier in enumerate(tiers):
        need = per_tier + (1 if ti < extra else 0)
        got, key = 0, lo
        running = [0, 0, 0]          # keep-minus-break counts, per tier
        while got < need:
            if key >= hi:
                raise RuntimeError(f"{family}/{tier}: seed range exhausted at "
                                   f"{got}/{need}")
            it = _ped_item(idx0 + key, tier, key, running)
            key += 1
            if it is None:
                continue
            items.append(it)
            got += 1
        idx0 += 10 ** 5
    return items


def gen_corpus(split: str) -> list:
    """The full corpus for one split, with cross candidates added and every
    item's grid checked. Raises RuntimeError when the share of recessive
    items is outside [0.40, 0.60]."""
    if split not in SPLITS:
        raise ValueError(f"unknown split {split!r} (have {sorted(SPLITS)})")
    items = gen_family("ped", split)
    items = _add_cross(items)
    for it in items:
        assert_candidate_grid(it)
    modes = [it.params["mode"] for it in items]
    share = modes.count("recessive") / len(modes)
    if not 0.40 <= share <= 0.60:
        raise RuntimeError(f"mode balance {share:.3f} outside [0.40, 0.60]")
    return items


def gen_all_splits() -> dict:
    """Both splits. Raises RuntimeError if any latent key appears in both."""
    out = {s: gen_corpus(s) for s in SPLITS}
    keys = {s: {latent_key(it) for it in items} for s, items in out.items()}
    inter = keys["calibration"] & keys["main"]
    if inter:
        raise RuntimeError(f"split overlap on latent parameters: "
                           f"{sorted(inter)[:3]}")
    return out


def surface_table(items: list) -> dict:
    """Surface features of every candidate that are not part of the
    certificate: counts of aa, Aa and AA, the number of individuals that match
    the anchor, and the answer length in characters. The tests require that
    none of them separates keep from break by more than 0.10 in rank AUC."""
    out: dict = {"ped": []}
    for it in items:
        anchor = tuple(part.split(" ")[1] for part in it.truth.split(", "))
        for c in it.candidates:
            g = tuple(part.split(" ")[1] for part in c.value.split(", "))
            out["ped"].append({
                "correct": c.correct, "cclass": c.cclass, "tier": it.tier,
                "cell": tuple(c.meta.get("cell", ())),
                "n_aa": g.count("aa"), "n_Aa": g.count("Aa"),
                "n_AA": g.count("AA"),
                "same_as_anchor": sum(1 for x, y in zip(g, anchor) if x == y),
                "char_len": len(c.value)})
    return out

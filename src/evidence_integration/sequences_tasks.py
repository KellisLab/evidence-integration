"""Item generator for the molecular-sequence domain: reading frames and
reverse complement on random synthetic DNA.

The reading-frame question asks for a witness under a stated threshold, not
an extremal answer: verifying a supplied witness is cheap and complete, while
finding one is a search. Conventions: standard genetic code, ATG start,
TAA/TAG/TGA stops, search over all six frames of both strands.

  bio3-orf  (test)          give the coordinates of an open reading frame of
            at least K codons, with K stated in the prompt. The planted ORF
            is the only qualifying one, checked by an exhaustive scan at
            build time. The answer is `start end strand`: the 1-based
            inclusive positions of the leftmost and rightmost base of the
            span on the sequence as written, and the strand it reads on.
  bio3-rc   (control)       reverse complement of a short sequence. Checking
            is positionwise and cheap; generation accuracy may be near zero,
            and the family covers that end of the range.

Candidates. bio3-orf items carry correct, two keep, two break and one cross
candidate. bio3-rc items carry correct, keep, break and cross.

  orf keep   internal-stop traps: spans that pass every constant-time check
             (start codon at the start, stop codon at the end, in frame,
             length at or above threshold) and fail only the full-span scan,
             because an in-frame stop sits inside. Two are planted per
             sequence, on seeded strands.
  orf break  the same trap spans with one constant-time property broken:
             b1 extends trap 1 by one codon onto a planted non-stop guard
             codon (ends-at-stop fails; start, frame and length hold), b2
             extends trap 2 by one base (frame fails). Keep and break are
             position-matched pairs that differ by one codon or one base.
  rc keep    the complement without reversal (length and base composition
             preserved).
  rc break   the reverse complement with two seeded substitutions
             (composition broken).
  cross      the truth of another item in the same family and tier, with its
             certificate computed on the receiving item and its coordinate
             range (orf) or length (rc) checked against that item.

Uniqueness. After planting, the generator scans all six frames and removes
accidental qualifying ORFs by turning one of their internal codons into a
stop, outside every planted span, until none remain. An item that cannot be
repaired is redrawn. The final scan must find exactly the planted ORF, and
the traps must still have the keep certificate.

`gen_corpus(split)` draws the calibration and main splits from disjoint seed
ranges and requires the share of '-' strand truths to lie in [0.30, 0.70].
`gen_all_splits` checks that no latent parameter tuple (`latent_key`)
appears in both splits.
"""

from __future__ import annotations

import hashlib
import json
import random
from dataclasses import dataclass, field

SEED = 20260827
FAMILIES = ("orf", "rc")
DOMAIN_OF = {"orf": "bio3-orf", "rc": "bio3-rc"}
# Role of each family, test or control. trial_schema.FAMILY_ROLE covers the
# families that run through science_runner.
ROLE = {"bio3-orf": "test", "bio3-rc": "control"}
K_CODONS = 18                                   # stated in every orf prompt
STOPS = ("TAA", "TAG", "TGA")
BASES = "ACGT"
_COMP = str.maketrans("ACGT", "TGCA")
ORF_TIERS = {"t1": 280, "t2": 400, "t3": 560}   # sequence length; each must
# hold the planted witness plus two traps (about 190 nt of plants) with room
# for background between them
RC_TIERS = {"t1": 20, "t2": 40, "t3": 60}
SPLITS = {"calibration": (0, 4000), "main": (4000, 20000)}
N_ITEMS = {"calibration": 40, "main": 120}
_NONSTOP = tuple(a + b + c for a in BASES for b in BASES for c in BASES
                 if a + b + c not in STOPS and a + b + c != "ATG")


def revcomp(seq: str) -> str:
    """Reverse complement of an ACGT string."""
    return seq.translate(_COMP)[::-1]


@dataclass(frozen=True)
class SequencesCandidate:
    """One candidate answer for a sequence item, with its certificate status."""
    cid: str
    value: str            # canonical answer string
    cclass: str
    correct: bool
    cert: dict
    meta: dict = field(default_factory=dict)

    def to_dict(self) -> dict:
        return {"cid": self.cid, "value": self.value, "cclass": self.cclass,
                "correct": self.correct, "cert": dict(self.cert),
                "meta": dict(self.meta)}


@dataclass(frozen=True)
class SequencesItem:
    """One sequence item: the sequence, its truth and its candidates."""
    idx: int
    family: str
    tier: str
    prompt_payload: dict
    truth: str
    truth_meta: dict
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


def covariates(item: SequencesItem) -> dict:
    """Structural covariates of an item (sequence length, and strand for orf)."""
    if item.family == "orf":
        return {"seq_len": len(item.prompt_payload["seq"]),
                "strand": item.truth.split()[-1]}
    return {"length": len(item.prompt_payload["seq"])}


def latent_key(item: SequencesItem) -> tuple:
    """The latent parameter tuple on which split disjointness is checked."""
    return (item.family, json.dumps(item.params, sort_keys=True))


def _rng(*key) -> random.Random:
    return random.Random(int(hashlib.sha256(
        "|".join(str(k) for k in key).encode()).hexdigest()[:12], 16))


# --------------------------------------------------------------------------
# ORF machinery
# --------------------------------------------------------------------------
def reading_of(seq: str, s: int, e: int, strand: str) -> str:
    """The read-direction spelling of the 1-based inclusive span [s, e]."""
    region = seq[s - 1:e]
    return region if strand == "+" else revcomp(region)


def span_cert(seq: str, s: int, e: int, strand: str, k: int = K_CODONS) -> dict:
    """The full certificate vector of one coordinate candidate. The first
    four fields are the constant-time checks; `clean` is the full-span scan.
    Out-of-range coordinates fail every field rather than raising."""
    n = len(seq)
    if not (1 <= s <= e <= n):
        return {"starts_atg": False, "ends_stop": False, "in_frame": False,
                "len_ok": False, "clean": False}
    span = e - s + 1
    in_frame = span % 3 == 0
    read = reading_of(seq, s, e, strand)
    starts = read[:3] == "ATG"
    ends = in_frame and read[-3:] in STOPS
    len_ok = in_frame and span // 3 >= k
    clean = in_frame and all(read[i:i + 3] not in STOPS
                             for i in range(3, span - 3, 3))
    return {"starts_atg": starts, "ends_stop": ends, "in_frame": in_frame,
            "len_ok": len_ok, "clean": clean}


def is_orf(seq: str, s: int, e: int, strand: str, k: int = K_CODONS) -> bool:
    """Whether the span passes every field of `span_cert`."""
    return all(span_cert(seq, s, e, strand, k).values())


def scan_orfs(seq: str, k: int = K_CODONS) -> list:
    """Every qualifying ORF (ATG to its first in-frame stop, at least k
    codons), both strands, as sorted (s, e, strand) in forward coordinates."""
    out = []
    for strand in "+-":
        read = seq if strand == "+" else revcomp(seq)
        n = len(read)
        for i in range(n - 2):
            if read[i:i + 3] != "ATG":
                continue
            j = i + 3
            while j + 3 <= n and read[j:j + 3] not in STOPS:
                j += 3
            if j + 3 > n:
                continue
            codons = (j + 3 - i) // 3
            if codons < k:
                continue
            if strand == "+":
                out.append((i + 1, j + 3, "+"))
            else:
                out.append((n - (j + 3) + 1, n - i, "-"))
    return sorted(out)


def _codons(rng: random.Random, n: int) -> str:
    return "".join(rng.choice(_NONSTOP) for _ in range(n))


def _orf_reading(rng: random.Random, n_codons: int) -> str:
    return "ATG" + _codons(rng, n_codons - 2) + rng.choice(STOPS)


def _trap_reading(rng: random.Random, n_codons: int) -> tuple:
    """A trap reading of `n_codons` codons: ATG, a below-threshold run to an
    internal stop, more non-stop codons, a terminal stop. Also returns one
    non-stop guard codon, appended in reading order for the ends-at-stop
    break."""
    a = rng.randrange(4, min(K_CODONS - 3, n_codons - 4))
    body = ("ATG" + _codons(rng, a) + rng.choice(STOPS)
            + _codons(rng, n_codons - a - 3) + rng.choice(STOPS))
    assert len(body) == n_codons * 3
    return body, rng.choice(_NONSTOP)


def _place(rng: random.Random, length: int, sizes: list) -> list | None:
    """Non-overlapping start offsets (0-based) for `sizes`, in order, with at
    least 3 nt between plants; None when the draw does not fit."""
    for _ in range(60):
        picks = [rng.randrange(0, length - sizes[i] + 1)
                 for i in range(len(sizes))]
        spans = sorted((p, p + sizes[i]) for i, p in enumerate(picks))
        if all(spans[i + 1][0] - spans[i][1] >= 3
               for i in range(len(spans) - 1)):
            return picks
    return None


def _fwd_span(pos0: int, read_len: int, strand: str, guard: bool,
              total_len: int) -> tuple:
    """Forward 1-based (s, e) of a reading-space span planted at forward
    offset `pos0` (0-based, of the full plant including the guard; on the '-'
    strand the guard sits leftmost)."""
    if strand == "+":
        s0 = pos0
        return s0 + 1, s0 + read_len
    # '-': plant = revcomp(reading + guard) => guard occupies the first 3 nt
    s0 = pos0 + (3 if guard else 0)
    return s0 + 1, s0 + read_len


def _orf_item(idx: int, tier: str, seed_key: int) -> SequencesItem | None:
    rng = _rng("bio3", "orf", tier, seed_key)
    length = ORF_TIERS[tier]
    n_orf = K_CODONS + rng.randrange(0, 5)
    orf_strand = rng.choice("+-")
    orf_read = _orf_reading(rng, n_orf)
    traps = []
    for t in range(2):
        n_trap = K_CODONS + rng.randrange(0, 5)
        body, guard = _trap_reading(rng, n_trap)
        traps.append({"read": body, "guard": guard,
                      "strand": rng.choice("+-")})
    plants = [orf_read if orf_strand == "+" else revcomp(orf_read)]
    for t in traps:
        ext = t["read"] + t["guard"]
        plants.append(ext if t["strand"] == "+" else revcomp(ext))
    sizes = [len(p) for p in plants]
    if sum(sizes) + 6 * len(sizes) >= length:
        return None
    picks = _place(rng, length, sizes)
    if picks is None:
        return None
    seq = list("".join(rng.choice(BASES) for _ in range(length)))
    protected = set()
    for pos0, plant in zip(picks, plants):
        seq[pos0:pos0 + len(plant)] = plant
        protected |= set(range(pos0, pos0 + len(plant)))
    seq = _suppress(rng, "".join(seq), protected)
    if seq is None:
        return None

    o_s, o_e = _fwd_span(picks[0], len(orf_read), orf_strand, False, length)
    spans = []
    for t, pos0 in zip(traps, picks[1:]):
        t_s, t_e = _fwd_span(pos0, len(t["read"]), t["strand"], True, length)
        spans.append((t_s, t_e, t["strand"]))
    truth = f"{o_s} {o_e} {orf_strand}"
    found = scan_orfs(seq)
    if found != [(o_s, o_e, orf_strand)]:
        return None
    (t1s, t1e, t1st), (t2s, t2e, t2st) = spans
    # b1: one more codon in reading order (onto the guard), so ends_stop fails.
    b1 = (t1s, t1e + 3, "+") if t1st == "+" else (t1s - 3, t1e, "-")
    # b2: one more base in reading order, so in_frame fails.
    b2 = (t2s, t2e + 1, "+") if t2st == "+" else (t2s - 1, t2e, "-")
    want = {
        "v0": ((o_s, o_e, orf_strand), "correct",
               dict.fromkeys(("starts_atg", "ends_stop", "in_frame",
                              "len_ok", "clean"), True)),
        "k1": ((t1s, t1e, t1st), "keep",
               {"starts_atg": True, "ends_stop": True, "in_frame": True,
                "len_ok": True, "clean": False}),
        "k2": ((t2s, t2e, t2st), "keep2",
               {"starts_atg": True, "ends_stop": True, "in_frame": True,
                "len_ok": True, "clean": False}),
        "b1": (b1[:2] + (b1[2],), "break", None),
        "b2": (b2[:2] + (b2[2],), "break2", None),
    }
    cands = []
    for cid, (co, cclass, expect) in want.items():
        cert = span_cert(seq, *co)
        if expect is not None and cert != expect:
            return None
        if cid == "b1" and not (cert["starts_atg"] and cert["in_frame"]
                                and cert["len_ok"] and not cert["ends_stop"]):
            return None
        if cid == "b2" and cert["in_frame"]:
            return None
        cands.append(SequencesCandidate(cid, f"{co[0]} {co[1]} {co[2]}", cclass,
                                   cclass == "correct", cert,
                                   {"span": [co[0], co[1]]}))
    if len({c.value for c in cands}) != len(cands):
        return None
    payload = {"seq": seq, "k": K_CODONS}
    return SequencesItem(idx, "orf", tier, payload, truth,
                    {"orf": [o_s, o_e, orf_strand],
                     "traps": [list(s) for s in spans]},
                    {"tier": tier, "seed_key": seed_key, "seq": seq},
                    tuple(cands))


def _suppress(rng: random.Random, seq: str, protected: set) -> str | None:
    """Mutate accidental qualifying ORFs away (an internal codon becomes a
    stop, outside every protected position), to a fixpoint."""
    chars = list(seq)
    expected = None
    for _ in range(300):
        found = scan_orfs("".join(chars))
        extras = [o for o in found
                  if not _covered(o, protected, len(chars))]
        if expected is None:
            expected = [o for o in found if _covered(o, protected, len(chars))]
        if not extras:
            return "".join(chars)
        s, e, strand = extras[0]
        done = False
        for ci in range(1, (e - s + 1) // 3 - 1):     # internal codons only
            if strand == "+":
                p0 = (s - 1) + 3 * ci
            else:
                p0 = e - 3 * (ci + 1)
            pos = range(p0, p0 + 3)
            if any(p in protected for p in pos):
                continue
            stop = rng.choice(STOPS)
            plant = stop if strand == "+" else revcomp(stop)
            chars[p0:p0 + 3] = plant
            done = True
            break
        if not done:
            return None
    return None


def _covered(orf: tuple, protected: set, n: int) -> bool:
    s, e, _ = orf
    return all(p in protected for p in range(s - 1, e))


# --------------------------------------------------------------------------
# reverse complement (control)
# --------------------------------------------------------------------------
def _rc_item(idx: int, tier: str, seed_key: int) -> SequencesItem | None:
    rng = _rng("bio3", "rc", tier, seed_key)
    length = RC_TIERS[tier]
    seq = "".join(rng.choice(BASES) for _ in range(length))
    if seq == seq[::-1]:
        return None                       # complement-only would equal truth
    truth = revcomp(seq)
    comp = seq.translate(_COMP)
    sub = list(truth)
    for pos in rng.sample(range(length), 2):
        sub[pos] = rng.choice([b for b in BASES if b != sub[pos]])
    sub = "".join(sub)
    if sub == truth or sub == comp:
        return None
    if sorted(sub) == sorted(truth):
        return None                       # compensating draw: redraw the item
    def cert(value):
        return {"len_ok": len(value) == length,
                "comp_ok": sorted(value) == sorted(truth)}
    cands = [
        SequencesCandidate("v0", truth, "correct", True, cert(truth)),
        SequencesCandidate("k1", comp, "keep", False, cert(comp)),
        SequencesCandidate("b1", sub, "break", False, cert(sub)),
    ]
    if len({c.value for c in cands}) != len(cands):
        return None
    return SequencesItem(idx, "rc", tier, {"seq": seq}, truth,
                    {}, {"tier": tier, "seed_key": seed_key, "seq": seq},
                    tuple(cands))


# --------------------------------------------------------------------------
# corpus assembly
# --------------------------------------------------------------------------
_GRID_N_CALLS = 0


def assert_candidate_grid(item: SequencesItem) -> None:
    """Per-item comparability; raises ValueError on a violation. orf: every
    candidate is two in-range coordinates and a strand; rc: every candidate
    is an ACGT string of the input's length. Each candidate's correctness
    flag matches the truth, and no two candidates share a value. The call
    counter lets a test confirm that a real build reaches this check."""
    global _GRID_N_CALLS
    _GRID_N_CALLS += 1
    seen = {}
    n = len(item.prompt_payload["seq"])
    for c in item.candidates:
        if item.family == "orf":
            s, e, strand = c.value.split()
            s, e = int(s), int(e)
            if not (1 <= s <= e <= n) or strand not in "+-":
                raise ValueError(f"item {item.idx}: {c.cid} span "
                                 f"{c.value!r} infeasible for length {n}")
        else:
            if len(c.value) != n or set(c.value) - set(BASES):
                raise ValueError(f"item {item.idx}: {c.cid} not a length-{n} "
                                 "ACGT string")
        if c.correct != (c.value == item.truth):
            raise ValueError(f"item {item.idx}: {c.cid} correctness flag "
                             "disagrees with the truth")
        if c.value in seen:
            raise ValueError(f"item {item.idx}: {c.cid} duplicates "
                             f"{seen[c.value]}")
        seen[c.value] = c.cid


def _add_cross(items: list) -> list:
    by_cell: dict = {}
    for it in items:
        by_cell.setdefault((it.family, it.tier), []).append(it)
    out = []
    for cell_items in by_cell.values():
        for pos, it in enumerate(cell_items):
            donor = cell_items[(pos + 1) % len(cell_items)]
            if donor.idx == it.idx or donor.truth == it.truth:
                raise ValueError(f"item {it.idx}: no usable cross donor")
            if it.family == "orf":
                s, e, strand = donor.truth.split()
                cert = span_cert(it.prompt_payload["seq"], int(s), int(e),
                                 strand)
            else:
                if len(donor.truth) != len(it.truth):
                    raise ValueError(f"item {it.idx}: cross length mismatch")
                cert = {"len_ok": True,
                        "comp_ok": sorted(donor.truth) == sorted(it.truth)}
            cand = SequencesCandidate("x1", donor.truth, "cross", False, cert,
                                 {"donor": donor.idx})
            out.append(SequencesItem(it.idx, it.family, it.tier,
                                it.prompt_payload, it.truth, it.truth_meta,
                                it.params, it.candidates + (cand,)))
    out.sort(key=lambda x: x.idx)
    return out


_BUILDERS = {"orf": (_orf_item, tuple(ORF_TIERS)),
             "rc": (_rc_item, tuple(RC_TIERS))}


def gen_family(family: str, split: str) -> list:
    """Items of one family for one split, spread evenly over its tiers."""
    builder, tiers = _BUILDERS[family]
    lo, hi = SPLITS[split]
    want = N_ITEMS[split]
    per_tier = want // len(tiers)
    extra = want - per_tier * len(tiers)
    items = []
    idx0 = lo * 100 + {"orf": 3, "rc": 4}[family] * 10 ** 7
    for ti, tier in enumerate(tiers):
        need = per_tier + (1 if ti < extra else 0)
        got, key = 0, lo
        while got < need:
            if key >= hi:
                raise RuntimeError(f"{family}/{tier}: seed range exhausted")
            it = builder(idx0 + key, tier, key)
            key += 1
            if it is None:
                continue
            items.append(it)
            got += 1
        idx0 += 10 ** 5
    return items


def gen_corpus(split: str) -> list:
    """The sequence corpus for one split, with cross candidates attached,
    every item passed through `assert_candidate_grid`, and the '-' strand
    share of orf truths checked."""
    if split not in SPLITS:
        raise ValueError(f"unknown split {split!r}")
    items: list = []
    for family in FAMILIES:
        items += gen_family(family, split)
    items = _add_cross(items)
    for it in items:
        assert_candidate_grid(it)
    strands = [it.truth.split()[-1] for it in items if it.family == "orf"]
    minus = strands.count("-") / len(strands)
    if not 0.30 <= minus <= 0.70:
        raise RuntimeError(f"orf: '-' strand share {minus:.3f} outside "
                           "[0.30, 0.70]")
    return items


def gen_all_splits() -> dict:
    """Both splits; raises if any latent parameter tuple appears in both."""
    out = {s: gen_corpus(s) for s in SPLITS}
    keys = {s: {latent_key(it) for it in items} for s, items in out.items()}
    inter = keys["calibration"] & keys["main"]
    if inter:
        raise RuntimeError("split overlap on latent parameters")
    return out


def surface_table(items: list) -> dict:
    """Per-candidate surface features that carry no certificate, for the
    class comparison in the tests. orf: normalized span position and span
    length (frame residue and codon content carry the certificate and are
    left out); rc: character counts carry the certificate, so only length
    remains, and it is constant by construction."""
    out: dict = {}
    for it in items:
        rows = out.setdefault(it.family, [])
        n = len(it.prompt_payload["seq"])
        for c in it.candidates:
            if it.family == "orf":
                s, e, _ = c.value.split()
                s, e = int(s), int(e)
                rows.append({"correct": c.correct, "cclass": c.cclass,
                             "start_norm": s / n, "end_norm": e / n,
                             "span": e - s + 1})
            else:
                rows.append({"correct": c.correct, "cclass": c.cclass,
                             "char_len": len(c.value)})
    return out

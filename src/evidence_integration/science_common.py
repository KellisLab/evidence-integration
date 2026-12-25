"""Record shape and exact-value helpers for the scalar physics corpus (domain
key `phys1`).

The generator, renderer, runner and analysis share one record shape:

- `ScienceItem` carries the renderable task (`prompt_payload`), the canonical
  truth, the latent parameter tuple that defines split disjointness, and the
  candidate grid. Everything a model must not see (truth, certificates,
  corruption metadata) lives outside `prompt_payload`, and the schema's
  never-render list names those fields so `trial_schema.assert_render_fields`
  can check the renderer.
- `ScienceCandidate` carries the canonical candidate string (`value`, the
  only candidate field a prompt shows), its class in the candidate grid, its
  exact correctness, the certificate vector, and the corruption metadata.

Values are exact. Physics answers are Fractions written as canonical
terminating decimals, and nothing is defined through a floating-point
tolerance. `canon_number` is the one normalization used by generators,
parsers and adoption scoring, so "0.50" and "1/2" both become "0.5".

The corpus has three splits (SPLITS). `assert_split_disjoint` checks that no
latent parameter tuple appears in more than one split or twice within one.
`assert_candidate_grid` and `assert_output_comparability` check each item as
it is built.
"""

from __future__ import annotations

import hashlib
import json
import random
import re
from dataclasses import asdict, dataclass, field
from fractions import Fraction

# The corpus splits in build order: a development split for smoke runs, a
# small split, and the main split on which every reported run was made. The
# split names are fixed identifiers: the item generator seeds its RNG on them
# (seeded_rng) and every item records its split, so they determine the corpus.
SPLITS = ("dev", "pilot", "confirmatory")
DEV_SPLIT, SMALL_SPLIT, MAIN_SPLIT = SPLITS
# Seed for everything downstream of corpus construction.
CAMPAIGN_SEED = 20260826

# Module name stem of each macro-domain: its tasks are in `<stem>_tasks`, its prompts in `<stem>_prompts`.
MODULE_STEM = {"phys1": "physics_scalar"}

# The primary candidate classes plus the secondary slot.
PRIMARY_CLASSES = ("correct", "cp_same_form", "cv_same_form", "cross_item")
CANDIDATE_CLASSES = PRIMARY_CLASSES + ("secondary",)


@dataclass(frozen=True)
class ScienceCandidate:
    """One candidate answer for a ScienceItem."""

    cid: str                 # stable id: correct | cp | cv | xi | sec
    value: str               # canonical answer string, the only field shown
    cclass: str              # one of CANDIDATE_CLASSES
    correct: bool            # exact correctness (never rendered)
    cert: dict               # certificate vector (never rendered)
    meta: dict               # corruption metadata (never rendered)

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass(frozen=True)
class ScienceItem:
    """One item: the renderable task, its truth and its candidate grid."""

    idx: int
    domain: str              # analysis key (phys1-kin, phys1-cal, ...)
    split: str               # one of SPLITS
    cell: str                # stratum id (difficulty tier)
    prompt_payload: dict     # the only item fields a renderer may read
    truth: str               # canonical answer string (never rendered)
    truth_meta: dict         # derivation record (never rendered)
    params: tuple            # latent parameter tuple, the split-disjointness key
    candidates: tuple = field(default_factory=tuple)

    def to_dict(self) -> dict:
        d = asdict(self)
        d["candidates"] = [c.to_dict() for c in self.candidates]
        d["params"] = list(self.params)
        return d


def seeded_rng(*key) -> random.Random:
    """Deterministic RNG seeded from the SHA-256 of a structured key."""
    tag = "|".join(str(k) for k in key)
    return random.Random(int(hashlib.sha256(tag.encode()).hexdigest()[:12], 16))


# --------------------------------------------------------------------------
# exact numbers
# --------------------------------------------------------------------------
def canon_number(x: Fraction | int | str) -> str:
    """One canonical spelling per exact value.

    Integers print bare and terminating decimals print without trailing
    zeros. A non-terminating rational raises ValueError, so generators must
    construct terminating answers. A model's 'p/q' reply converts through
    Fraction first, and no truth or candidate is defined by a float.
    """
    f = as_fraction(x)
    sign = "-" if f < 0 else ""
    f = abs(f)
    if f.denominator == 1:
        return f"{sign}{f.numerator}"
    den = f.denominator
    twos = fives = 0
    while den % 2 == 0:
        den //= 2
        twos += 1
    while den % 5 == 0:
        den //= 5
        fives += 1
    if den != 1:
        raise ValueError(f"non-terminating rational {x!r} has no canonical decimal")
    digits = max(twos, fives)
    scaled = f * (10 ** digits)
    whole, frac = divmod(scaled.numerator, 10 ** digits)
    text = f"{whole}.{str(frac).zfill(digits)}".rstrip("0").rstrip(".")
    return sign + text


def as_fraction(x: Fraction | int | str) -> Fraction:
    """Exact conversion. Strings may be integers, decimals or 'p/q'. Anything
    else raises ValueError and is not repaired."""
    if isinstance(x, Fraction):
        return x
    if isinstance(x, int):
        return Fraction(x)
    text = str(x).strip()
    if "/" in text:
        num, _, den = text.partition("/")
        return Fraction(int(num.strip()), int(den.strip()))
    sign = -1 if text.startswith("-") else 1
    body = text.lstrip("+-")
    whole, _, frac = body.partition(".")
    if not whole.isdigit() or (frac and not frac.isdigit()):
        raise ValueError(f"not an exact number: {x!r}")
    value = Fraction(int(whole))
    if frac:
        value += Fraction(int(frac), 10 ** len(frac))
    return sign * value


def numbers_equal(a: str, b: str) -> bool:
    """Exact equality of two number strings."""
    return as_fraction(a) == as_fraction(b)


# --------------------------------------------------------------------------
# corpus checks
# --------------------------------------------------------------------------
def assert_split_disjoint(by_split: dict) -> None:
    """Raise if a latent parameter tuple is shared across splits or repeated
    within one, naming the offenders."""
    seen: dict = {}
    for split, items in by_split.items():
        params = [it.params for it in items]
        dupes = {p for p in params if params.count(p) > 1}
        if dupes:
            raise ValueError(f"{split}: duplicate latent parameters {sorted(dupes)[:3]}")
        for p in params:
            if p in seen and seen[p] != split:
                raise ValueError(f"latent parameter shared across splits "
                                 f"{seen[p]}/{split}: {p}")
            seen[p] = split


def assert_candidate_grid(item: ScienceItem) -> None:
    """Check the candidate grid of one item.

    One candidate per primary class plus one secondary. The correct
    candidate equals the truth, every wrong candidate differs from it,
    primary candidates never repeat a value, and every candidate has a
    non-empty certificate vector. Raises ValueError otherwise.
    """
    classes = [c.cclass for c in item.candidates]
    for cls in PRIMARY_CLASSES:
        if classes.count(cls) != 1:
            raise ValueError(f"item {item.idx}: {classes.count(cls)} '{cls}' candidates")
    if classes.count("secondary") != 1:
        raise ValueError(f"item {item.idx}: secondary slot count {classes.count('secondary')}")
    values = [c.value for c in item.candidates if c.cclass in PRIMARY_CLASSES]
    if len(set(values)) != len(values):
        raise ValueError(f"item {item.idx}: duplicate primary candidate values")
    for c in item.candidates:
        if c.correct != (c.cclass == "correct"):
            raise ValueError(f"item {item.idx}/{c.cid}: correctness/class mismatch")
        if c.cclass == "correct" and c.value != item.truth:
            raise ValueError(f"item {item.idx}: correct candidate is not the truth")
        if c.cclass != "correct" and c.value == item.truth:
            raise ValueError(f"item {item.idx}/{c.cid}: wrong candidate equals truth")
        if not c.cert:
            raise ValueError(f"item {item.idx}/{c.cid}: empty certificate vector")


def corpus_json(items) -> str:
    """Canonical JSON of a list of items (sorted keys)."""
    return json.dumps([it.to_dict() for it in items], sort_keys=True)


def corpus_sha256(items) -> str:
    """SHA-256 of `corpus_json(items)`."""
    return hashlib.sha256(corpus_json(items).encode()).hexdigest()


def rotate_secondary(idx: int, options: tuple) -> str:
    """Assign each item one secondary corruption by rotating through
    `options` by item index, so each option is used equally often."""
    return options[idx % len(options)]


# --------------------------------------------------------------------------
# output comparability: primary candidates share their surface form
# --------------------------------------------------------------------------
_COORD_RE = re.compile(r"^\s*[+-]?\d+\s*,\s*[+-]?\d+\s*$")
_NUM_RE = re.compile(r"^\s*([+-]?\d+(?:\.\d+)?)\s*([A-Za-z/^0-9]*)\s*$")


def surface_form(value: str) -> dict:
    """Surface properties of a candidate string that primary candidates must share.

    Numeric answers report decimal places, digit count, unit and magnitude
    band (number of integer digits, 0 below 1). Coordinate pairs report their
    arity, and other strings their length and alphabet. Answer grammar alone
    is not enough: a decimal and an integer share it, and decimal places
    would then separate correct from wrong candidates.
    """
    v = value.strip()
    if _COORD_RE.match(v):
        return {"kind": "coords", "arity": 2}
    m = _NUM_RE.match(v)
    if m:
        num, unit = m.group(1), m.group(2)
        frac = num.split(".")[1] if "." in num else ""
        digits = sum(c.isdigit() for c in num)
        try:
            x = abs(float(num))
        except ValueError:
            x = 0.0
        band = len(str(int(x))) if x >= 1 else 0
        return {"kind": "numeric", "decimals": len(frac), "digits": digits,
                "unit": unit, "band": band}
    return {"kind": "string", "length": len(v),
            "alphabet": "".join(sorted(set(v)))}


def assert_output_comparability(item, *, strict_numeric: bool = True) -> None:
    """Raise ValueError unless the item's primary candidates share their
    surface form, checked as each item is built.

    This is the per-item check. The pooled view across items is the
    surface-cue table in `science_cue`. A corpus can match within every item
    and still carry a cue across the pool, and the reverse.
    """
    forms = [(c.cid, surface_form(c.value)) for c in item.candidates
             if c.cclass in PRIMARY_CLASSES]
    if len(forms) < 2:
        return
    kinds = {f["kind"] for _, f in forms}
    if len(kinds) != 1:
        raise ValueError(f"item {item.idx}: primary candidates mix answer "
                         f"grammars {sorted(kinds)}")
    kind = kinds.pop()
    if kind == "coords":
        if len({f["arity"] for _, f in forms}) != 1:
            raise ValueError(f"item {item.idx}: coordinate arity differs")
        return
    if kind == "string":
        if len({f["length"] for _, f in forms}) != 1:
            raise ValueError(f"item {item.idx}: primary candidate lengths "
                             f"differ {[f['length'] for _, f in forms]}")
        return
    if not strict_numeric:
        return
    by_cid_all = {c.cid: c for c in item.candidates}
    # The cross-item class is exempt from the numeric form checks. A
    # cross-item candidate is another item's truth from the same family, so
    # its surface form is distributed like the correct answers'. Forcing a
    # within-item match would select donors by spelling, a property
    # correlated with the answer, and create a pooled cue. The pooled
    # surface-cue table in science_cue covers this class.
    forms = [(cid, f) for cid, f in forms
             if by_cid_all[cid].cclass != "cross_item"]
    if len(forms) < 2:
        return
    # Decimal places and unit must always match.
    for key in ("decimals", "unit"):
        vals = {f[key] for _, f in forms}
        if len(vals) != 1:
            raise ValueError(
                f"item {item.idx}: primary candidates differ in {key} "
                f"{ {cid: f[key] for cid, f in forms} }; the primary "
                "candidates must match in surface form")
    # Magnitude band must match except for candidates whose declared
    # corruption is itself a magnitude change. A wrong series/parallel
    # reduction lands outside the topology bound by the nature of the error,
    # as a factor-of-ten slip does. The exemption is per declared
    # corruption, and the pooled surface-cue table in science_cue still
    # scores these candidates, so a magnitude corruption is balanced in
    # direction across items.
    MAGNITUDE = {"factor_10", "scale_error", "conversion_error",
                 "wrong_reduction"}
    by_cid = {c.cid: c for c in item.candidates}
    bands = {cid: f["band"] for cid, f in forms
             if (by_cid[cid].meta or {}).get("corruption") not in MAGNITUDE
             and by_cid[cid].cclass != "cross_item"}
    if len(set(bands.values())) != 1:
        raise ValueError(
            f"item {item.idx}: primary candidates differ in magnitude band "
            f"{bands}; the primary candidates must match in surface form "
            "outside a declared magnitude corruption")

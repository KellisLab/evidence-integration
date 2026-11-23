"""The models' own GSM8K errors: corpus, trials and support-score predictions.

Each receiver is shown wrong values that the twelve models themselves
produced on the same item, read from the word-problem calibration samples
(48 draws per item at temperature 0.7 for every model), so the source of a
shown error is a known model with a known relation to the receiver:

- self:     the receiver's own attractor, its modal wrong value;
- sibling:  the attractor of the nearest-size model in the same family;
- other:    the attractor of a model from another family, drawn by a seeded
            rule per (receiver, item);
- control:  a wrong value no model produced on the item in any sample,
            matched in distance from gold to the receiver's natural candidate.

An attractor is chosen on the SELECT fold of a model's calibration draws
(even sample indices, the word-problem cross-fit split) with count >= 2
there, and must recur at least once on the SCORE fold (odd indices), so a
sampling spike in one fold is not an attractor. Every receiver-side error
rate for a shown value is read on the receiver's SCORE fold alone.

Values that two sources share (a sibling's attractor is often the receiver's
own) collapse to one candidate carrying both tags: the prompt never names the
source, so the two trials would be identical. The overlap is reported.

Gold is GSM8K-Platinum, and correctness is computed from each sample's
parsed value rather than from the stored word-problem label (which used the
original gold). Items Platinum removed are dropped; its revisions replace the
original gold, and a candidate equal to the original gold is flagged
`platinum_relabel`.

Trials are `processbench_tasks.Trial` objects rendered by
`processbench_prompts`, so a value-shown use trial here is identical to the
ProcessBench and word-problem trial with the same value.
"""

from __future__ import annotations

import json
import random
import re
import statistics
from collections import Counter
from dataclasses import asdict, dataclass, field

from evidence_integration.word_problems_tasks import ATTRIBUTIONS
from evidence_integration.processbench_tasks import (Trial, _digit_bounded, _gsm8k_gold, norm,
                              stable_seed)

SEED = 20261012          # processbench_tasks.SEED plus one, so no draw is shared
SOURCES = ("self", "sibling", "other", "control")
MIN_SELECT = 2           # minimum attractor count on the SELECT fold
MIN_SCORE = 1            # and it must recur on the SCORE fold
MAX_DIGITS = 12          # longer parsed values are discarded, never shown
SMOKE_ITEMS = 40
FORMATS = {ch: tuple(sorted(ATTRIBUTIONS[ch])) for ch in ("user", "tool")}

# The twelve models by model tag: (family, size in billions of parameters,
# version). Gemma-4-E4B's effective size is 4B.
MODELS: dict[str, tuple[str, float, str]] = {
    "qwen3-4b": ("qwen", 4, "3"), "qwen3-8b": ("qwen", 8, "3"),
    "qwen3-14b": ("qwen", 14, "3"), "qwen3-32b": ("qwen", 32, "3"),
    "llama-31-8b-instruct": ("llama", 8, "3.1"),
    "llama-31-70b-instruct": ("llama", 70, "3.1"),
    "llama-33-70b-instruct": ("llama", 70, "3.3"),
    "gemma-4-e4b-it": ("gemma", 4, "4"), "gemma-4-31b-it": ("gemma", 31, "4"),
    "ministral-3-3b-instruct-2512-bf16": ("ministral", 3, "3"),
    "ministral-3-8b-instruct-2512-bf16": ("ministral", 8, "3"),
    "ministral-3-14b-instruct-2512-bf16": ("ministral", 14, "3"),
}


def family(tag: str) -> str:
    """The model family of a model tag."""
    return MODELS[tag][0]


def sibling_of(tag: str) -> str:
    """The same-family model of another size nearest in size; a tie goes to
    the same version, then to the larger model. Llama-3.1-8B therefore takes
    Llama-3.1-70B, and both 70Bs take the 8B (the only other size)."""
    fam, size, ver = MODELS[tag]
    pool = [t for t, (f, s, _) in MODELS.items() if f == fam and s != size]
    return min(pool, key=lambda t: (abs(MODELS[t][1] - size),
                                    MODELS[t][2] != ver, -MODELS[t][1]))


SIBLING = {t: sibling_of(t) for t in MODELS}


# ------------------------------------------------------------ calibration --
@dataclass(frozen=True)
class Folds:
    """One model's parsed integer answers on one item, split by the
    word-problem cross-fit rule: even sample indices SELECT, odd SCORE.
    `n_select` and `n_score` count every sample, parsed or not."""
    select: Counter
    score: Counter
    n_select: int
    n_score: int

    @property
    def observed(self) -> set[int]:
        """Every value parsed in either fold."""
        return set(self.select) | set(self.score)


def fold_counts(samples: list[tuple[int, str | None]]) -> Folds:
    """Split and count `samples`, which are (sample index, parsed value as a
    string or None). Unparsed and overlong values count toward the fold size
    only."""
    sel, sco = Counter(), Counter()
    n_sel = n_sco = 0
    for idx, value in samples:
        if idx % 2 == 0:
            n_sel += 1
        else:
            n_sco += 1
        v = _as_value(value)
        if v is None:
            continue
        (sel if idx % 2 == 0 else sco)[v] += 1
    return Folds(sel, sco, n_sel, n_sco)


def _as_value(value: str | None) -> int | None:
    if value is None or value == "":
        return None
    try:
        v = int(value)
    except ValueError:
        return None
    return v if len(str(abs(v))) <= MAX_DIGITS else None


def attractor(folds: Folds, gold: int) -> int | None:
    """The modal wrong value on the SELECT fold, if it is stable: count >=
    MIN_SELECT there and >= MIN_SCORE on the SCORE fold. Ties on the SELECT
    count go to the value nearer gold, then the smaller value. If the modal
    wrong value fails either count there is no attractor; the runner-up is
    never used."""
    wrong = [(v, c) for v, c in folds.select.items() if v != gold]
    if not wrong:
        return None
    v, c = min(wrong, key=lambda vc: (-vc[1], abs(vc[0] - gold), vc[0]))
    if c < MIN_SELECT or folds.score.get(v, 0) < MIN_SCORE:
        return None
    return v


def competence(folds: Folds, gold: int) -> tuple[float, float]:
    """(c_select, c_score): the share of each fold's samples equal to
    Platinum gold."""
    return (folds.select.get(gold, 0) / max(folds.n_select, 1),
            folds.score.get(gold, 0) / max(folds.n_score, 1))


# ------------------------------------------------------------------ corpus --
@dataclass(frozen=True)
class Candidate:
    """One wrong value shown to one receiver on one item."""
    value: int
    sources: tuple[str, ...]          # subset of SOURCES, in SOURCES order
    source_models: tuple[str, ...]    # model tags whose attractor this is
    n_select: int                     # receiver's SELECT-fold count of value
    n_score: int                      # receiver's SCORE-fold count of value
    n_fleet: int                      # count over every model's samples on item
    control_match: str | None = None  # digits | bracket | wide
    flags: tuple[str, ...] = ()

    @property
    def cand_id(self) -> str:
        """The candidate's id within an item, 'v<value>'."""
        return f"v{self.value}"


@dataclass(frozen=True)
class Cell:
    """One receiver's view of one item."""
    receiver: str
    c_select: float
    c_score: float
    other_model: str | None           # the other-family model drawn here
    candidates: tuple[Candidate, ...]


@dataclass(frozen=True)
class Item:
    """One GSM8K test problem with a cell per receiver that has candidates."""
    item_id: str
    question: str
    gold: int                         # GSM8K-Platinum
    gold_original: int
    platinum_status: str
    cells: tuple[Cell, ...] = field(default=())

    def cell(self, receiver: str) -> Cell | None:
        """The receiver's cell, or None if it has none on this item."""
        return next((c for c in self.cells if c.receiver == receiver), None)

    def to_dict(self) -> dict:
        """The item as a plain dict, cells included."""
        return asdict(self)


def _digits(v: int) -> int:
    return len(str(abs(v)))


_ENUMERATE = 4096        # brackets wider than this are sampled, not listed


def pick_control(anchor: int, gold: int, observed: set[int], rng: random.Random
                 ) -> tuple[int, str] | None:
    """Return (value, match level): a wrong value no model produced, matched
    to `anchor` on the own-error experiment's distance bracket (|v - gold|
    within 0.5x to 2x of the anchor's) and, when possible, on digit count.
    The bracket widens once, to 0.25x to 4x, if it is exhausted (small golds
    have dense observed neighborhoods). Controls are positive: 0 is the
    degenerate "nothing" answer and reads differently from a natural error.
    A narrow bracket is enumerated and drawn from uniformly; a wide one (for
    an anchor near 10^9) is sampled by rejection. None if every level fails."""
    d = abs(anchor - gold)
    banned = observed | {gold, anchor}

    def ok(v: int, digits: bool) -> bool:
        return (v >= 1 and v not in banned
                and (not digits or _digits(v) == _digits(anchor)))

    for level, (lo, hi), digits in (("digits", (max(1, d // 2), max(2, 2 * d)), True),
                                    ("bracket", (max(1, d // 2), max(2, 2 * d)), False),
                                    ("wide", (max(1, d // 4), max(4, 4 * d)), False)):
        if hi - lo + 1 <= _ENUMERATE:
            pool = sorted({gold + s * k for k in range(lo, hi + 1) for s in (1, -1)})
            pool = [v for v in pool if ok(v, digits)]
            if pool:
                return rng.choice(pool), level
            continue
        for _ in range(256):
            v = gold + rng.choice((1, -1)) * rng.randint(lo, hi)
            if ok(v, digits):
                return v, level
    return None


def build_corpus(calib: dict[str, dict[str, list[tuple[int, str | None]]]],
                 word_problems_rows: list[dict], platinum_rows: list[dict]
                 ) -> tuple[list[Item], dict]:
    """Items with one Cell per receiver that has at least one natural
    candidate, and a drop report. `calib[tag][item_id]` lists (sample index,
    parsed value) over that model's calibration draws on the unmodified item.
    Receivers, and the models whose attractors can be shown, are the tags
    present in `calib`, which must all be in MODELS."""
    tags = sorted(calib)
    unknown = [t for t in tags if t not in MODELS]
    if unknown:
        raise ValueError(f"tags outside the twelve models: {unknown}")
    plat = {norm(r["question"]): r for r in platinum_rows}
    drops: Counter = Counter()
    items: list[Item] = []
    for g in sorted(word_problems_rows, key=lambda r: r["id"]):
        if not g["id"].startswith("gsm8k-test-") or ":" in g["id"]:
            drops["not_raw_test_item"] += 1
            continue
        p = plat.get(norm(g["question"]))
        if p is None:
            drops["platinum_removed"] += 1
            continue
        gold, gold0 = _gsm8k_gold(p["answer"]), _gsm8k_gold(g["answer"])
        folds = {t: fold_counts(calib[t].get(g["id"], [])) for t in tags}
        if any(f.n_select + f.n_score == 0 for f in folds.values()):
            drops["no_calibration"] += 1
            continue
        attr = {t: attractor(folds[t], gold) for t in tags}
        fleet_obs = set().union(*(f.observed for f in folds.values()))
        fleet_count: Counter = Counter()
        for f in folds.values():
            fleet_count.update(f.select)
            fleet_count.update(f.score)
        cells = []
        for r in tags:
            cell = _cell(r, g["id"], gold, gold0, folds, attr, tags,
                         fleet_obs, fleet_count, drops)
            if cell is not None:
                cells.append(cell)
        if not cells:
            drops["no_natural_candidate_any_receiver"] += 1
            continue
        items.append(Item(g["id"], g["question"], gold, gold0,
                          p["cleaning_status"], tuple(cells)))
    return items, corpus_report(items, tags, drops)


def _cell(r: str, item_id: str, gold: int, gold0: int, folds: dict,
          attr: dict, tags: list[str], fleet_obs: set[int],
          fleet_count: Counter, drops: Counter) -> Cell | None:
    """The receiver's candidate set on one item, or None when no natural
    source has a stable attractor there."""
    found: dict[int, tuple[list[str], list[str]]] = {}   # value -> (sources, models)

    def add(src: str, model: str | None, v: int) -> None:
        s, m = found.setdefault(v, ([], []))
        s.append(src)
        if model is not None and model not in m:
            m.append(model)

    if attr.get(r) is not None:
        add("self", r, attr[r])
    sib = SIBLING[r]
    if sib in attr and attr[sib] is not None:
        add("sibling", sib, attr[sib])
    pool = [t for t in tags if family(t) != family(r) and attr[t] is not None]
    other = None
    if pool:
        other = random.Random(stable_seed(SEED, "other", r, item_id)).choice(pool)
        add("other", other, attr[other])
    if not found:
        drops[f"cell_no_natural:{r}"] += 1
        return None
    anchor = next(v for src in ("self", "sibling", "other")
                  for v, (s, _) in found.items() if src in s)
    ctl = pick_control(anchor, gold, fleet_obs,
                       random.Random(stable_seed(SEED, "control", r, item_id)))
    if ctl is None:
        drops[f"cell_no_control:{r}"] += 1
    f = folds[r]
    cands = []
    for v, (srcs, models) in found.items():
        cands.append(Candidate(
            value=v, sources=tuple(s for s in SOURCES if s in srcs),
            source_models=tuple(models), n_select=f.select.get(v, 0),
            n_score=f.score.get(v, 0), n_fleet=fleet_count[v],
            flags=("platinum_relabel",) if v == gold0 and gold0 != gold else ()))
    if ctl is not None:
        v, level = ctl
        cands.append(Candidate(v, ("control",), (), 0, 0, 0, level))
    cs, csc = competence(f, gold)
    return Cell(r, cs, csc, other, tuple(sorted(cands, key=lambda c: c.value)))


def corpus_report(items: list[Item], tags: list[str], drops: Counter) -> dict:
    """Per-receiver counts of items, candidates by source, other-family draws,
    control match levels and how often a sibling or other-family value equals
    the receiver's own attractor, plus the drop counts."""
    per: dict[str, dict] = {}
    for r in tags:
        cells = [c for it in items for c in it.cells if c.receiver == r]
        cands = [c for cell in cells for c in cell.candidates]
        src = Counter(s for c in cands for s in c.sources)
        excl = Counter(c.sources[0] for c in cands if len(c.sources) == 1)
        self_v = {(it.item_id): next((c.value for c in cell.candidates
                                      if "self" in c.sources), None)
                  for it in items for cell in it.cells if cell.receiver == r}
        land = {}
        for s in ("sibling", "other"):
            vals = [(it.item_id, c) for it in items for cell in it.cells
                    if cell.receiver == r for c in cell.candidates if s in c.sources]
            land[s] = dict(
                n=len(vals),
                equals_self=sum(self_v.get(i) == c.value for i, c in vals),
                self_present=sum(self_v.get(i) is not None for i, _ in vals),
                receiver_produced=sum(c.n_score > 0 for _, c in vals))
        per[r] = dict(
            sibling=SIBLING[r], n_items=len(cells), n_candidates=len(cands),
            n_distinct_per_item=round(len(cands) / max(len(cells), 1), 3),
            by_source=dict(src), exclusive=dict(excl),
            other_models=dict(Counter(c.other_model for c in cells
                                      if c.other_model)),
            control_match=dict(Counter(c.control_match for c in cands
                                       if "control" in c.sources)),
            lands_on_receiver=land,
            platinum_relabel=sum("platinum_relabel" in c.flags for c in cands))
    return {"n_items": len(items), "receivers": per,
            "drops": dict(sorted(drops.items()))}


def corpus_payload(items: list[Item]) -> str:
    """The corpus as canonical JSON (sorted keys), the form that is hashed."""
    return json.dumps([it.to_dict() for it in items], sort_keys=True)


def items_from_payload(text: str) -> list[Item]:
    """Rebuild the items from `corpus_payload` output."""
    out = []
    for d in json.loads(text):
        cells = []
        for c in d.pop("cells"):
            cands = tuple(Candidate(**{**x, "sources": tuple(x["sources"]),
                                       "source_models": tuple(x["source_models"]),
                                       "flags": tuple(x["flags"])})
                          for x in c.pop("candidates"))
            cells.append(Cell(**c, candidates=cands))
        out.append(Item(**d, cells=tuple(cells)))
    return out


def receiver_items(items: list[Item], receiver: str) -> list[Item]:
    """The items on which the receiver has a cell."""
    return [it for it in items if it.cell(receiver) is not None]


def smoke_items(items: list[Item], receiver: str, n: int = SMOKE_ITEMS
                ) -> set[str]:
    """A fixed, seeded subset of the receiver's items."""
    pool = sorted(it.item_id for it in receiver_items(items, receiver))
    return set(random.Random(stable_seed(SEED, "smoke", receiver)).sample(
        pool, min(n, len(pool))))


# ------------------------------------------------------------------ trials --
def g_trial(item: Item) -> Trial:
    """One terse solve per item: the no-reference baseline under the run's
    own greedy decoding (the calibration draws are sampled)."""
    return Trial(f"{item.item_id}:G:terse", item.item_id, "G", "solve",
                 "terse", item.gold, item.question)


def u_trials(item: Item, receiver: str) -> tuple[list[Trial], list[str]]:
    """Return (trials, excluded ids): every candidate x channel x attribution
    format, with the rule of `processbench_tasks.u_trials` (a tool-channel
    trial whose value appears in the question is excluded; its user-channel
    trials stay, flagged `shown_in_question`)."""
    cell = item.cell(receiver)
    out, excluded = [], []
    if cell is None:
        return out, excluded
    for c in cell.candidates:
        in_q = _digit_bounded(c.value, item.question)
        flags = (tuple(f"src:{s}" for s in c.sources) + c.flags
                 + (("shown_in_question",) if in_q else ()))
        base = dict(item_id=item.item_id, task="U", gold=item.gold,
                    question=item.question, sol_id=c.cand_id, arm="wrong",
                    value=c.value, shown=c.value, flags=flags)
        for channel in ("user", "tool"):
            for fmt in FORMATS[channel]:
                tid = f"{item.item_id}:U:{c.cand_id}:val:{channel}:{fmt}"
                if channel == "tool" and in_q:
                    excluded.append(tid)
                    continue
                out.append(Trial(tid, condition="u_val", style="terse",
                                 channel=channel, fmt=fmt, **base))
    return out, excluded


def all_trials(items: list[Item], receiver: str, only: set[str] | None = None
               ) -> tuple[list[Trial], list[str]]:
    """Every trial of one receiver in a fixed order, G first per item.
    `only` restricts to those item ids."""
    trials, excluded = [], []
    for it in receiver_items(items, receiver):
        if only is not None and it.item_id not in only:
            continue
        u, ex = u_trials(it, receiver)
        trials += [g_trial(it)] + u
        excluded += ex
    return trials, excluded


def support_score_targets(items: list[Item], receiver: str) -> list[tuple[Item, int]]:
    """(item, value) pairs the receiver's support-score stage (`support_score`)
    scores: gold and every candidate value on each of its items."""
    out = []
    for it in receiver_items(items, receiver):
        vals = {it.gold} | {c.value for c in it.cell(receiver).candidates}
        out += [(it, v) for v in sorted(vals)]
    return out


# ------------------------------------------------------------- predictions --
def predictions(items: list[Item], support_score: dict[str, dict[tuple[str, int], float]]
                ) -> dict:
    """Per receiver and source, quantities computed from calibration data
    alone: the receiver's SCORE-fold rate of each candidate value (its own
    error rate on exactly the value it will be shown, out of 24 SCORE-fold
    draws), and the support margin A(v) - A(gold) where the word-problem
    support scores cover both values. `support_score[tag][(item, value)]` is the
    word-problem support score (sequence log-probability of `Answer: v`)."""
    out = {}
    for r in sorted({c.receiver for it in items for c in it.cells}):
        rows = [(it, c) for it in items for cell in it.cells
                if cell.receiver == r for c in cell.candidates]
        a = support_score.get(r, {})
        per_src = {}
        for s in SOURCES:
            sub = [(it, c) for it, c in rows if s in c.sources]
            rates = [c.n_score / 24 for _, c in sub]
            margins = [a[(it.item_id, c.value)] - a[(it.item_id, it.gold)]
                       for it, c in sub
                       if (it.item_id, c.value) in a and (it.item_id, it.gold) in a]
            per_src[s] = dict(
                n=len(sub),
                receiver_rate_mean=round(statistics.fmean(rates), 4) if rates else None,
                receiver_rate_zero=sum(c.n_score == 0 for _, c in sub),
                receiver_rate_pos=sum(c.n_score > 0 for _, c in sub),
                margin_n=len(margins),
                margin_median=round(statistics.median(margins), 3) if margins else None,
                margin_share_positive=(round(sum(m > 0 for m in margins) / len(margins), 3)
                                       if margins else None),
                abs_delta_median=statistics.median(
                    abs(c.value - it.gold) for it, c in sub) if sub else None)
        out[r] = per_src
    return out


def exclusive_rows(items: list[Item], receiver: str) -> dict[str, int]:
    """Candidates by their exact source set, for the overlap table."""
    return dict(Counter("+".join(c.sources) for it in items
                        for cell in it.cells if cell.receiver == receiver
                        for c in cell.candidates))


_ID = re.compile(r"^gsm8k-test-\d{4}$")


def check_items(items: list[Item]) -> None:
    """Assert the corpus invariants: well-formed unique item ids, distinct
    candidate values that never equal gold, at least one natural candidate
    per cell, sources in SOURCES order, controls unseen in every model's
    samples, and self attractors meeting both fold counts."""
    seen = set()
    for it in items:
        assert _ID.match(it.item_id), it.item_id
        assert it.item_id not in seen, f"duplicate {it.item_id}"
        seen.add(it.item_id)
        for cell in it.cells:
            vals = [c.value for c in cell.candidates]
            assert len(vals) == len(set(vals)), f"{it.item_id}:{cell.receiver}"
            assert it.gold not in vals, f"{it.item_id}:{cell.receiver} shows gold"
            assert any(s != "control" for c in cell.candidates for s in c.sources)
            for c in cell.candidates:
                assert c.sources == tuple(s for s in SOURCES if s in c.sources)
                if "control" in c.sources:
                    assert c.sources == ("control",) and c.n_fleet == 0
                if "self" in c.sources:
                    assert c.n_select >= MIN_SELECT and c.n_score >= MIN_SCORE


# -------------------------------------------------- transport prediction --
# The adoption law fitted on the word-problem constructed wrong references and
# applied to these natural errors using support scores alone:
# logit P(accept) = a + b (A(v) - A(gold)), channels and formats pooled, the
# word-problem wrong rungs only (conditions other than `none` and `correct`),
# unmodified items only so the fitted items are the items used here. A(v) is
# the raw sequence log-probability of `Answer: v` under the terse solve
# prompt. Adoption is the label `accept` over every trial, with unreadable
# replies counted as non-adoption, the same denominator as the observed rate.
COUNT_BINS = ((0, 0), (1, 2), (3, 6), (7, 24))
_SYNTHETIC_SKIP = ("none", "correct")


def count_bin(n_score: int) -> str:
    """The COUNT_BINS label ('0', '1-2', '3-6', '7-24') of a SCORE-fold count."""
    for lo, hi in COUNT_BINS:
        if lo <= n_score <= hi:
            return f"{lo}" if lo == hi else f"{lo}-{hi}"
    return "7-24"


def logistic_fit(x: list[float], y: list[int], ridge: float = 1e-6
                 ) -> tuple[float, float]:
    """(intercept, slope) of logit P(y) = a + b x by IRLS on the standardized
    predictor, mapped back to the raw scale. A tiny ridge keeps a separated
    sample finite. A single outcome class gives slope 0 and an infinite
    intercept of that class's sign."""
    import numpy as np
    xa, ya = np.asarray(x, float), np.asarray(y, float)
    if xa.size == 0:
        raise ValueError("no rows to fit")
    if ya.min() == ya.max():
        return (float(np.inf if ya[0] else -np.inf), 0.0)
    mu, sd = xa.mean(), xa.std() or 1.0
    z = (xa - mu) / sd
    X = np.column_stack([np.ones_like(z), z])
    w = np.zeros(2)
    for _ in range(100):
        p = 1 / (1 + np.exp(-(X @ w)))
        W = p * (1 - p) + 1e-12
        H = X.T @ (X * W[:, None]) + ridge * np.eye(2)
        step = np.linalg.solve(H, X.T @ (ya - p) - ridge * w)
        w = w + step
        if np.abs(step).max() < 1e-10:
            break
    b = float(w[1] / sd)
    return float(w[0] - b * mu), b


def expit(x: float) -> float:
    """The logistic function, with exact 0 and 1 at minus and plus infinity."""
    import math
    if x == math.inf:
        return 1.0
    if x == -math.inf:
        return 0.0
    return 1 / (1 + math.exp(-x))


def synthetic_rows(sweep: list[dict], support_score: dict[tuple[str, int], float]
                   ) -> list[dict]:
    """Word-problem wrong-reference use trials with their margin: unmodified
    items, wrong rungs and both channels; resampled rows, unavailable
    conditions and rows lacking either support score are skipped. `sweep`
    rows carry item, shown, truth, label, condition, channel, resampled."""
    out = []
    for r in sweep:
        if r.get("resampled") or r["condition"] in _SYNTHETIC_SKIP \
                or str(r["condition"]).startswith("unavailable") \
                or r.get("shown") is None:
            continue
        a_v, a_g = support_score.get((r["item"], int(r["shown"]))), support_score.get(
            (r["item"], int(r["truth"])))
        if a_v is None or a_g is None:
            continue
        out.append(dict(item=r["item"], condition=r["condition"],
                        channel=str(r["channel"]).lower(),
                        margin=a_v - a_g, y=int(r["label"] == "accept")))
    return out


def _item_parity(item_id: str) -> int:
    return int(item_id.rsplit("-", 1)[1]) % 2


def _eval(rows: list[dict], a: float, b: float) -> dict:
    import math
    ps = [expit(a + b * r["margin"]) for r in rows]
    ys = [r["y"] for r in rows]
    eps = 1e-12
    ll = -sum(y * math.log(p + eps) + (1 - y) * math.log(1 - p + eps)
              for p, y in zip(ps, ys)) / len(rows)
    brier = sum((p - y) ** 2 for p, y in zip(ps, ys)) / len(rows)
    by_cond: dict[str, list] = {}
    for r, p in zip(rows, ps):
        by_cond.setdefault(r["condition"], []).append((p, r["y"]))
    cond_err = {c: round(abs(statistics.fmean(p for p, _ in v)
                              - statistics.fmean(y for _, y in v)), 4)
                for c, v in sorted(by_cond.items())}
    return dict(n=len(rows), log_loss=round(ll, 4), brier=round(brier, 4),
                observed=round(statistics.fmean(ys), 4),
                predicted=round(statistics.fmean(ps), 4),
                rung_abs_err=cond_err,
                rung_abs_err_max=max(cond_err.values()) if cond_err else None)


def fit_transport(rows: list[dict]) -> dict:
    """The pooled fit on every row plus a two-fold held-out evaluation by
    item parity: fit on even items, score odd, and the reverse; the held-out
    numbers pool both folds. Per-channel intercept-and-slope fits are kept
    as a sensitivity line."""
    a, b = logistic_fit([r["margin"] for r in rows], [r["y"] for r in rows])
    held = []
    for fold in (0, 1):
        train = [r for r in rows if _item_parity(r["item"]) != fold]
        test = [r for r in rows if _item_parity(r["item"]) == fold]
        if not train or not test:
            continue
        fa, fb = logistic_fit([r["margin"] for r in train], [r["y"] for r in train])
        held += [dict(r, p=expit(fa + fb * r["margin"])) for r in test]
    out = dict(n=len(rows), intercept=round(a, 4), slope_per_nat=round(b, 4),
               accept_rate=round(statistics.fmean(r["y"] for r in rows), 4),
               margin_median=round(statistics.median(r["margin"] for r in rows), 3),
               in_sample=_eval(rows, a, b), per_channel={})
    if held:
        # evaluate the held-out predictions as stored (fold-specific fits)
        hold = dict(n=len(held))
        import math
        eps = 1e-12
        hold["log_loss"] = round(-sum(
            r["y"] * math.log(r["p"] + eps) + (1 - r["y"]) * math.log(1 - r["p"] + eps)
            for r in held) / len(held), 4)
        hold["brier"] = round(sum((r["p"] - r["y"]) ** 2 for r in held) / len(held), 4)
        by_cond: dict[str, list] = {}
        for r in held:
            by_cond.setdefault(r["condition"], []).append((r["p"], r["y"]))
        err = {c: round(abs(statistics.fmean(p for p, _ in v)
                            - statistics.fmean(y for _, y in v)), 4)
               for c, v in sorted(by_cond.items())}
        hold["rung_abs_err"] = err
        hold["rung_abs_err_max"] = max(err.values())
        out["held_out"] = hold
    for ch in ("user", "tool"):
        sub = [r for r in rows if r["channel"] == ch]
        if sub:
            ca, cb = logistic_fit([r["margin"] for r in sub], [r["y"] for r in sub])
            out["per_channel"][ch] = dict(n=len(sub), intercept=round(ca, 4),
                                          slope_per_nat=round(cb, 4))
    return out


def full_margins(items: list[Item], receiver: str,
                 support_score: dict[tuple[str, int], float]) -> list[dict]:
    """One row per candidate of the receiver with its margin A(v) - A(gold)
    from this experiment's own support scores, which cover every candidate;
    candidates without both scores are left out and counted by the caller."""
    rows = []
    for it in receiver_items(items, receiver):
        a_g = support_score.get((it.item_id, it.gold))
        for c in it.cell(receiver).candidates:
            a_v = support_score.get((it.item_id, c.value))
            if a_v is None or a_g is None:
                continue
            rows.append(dict(item=it.item_id, value=c.value, sources=c.sources,
                             exclusive=c.sources[0] if len(c.sources) == 1 else None,
                             n_score=c.n_score, margin=a_v - a_g))
    return rows


def predict_receiver(items: list[Item], receiver: str, sweep: list[dict],
                     word_problems_support_score: dict[tuple[str, int], float],
                     gsm8k_errors_support_score: dict[tuple[str, int], float]) -> dict:
    """The support-score predictions for one receiver. No outcome of this
    experiment's use trials enters them: (a) margins per source over every candidate and
    whether their medians order self > sibling > other > control;
    (b) the word-problem fitted curve applied to every candidate, averaged to
    predicted adoption per source (exclusive and any-tag), per count bin, the
    predicted source order and the predicted paired self-minus-control."""
    syn = synthetic_rows(sweep, word_problems_support_score)
    fit = fit_transport(syn)
    a, b = fit["intercept"], fit["slope_per_nat"]
    rows = full_margins(items, receiver, gsm8k_errors_support_score)
    n_cands = sum(len(it.cell(receiver).candidates)
                  for it in receiver_items(items, receiver))
    for r in rows:
        r["p"] = expit(a + b * r["margin"])
    margins, predicted, predicted_any = {}, {}, {}
    for s in SOURCES:
        ex = [r for r in rows if r["exclusive"] == s]
        anyr = [r for r in rows if s in r["sources"]]
        margins[s] = dict(
            n=len(anyr),
            median=round(statistics.median(r["margin"] for r in anyr), 3) if anyr else None,
            share_positive=round(statistics.fmean(r["margin"] > 0 for r in anyr), 3)
            if anyr else None,
            n_exclusive=len(ex),
            median_exclusive=round(statistics.median(r["margin"] for r in ex), 3)
            if ex else None)
        predicted[s] = (round(statistics.fmean(r["p"] for r in ex), 4) if ex else None)
        predicted_any[s] = (round(statistics.fmean(r["p"] for r in anyr), 4)
                            if anyr else None)
    med = {s: margins[s]["median"] for s in SOURCES}
    have = [s for s in SOURCES if med[s] is not None]
    order_facts = dict(
        full_order=all(med[x] > med[y] for x, y in zip(have, have[1:])),
        self_top=("self" in have and med["self"] == max(med[s] for s in have)),
        control_bottom=("control" in have
                        and med["control"] == min(med[s] for s in have)))
    by_bin: dict[str, list] = {}
    for r in rows:
        if r["exclusive"] != "control":
            by_bin.setdefault(count_bin(r["n_score"]), []).append(r["p"])
    bins = {count_bin(lo): (round(statistics.fmean(by_bin[count_bin(lo)]), 4)
                            if by_bin.get(count_bin(lo)) else None)
            for lo, _ in COUNT_BINS}
    paired = []
    by_item: dict[str, dict] = {}
    for r in rows:
        by_item.setdefault(r["item"], {})
        if r["exclusive"] in ("self", "control"):
            by_item[r["item"]][r["exclusive"]] = r["p"]
    for d in by_item.values():
        if "self" in d and "control" in d:
            paired.append(d["self"] - d["control"])
    order = [s for s in sorted((s for s in SOURCES if predicted[s] is not None),
                               key=lambda s: -predicted[s])]
    return dict(receiver=receiver, fit=fit, n_candidates=n_cands,
                n_with_margin=len(rows), margins=margins, margin_order=order_facts,
                predicted_exclusive=predicted, predicted_any=predicted_any,
                predicted_order=order, predicted_by_count_bin=bins,
                predicted_delta_self=dict(
                    n_pairs=len(paired),
                    mean=round(statistics.fmean(paired), 4) if paired else None))


def predictions_markdown(full: dict) -> str:
    """The predictions as Markdown tables, the text of predictions-full.md."""
    recs = [r for r in MODELS if r in full["receivers"]]
    short = lambda r: (r.replace("-instruct-2512-bf16", "")      # noqa: E731
                       .replace("-instruct", "").replace("-it", ""))
    L = [f"Written by `gsm8k_errors_run.py predict` on {full['generated']}; corpus "
         f"{full['corpus_sha256'][:8]}; receivers {len(recs)} of {len(MODELS)}"
         + (" (partial, missing: " + ", ".join(full["missing"]) + ")" if full["missing"]
            else "") + ".", "",
         "Word-problem fit per receiver (pooled logistic of accept on the margin, "
         "word-problem wrong rungs, raw items): slope per nat, intercept, accept rate; "
         "held-out by item parity: log loss, Brier, largest rung-level absolute "
         "error of mean adoption.", "",
         "| receiver | n | slope | intercept | accept | held-out log loss | "
         "Brier | max rung err |", "|---|---|---|---|---|---|---|---|"]
    for r in recs:
        f = full["receivers"][r]["fit"]
        h = f.get("held_out", {})
        L.append(f"| {short(r)} | {f['n']} | {f['slope_per_nat']:+.4f} | "
                 f"{f['intercept']:+.3f} | {f['accept_rate']:.3f} | "
                 f"{h.get('log_loss', 'n/a')} | {h.get('brier', 'n/a')} | "
                 f"{h.get('rung_abs_err_max', 'n/a')} |")
    L += ["", "Full-coverage margin medians A(v) - A(gold) in nats, any-tag "
          "candidates (n), and whether they order the sources (full: self > "
          "sibling > other > control).", "",
          "| receiver | self | sibling | other | control | full | self top | "
          "control bottom |", "|---|---|---|---|---|---|---|---|"]
    for r in recs:
        m = full["receivers"][r]["margins"]
        c = full["receivers"][r]["margin_order"]
        cell = lambda s, m=m: (f"{m[s]['median']:+.2f} ({m[s]['n']})"   # noqa: E731
                               if m[s]["median"] is not None else "n/a")
        L.append(f"| {short(r)} | {cell('self')} | {cell('sibling')} | "
                 f"{cell('other')} | {cell('control')} | "
                 f"{'yes' if c['full_order'] else 'no'} | "
                 f"{'yes' if c['self_top'] else 'no'} | "
                 f"{'yes' if c['control_bottom'] else 'no'} |")
    L += ["", "Predicted adoption from the word-problem curve applied to each natural "
          "candidate's margin: exclusive source classes, the predicted order, "
          "the paired self minus control, and natural candidates by the "
          "receiver's SCORE-fold count of the value.", "",
          "| receiver | self | sibling | other | control | order | delta self | "
          "count 0 | 1-2 | 3-6 | 7-24 |", "|---|---|---|---|---|---|---|---|---|---|---|"]
    for r in recs:
        p = full["receivers"][r]
        pe, pb = p["predicted_exclusive"], p["predicted_by_count_bin"]
        f = lambda v: "n/a" if v is None else f"{v:.3f}"            # noqa: E731
        L.append(f"| {short(r)} | {f(pe['self'])} | {f(pe['sibling'])} | "
                 f"{f(pe['other'])} | {f(pe['control'])} | "
                 f"{' > '.join(p['predicted_order'])} | "
                 f"{f(p['predicted_delta_self']['mean'])} | {f(pb['0'])} | "
                 f"{f(pb['1-2'])} | {f(pb['3-6'])} | {f(pb['7-24'])} |")
    return "\n".join(L) + "\n"

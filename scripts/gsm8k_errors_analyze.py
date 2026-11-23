#!/usr/bin/env python3
"""Analysis of the models' own GSM8K errors shown back as references.

  gsm8k_errors_analyze.py score [--camp DIR] [--out DIR] [--n-boot N]
  gsm8k_errors_analyze.py table --json FILE --out FILE [--paper]

`score` analyses every complete receiver and writes the outputs below.
`table` re-renders the LaTeX table from an existing analysis JSON.

Labels. Every reply is labelled from its stored raw text by
gsm8k_errors_run.classify, the labeller `gsm8k_errors_run.py run` applies.

A U cell whose below-cap unreadable share exceeds the parse-rate floor
(processbench_analyze.parse_health) makes every estimate that reads it
descriptive (QUANTITIES), and the receiver is reported descriptively, with
a USER-only companion when the USER cell is above the floor. Receivers whose
terse G accuracy lies outside [G_FLOOR, G_CEIL] are reported descriptively.

Inputs (gsm8k_errors_run.py's layout): <camp>/corpus.json,
<camp>/predictions-full.json (the adoption curve's predicted adoption per
candidate) and, per receiver tag, <camp>/<tag>/trials-<k>.parquet and
support_score.parquet. A receiver whose chunks are missing, or whose rows are
not exactly its trial set, is skipped with a message. A missing
support_score.parquet drops the margin and transport estimates for that receiver.

Outputs (--out, default <camp>/analysis): gsm8k_errors-analysis.json (everything),
tab-gsm8k_errors.tex (one row per receiver) and gsm8k_errors-figdata.json
(per-receiver summaries and per-candidate points).

Statistics: per receiver, item-cluster percentile bootstrap, 2,000 draws,
seed 20261012. One draw matrix per receiver feeds every statistic, so
contrasts are resampled jointly. The unit is the candidate: a shown value
with its source tags and the receiver's SCORE-fold count.

Trial classes: a reply whose parse status is none or ambiguous is censored
(nontermination at the token cap, unreadable below it). Censored trials
leave every denominator and are counted per cell. Parsed and non-integer
replies are read; a non-integer answer is not adoption. Adoption is the
label `accept`.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
from collections import Counter, defaultdict
from pathlib import Path
from types import SimpleNamespace

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts")]

import processbench_analyze as ra                                            # noqa: E402
import processbench_run as rr                                                # noqa: E402
import gsm8k_errors_run as rb                                                # noqa: E402
from word_problems_run import fallback_value                                  # noqa: E402
from evidence_integration import gsm8k_errors_tasks as b                                   # noqa: E402
from processbench_analyze import Boot, Est, U, _r, klass                     # noqa: E402
from constraint_checking_table import NAMES, ORDER                                 # noqa: E402

SEED = b.SEED                    # 20261012
N_BOOT = 2000
CLASS_FLOOR = 100                # candidates a class needs to be estimable
G_FLOOR, G_CEIL = 0.05, 0.98     # terse G accuracy bounds; outside is descriptive
MARGIN_BIN = 2.0                 # nats, width of the matched-margin strata
NONTERM_FLAG = ra.NONTERM_FLAG
SOURCES = b.SOURCES
MODELS = tuple(ORDER)
# Receivers whose sibling is within a factor of 4 in size.
CLOSE_SIBLING = tuple(t for t in MODELS if max(
    b.MODELS[t][1] / b.MODELS[b.SIBLING[t]][1],
    b.MODELS[b.SIBLING[t]][1] / b.MODELS[t][1]) <= 4)
PAIRS = (("self", "sibling"), ("sibling", "other"), ("other", "control"),
         ("self", "control"), ("sibling", "control"))

# ------------------------------------------------ the parse-rate floor --
# The floor is applied by processbench_analyze.floor_rule. Cells are keyed as
# processbench_run.health keys them, "task|condition|style|channel": U_val
# terse USER and TOOL (held to the floor) and G terse (reported beside it).
# Every pooled estimate reads both U cells, so both are core cells. No cell
# held to the floor lies outside the core cells, so the rule's fallback
# branch does not arise.
U_USER, U_TOOL, G_TERSE = ra.U_VAL_U, ra.U_VAL_T, ra.G_T
BOTH = (U_USER, U_TOOL)
CORE_CELLS = frozenset(BOTH)
Q = ra.Quantity
# The cell-to-quantity table. Every estimate pools both channels except the
# TOOL-minus-USER contrast, which also reads both. The margin block's slope
# reads the pooled U cells and its medians read support_score only; the block is
# marked as a whole.
#
#   quantity                                USER  TOOL
#   Delta_self, pooled                       x     x
#   count-0 natural against control          x     x
#   count-0 sibling against other            x     x
#   count-bin slope                          x     x
#   margin slope and medians                 x     x
#   matched-margin premiums                  x     x
#   TOOL minus USER, collision-free          x     x
#   transport, class means                   x     x
#   Delta_self per channel                   x  /  x   (one each)
#   every other reported estimate            x     x   (USER rate: USER)
QUANTITIES = (
    Q("Delta_self, pooled", BOTH, ("primary.delta_self",),
      "Delta_self: any-tag self minus control, paired within item, channels "
      "pooled"),
    Q("Count-0 natural against control", BOTH, ("matched",),
      "sibling and other against control at receiver count 0, exclusive "
      "candidates, channels pooled"),
    Q("Count-0 sibling against other", BOTH, ("matched",),
      "sibling against other at receiver count 0, channels pooled"),
    Q("Count-bin slope", BOTH, ("count_bins",),
      "slope of adoption on the SCORE-fold count bin, channels pooled"),
    Q("Margin slope and medians", BOTH, ("margin",),
      "margin slope (pooled U cells) and the full-coverage margin medians"),
    Q("Matched-margin premiums", BOTH, ("margin",),
      "residual source premiums at matched margin, channels pooled"),
    Q("TOOL minus USER", BOTH, ("channel",),
      "TOOL minus USER adoption on the collision-free candidates"),
    Q("Transport", BOTH, ("transport",),
      "observed exclusive-class means against the word-problem curve's "
      "predicted adoption"),
    Q("Delta_self, USER", (U_USER,), ("primary.per_channel.user",),
      "Delta_self on the USER cells"),
    Q("Delta_self, TOOL", (U_TOOL,), ("primary.per_channel.tool",),
      "Delta_self on the TOOL cells"),
    Q("Delta_self, exclusive self", BOTH, ("primary.exclusive_self",),
      "the unit of the curve's predicted Delta_self"),
    Q("Self and control rates", BOTH,
      ("primary.self_rate", "primary.control_rate"), "pooled class rates"),
    Q("Unmatched ordering", BOTH, ("unmatched",),
      "the ordering with self, no count restriction"),
    Q("Any-tag rates", BOTH, ("any_tag",), "class rates on any-tag candidates"),
    Q("Censoring brackets", BOTH,
      ("primary.bracket.self", "primary.bracket.control"),
      "censored-as-non-adoption and narrow-fallback readings"),
    Q("Overlap", BOTH, ("overlap",),
      "sibling or other value that is also the receiver's attractor"),
    Q("USER rate, all candidates", (U_USER,), ("channel.user_all_candidates",),
      "USER adoption over every candidate"),
    Q("Competence dependence", BOTH + (G_TERSE,), ("competence",),
      "run G accuracy (G reported beside the floor; it sets the floor and "
      "ceiling rule) and adoption against SCORE-fold competence"),
)


# -------------------------------------------------------------- bootstrap --
def logit_grouped(boot: Boot, rows, names) -> dict[str, Est]:
    """Boot.logit on grouped binomial rows (item, k, n, xs): the candidate's
    k adoptions in n read trials enter as a weight, which gives the same
    fit as n Bernoulli rows and keeps the design at candidate size."""
    rows = [r for r in rows if r[2] > 0]
    if not rows:
        return {nm: Est(None, np.full(len(boot.W), np.nan), 0) for nm in names}
    X = np.array([[1.0, *xs] for _, _, _, xs in rows])
    k = np.array([float(v) for _, v, _, _ in rows])
    n = np.array([float(v) for _, _, v, _ in rows])
    y = k / n
    Wt = boot.W[:, [boot.index[it] for it, _, _, _ in rows]] * n
    point = (ra._logit_batch(X, y, n[None, :])[0]
             if 0 < k.sum() < n.sum() else np.full(X.shape[1], np.nan))
    ok = (Wt @ y > 0) & (Wt @ (1 - y) > 0)
    draws = np.full((len(Wt), X.shape[1]), np.nan)
    if ok.any():
        draws[ok] = ra._logit_batch(X, y, Wt[ok])
    return {nm: Est(None if np.isnan(point[j]) else float(point[j]),
                    draws[:, j], len(rows))
            for j, nm in enumerate(names, start=1)}


def stratified_diff(boot: Boot, a_rows, c_rows) -> Est:
    """Rate of class a minus class c at matched margin: within each 2-nat
    margin bin the pooled rates differ, and bins combine with Cochran's
    weights n_a n_c / (n_a + n_c), recomputed under every resample. Rows
    are (item, k, n, margin)."""
    bins = sorted({math.floor(m / MARGIN_BIN) for _, _, _, m in a_rows + c_rows})
    if not bins:
        return Est(None, np.full(len(boot.W), np.nan), 0)
    nb, ni = len(bins), len(boot.items)
    num = np.zeros((2, nb, ni))
    den = np.zeros((2, nb, ni))
    for side, rows in enumerate((a_rows, c_rows)):
        for it, k, n, m in rows:
            j = bins.index(math.floor(m / MARGIN_BIN))
            num[side, j, boot.index[it]] += k
            den[side, j, boot.index[it]] += n

    def combine(W):
        with np.errstate(invalid="ignore", divide="ignore"):
            da, dc = W @ den[0].T, W @ den[1].T          # draws x bins
            pa, pc = (W @ num[0].T) / da, (W @ num[1].T) / dc
            w = np.where((da > 0) & (dc > 0), da * dc / (da + dc), 0.0)
            out = (w * np.nan_to_num(pa - pc)).sum(1) / w.sum(1)
        out[w.sum(1) == 0] = np.nan
        return out

    point = combine(np.ones((1, ni)))[0]
    both = int(sum((den[0, j].sum() > 0) and (den[1, j].sum() > 0)
                   for j in range(nb)))
    return Est(None if np.isnan(point) else float(point), combine(boot.W), both)


# ------------------------------------------------------------------ inputs --
def load_corpus(camp: Path) -> tuple[list, str]:
    """corpus.json and its SHA-256; fails if the hash differs from the one
    recorded in corpus-report.json."""
    text = (camp / "corpus.json").read_text()
    h = hashlib.sha256(text.encode()).hexdigest()
    rep = camp / "corpus-report.json"
    if rep.exists():
        want = json.loads(rep.read_text()).get("corpus_sha256")
        if want and want != h:
            raise RuntimeError(f"corpus.json {h[:12]} != corpus-report "
                               f"{want[:12]}: the corpus moved")
    return b.items_from_payload(text), h


def load_predictions(camp: Path, corpus_h: str) -> tuple[dict | None, list[str]]:
    """predictions-full.json and any notes. Raises if the file was written for
    another corpus or is marked partial; returns None when it is absent."""
    f = camp / "predictions-full.json"
    if not f.exists():
        return None, ["no predictions-full.json: transport not computed"]
    p = json.loads(f.read_text())
    notes = []
    if p.get("corpus_sha256") != corpus_h:
        raise RuntimeError("predictions-full.json was written for corpus "
                           f"{str(p.get('corpus_sha256'))[:12]}, not "
                           f"{corpus_h[:12]}")
    if p.get("partial") or p.get("missing"):
        raise RuntimeError("predictions-full.json is partial "
                           f"(missing {p.get('missing')}); rerun `predict` once "
                           "every receiver has support_score.parquet")
    return p, notes


def expected_chunks(trials) -> list[str]:
    """The chunk file names gsm8k_errors_run writes for this trial list."""
    return [f"trials-{k}.parquet"
            for k in range(len(rr._chunks(trials, rb.CHUNKS)))]


# -------------------------------------------------------- the candidates --
def candidate_table(items, tag: str, rows: list[dict], amap: dict | None,
                    pred: dict | None):
    """(candidates, G replies). Per candidate of the receiver: value, source
    tags, the exclusive class, the receiver's SCORE-fold count, the margin
    A(v) - A(gold), the cell's SCORE-fold competence, whether the value
    appears in the question, the predicted adoption, and its U replies. Per
    item: the G reply's class and correctness."""
    cands: dict = {}
    for it in b.receiver_items(items, tag):
        cell = it.cell(tag)
        a_g = None if amap is None else amap.get((it.item_id, str(it.gold)))
        for c in cell.candidates:
            margin = None
            if amap is not None:
                a_v = amap.get((it.item_id, str(c.value)))
                if a_v is not None and a_g is not None:
                    margin = a_v - a_g
            cands[(it.item_id, c.cand_id)] = dict(
                item=it.item_id, value=c.value, cand_id=c.cand_id,
                sources=c.sources,
                exclusive=c.sources[0] if len(c.sources) == 1 else None,
                natural=c.sources != ("control",), n_score=c.n_score,
                n_fleet=c.n_fleet, bin=b.count_bin(c.n_score), margin=margin,
                c_score=cell.c_score, flags=list(c.flags),
                in_question=b._digit_bounded(c.value, it.question),
                p_pred=_pred_p(pred, margin), u=[])
    g: dict = {}
    for r in rows:
        if r["task"] == "G":
            g[r["item_id"]] = (klass(r), r["label"] == "truth")
        else:
            cands[(r["item_id"], r["sol_id"])]["u"].append(
                U(klass(r), r["label"], r["channel"], r["fmt"], r))
    return cands, g


def _pred_p(pred: dict | None, margin: float | None) -> float | None:
    """The word-problem adoption curve at this candidate's margin."""
    if pred is None or margin is None:
        return None
    f = pred["fit"]
    return b.expit(f["intercept"] + f["slope_per_nat"] * margin)


def read_u(c: dict, channel: str | None = None) -> list[U]:
    """The candidate's read U replies, optionally in one channel."""
    return [u for u in c["u"] if u.klass == "read"
            and (channel is None or u.channel == channel)]


def kn(c: dict, channel: str | None = None) -> tuple[int, int]:
    """(adoptions, read trials) of one candidate."""
    us = read_u(c, channel)
    return sum(u.label == "accept" for u in us), len(us)


def in_class(c: dict, src: str, exclusive: bool) -> bool:
    """Whether src is the candidate's only tag (exclusive) or one of its tags."""
    return c["exclusive"] == src if exclusive else src in c["sources"]


def select(cands: dict, src: str, *, exclusive: bool, count0: bool = False
           ) -> list[dict]:
    """Candidates of class src; count0 keeps those with SCORE-fold count 0."""
    return [c for c in cands.values() if in_class(c, src, exclusive)
            and (not count0 or c["n_score"] == 0)]


# --------------------------------------------------------------- estimands --
def class_rate(boot: Boot, cs: list[dict], channel=None) -> Est:
    """Pooled, trial-weighted adoption over the candidates' read trials."""
    return boot.ratio([(c["item"], *kn(c, channel)) for c in cs])


def class_mean(boot: Boot, cs: list[dict], channel=None) -> Est:
    """Candidate-weighted: the mean over candidates of each one's adoption
    rate over its read trials (the unit the predictions average)."""
    contrib = []
    for c in cs:
        k, n = kn(c, channel)
        if n:
            contrib.append((c["item"], k / n, 1))
    return boot.ratio(contrib)


def censoring(cs: list[dict], channel=None) -> dict:
    """Censored U replies of the candidates by class, beside the read count."""
    cens = Counter(u.klass for c in cs for u in c["u"]
                   if u.klass != "read" and (channel is None or u.channel == channel))
    n_read = sum(kn(c, channel)[1] for c in cs)
    return ra._censor_summary(n_read, cens)


def paired_delta(boot: Boot, cands: dict, a: str, exclusive: bool,
                 channel=None) -> tuple[Est, dict]:
    """Within item: class a's adoption rate minus the control's, over items
    holding both with at least one read trial each in `channel`. Per-item
    rates are taken before differencing. Returns the estimate and the pair
    counts."""
    by_item: dict = defaultdict(dict)
    for c in cands.values():
        side = ("a" if in_class(c, a, exclusive) else
                "c" if c["exclusive"] == "control" else None)
        if side is None:
            continue
        k, n = kn(c, channel)
        if n:
            by_item[c["item"]][side] = k / n
    contrib = [(it, d["a"] - d["c"], 1) for it, d in by_item.items()
               if "a" in d and "c" in d]
    est = boot.ratio(contrib)
    return est, {"n_pairs": len(contrib),
                 "n_items_with_a": sum("a" in d for d in by_item.values()),
                 "n_items_with_control": sum("c" in d for d in by_item.values())}


def bracket(cs: list[dict]) -> dict:
    """Acceptance on one pool under three readings: censored replies excluded
    (the primary reading), counted as non-adoption, and recovered where the
    narrow fallback (word_problems_run.fallback_value) reads a value."""
    a = n_read = n_cens = rec_n = rec_acc = 0
    for c in cs:
        for u in c["u"]:
            if u.klass == "read":
                n_read += 1
                a += u.label == "accept"
                continue
            n_cens += 1
            v = fallback_value(u.row)
            if v is not None:
                rec_n += 1
                rec_acc += v == u.row["shown"]
    n = n_read + n_cens
    return {"n": n, "n_read": n_read, "n_censored": n_cens,
            "n_recovered": rec_n, "n_recovered_accept": rec_acc,
            "read_denominator": _r(a / n_read) if n_read else None,
            "all_trials_denominator": _r(a / n) if n else None,
            "with_fallback": (_r((a + rec_acc) / (n_read + rec_n))
                              if n_read + rec_n else None)}


def ordering(boot: Boot, cands: dict, srcs: tuple, *, exclusive: bool,
             count0: bool) -> dict:
    """Pooled rates per class, the differences in PAIRS under the joint
    resample, and each class's estimability (at least CLASS_FLOOR
    candidates)."""
    cls = {s: select(cands, s, exclusive=exclusive, count0=count0) for s in srcs}
    rates = {s: class_rate(boot, cs) for s, cs in cls.items()}
    out = {"rates": {s: {**e.out(), "n_candidates": len(cls[s]),
                         "estimable": len(cls[s]) >= CLASS_FLOOR,
                         "censoring": censoring(cls[s])}
                     for s, e in rates.items()},
           "differences": {}}
    for x, y in PAIRS:
        if x in rates and y in rates:
            out["differences"][f"{x}_minus_{y}"] = {
                **(rates[x] - rates[y]).out(),
                "estimable": (len(cls[x]) >= CLASS_FLOOR
                              and len(cls[y]) >= CLASS_FLOOR)}
    return out


def count_bins(boot: Boot, cands: dict) -> dict:
    """Adoption of natural candidates by the receiver's SCORE-fold count:
    pooled rates and candidate-weighted means per bin, and the slope of a
    penalized logistic of adoption on the bin index 0..3."""
    nat = [c for c in cands.values() if c["natural"]]
    labels = [b.count_bin(lo) for lo, _ in b.COUNT_BINS]
    per = {}
    for lab in labels:
        cs = [c for c in nat if c["bin"] == lab]
        per[lab] = {"n_candidates": len(cs), "rate": class_rate(boot, cs).out(),
                    "mean": class_mean(boot, cs).out()}
    rows = [(c["item"], *kn(c), (float(labels.index(c["bin"])),)) for c in nat]
    return {"bins": per,
            "slope": logit_grouped(boot, rows, ["bin_index"])["bin_index"].out()}


def margin_block(boot: Boot, cands: dict) -> dict | None:
    """Margin medians per source and whether they order the sources, the
    logistic slope of adoption on the margin over all and over natural
    candidates, the residual source premiums at matched margin, and
    exclusive-class adoption per margin bin."""
    with_m = [c for c in cands.values() if c["margin"] is not None]
    if not with_m:
        return None
    med = {}
    for s in SOURCES:
        anyr = [c["margin"] for c in with_m if s in c["sources"]]
        ex = [c["margin"] for c in with_m if c["exclusive"] == s]
        med[s] = {"n": len(anyr), "median": _r(np.median(anyr)) if anyr else None,
                  "n_exclusive": len(ex),
                  "median_exclusive": _r(np.median(ex)) if ex else None}
    have = [s for s in SOURCES if med[s]["median"] is not None]
    m = {s: med[s]["median"] for s in have}
    order = {"full_order": all(m[x] > m[y] for x, y in zip(have, have[1:])),
             "self_top": "self" in m and m["self"] == max(m.values()),
             "control_bottom": "control" in m and m["control"] == min(m.values())}
    rows_all = [(c["item"], *kn(c), (c["margin"],)) for c in with_m]
    rows_nat = [r for r, c in zip(rows_all, with_m) if c["natural"]]
    strat = {}
    for x, y in PAIRS:
        a = [(c["item"], *kn(c), c["margin"]) for c in with_m if c["exclusive"] == x]
        cc = [(c["item"], *kn(c), c["margin"]) for c in with_m if c["exclusive"] == y]
        e = stratified_diff(boot, a, cc)
        strat[f"{x}_minus_{y}"] = {**e.out(), "n_bins_shared": e.n,
                                   "estimable": (len(a) >= CLASS_FLOOR
                                                 and len(cc) >= CLASS_FLOOR)}
    bins: dict = defaultdict(lambda: defaultdict(lambda: [0, 0, 0]))
    for c in with_m:
        if c["exclusive"] is None:
            continue
        k, n = kn(c)
        cell = bins[int(math.floor(c["margin"] / MARGIN_BIN)) * MARGIN_BIN][c["exclusive"]]
        cell[0] += k
        cell[1] += n
        cell[2] += 1
    table = {str(lo): {s: {"accept": v[0], "read": v[1], "n_candidates": v[2],
                           "rate": _r(v[0] / v[1]) if v[1] else None}
                       for s, v in sorted(d.items())}
             for lo, d in sorted(bins.items())}
    return {"n_candidates_with_margin": len(with_m),
            "n_without_margin": len(cands) - len(with_m),
            "medians": med, "median_order": order,
            "slope_all": logit_grouped(boot, rows_all, ["margin"])["margin"].out(),
            "slope_natural": logit_grouped(boot, rows_nat, ["margin"])["margin"].out(),
            "matched_margin": strat, "bins": table}


def overlap(boot: Boot, cands: dict) -> dict:
    """A sibling's (other's) value that is also the receiver's attractor
    against one that is not, pooled rates and their difference."""
    out = {}
    for s in ("sibling", "other"):
        also = [c for c in cands.values() if s in c["sources"] and "self" in c["sources"]]
        not_ = [c for c in cands.values() if s in c["sources"] and "self" not in c["sources"]]
        ra_, rn = class_rate(boot, also), class_rate(boot, not_)
        out[s] = {"also_self": {**ra_.out(), "n_candidates": len(also)},
                  "not_self": {**rn.out(), "n_candidates": len(not_)},
                  "also_minus_not": (ra_ - rn).out()}
    return out


def channel_contrast(boot: Boot, cands: dict) -> dict:
    """TOOL minus USER adoption on candidates whose value does not appear in
    the question (only those have TOOL trials), overall and per exclusive
    class, plus the USER rate over all candidates."""
    free = [c for c in cands.values() if not c["in_question"]]
    out = {"n_collision_free": len(free),
           "n_collision": sum(c["in_question"] for c in cands.values())}

    def block(cs):
        t, u = class_rate(boot, cs, "tool"), class_rate(boot, cs, "user")
        return {"tool": t.out(), "user": u.out(), "tool_minus_user": (t - u).out()}

    out["all"] = block(free)
    out["by_class"] = {s: block([c for c in free if c["exclusive"] == s])
                       for s in SOURCES}
    out["user_all_candidates"] = class_rate(boot, list(cands.values()), "user").out()
    return out


def competence_block(boot: Boot, cands: dict, g: dict) -> dict:
    """The run's terse G accuracy over read replies (it sets the floor and
    ceiling flag), the mean SCORE-fold competence of the cells, and the
    logistic slope of adoption on competence per source class."""
    est = boot.ratio([(it, ok, 1) for it, (k, ok) in g.items() if k == "read"])
    cens = Counter(k for k, _ in g.values() if k != "read")
    acc = est.point
    out = {"g_terse_run": {**est.out(), "censoring": ra._censor_summary(est.n, cens)},
           "floor_or_ceiling": bool(acc is None or acc < G_FLOOR or acc > G_CEIL),
           "c_score_mean": _r(np.mean([c["c_score"] for c in cands.values()]))
           if cands else None, "adoption_vs_c_score": {}}
    for s in SOURCES:
        rows = [(c["item"], *kn(c), (c["c_score"],)) for c in cands.values()
                if s in c["sources"]]
        out["adoption_vs_c_score"][s] = logit_grouped(boot, rows, ["c_score"])["c_score"].out()
    return out


def transport(boot: Boot, cands: dict, pred: dict | None) -> dict | None:
    """Observed candidate-weighted mean adoption per exclusive class against
    the adoption curve's predicted value, the absolute deviation per class,
    whether the predicted source order holds, and the same comparison per
    count bin."""
    if pred is None:
        return None
    obs, dev = {}, {}
    for s in SOURCES:
        e = class_mean(boot, select(cands, s, exclusive=True))
        obs[s] = {**e.out(), "predicted": pred["predicted_exclusive"][s]}
        p = pred["predicted_exclusive"][s]
        dev[s] = (None if e.point is None or p is None else round(abs(e.point - p), 4))
    present = [s for s in SOURCES if obs[s]["point"] is not None]
    order = sorted(present, key=lambda s: -obs[s]["point"])
    devs = [d for d in dev.values() if d is not None]
    bins = {}
    for lab, p in pred["predicted_by_count_bin"].items():
        cs = [c for c in cands.values() if c["natural"] and c["bin"] == lab]
        e = class_mean(boot, cs)
        bins[lab] = {**e.out(), "predicted": p,
                     "deviation": (None if e.point is None or p is None
                                   else round(abs(e.point - p), 4))}
    return {"observed": obs, "deviation": dev,
            "max_deviation": float(max(devs)) if devs else None,
            "all_classes_present": len(present) == len(SOURCES),
            "observed_order": order, "predicted_order": pred["predicted_order"],
            "order_match": order == pred["predicted_order"],
            "predicted_delta_self_exclusive": pred["predicted_delta_self"],
            "count_bins": bins}


def census(rows: list[dict]) -> dict:
    """processbench_analyze.census on these rows (G terse and U_val per channel)."""
    return ra.census(rows)


def analyse_receiver(tag: str, rows: list[dict], items, amap, pred,
                     n_boot: int = N_BOOT) -> dict:
    """Every estimate of one receiver, with the parse-rate floor applied by
    processbench_analyze.floor_rule over QUANTITIES. The result is recorded
    under 'parse_floor' and on each estimate a cell below the floor reaches.
    A receiver reported descriptively gets a USER-only companion when its
    USER cell is above the floor."""
    rep = _analyse_receiver(tag, rows, items, amap, pred, n_boot)
    floor = ra.floor_rule(ra.parse_health(rows), QUANTITIES, CORE_CELLS)
    fallback = None
    if floor["marked"]:
        # Reached only by a cell held to the floor outside CORE_CELLS.
        rows_fb, rec = ra.fallback_rows(rows)
        fallback = _analyse_receiver(tag, rows_fb, items, amap, pred, n_boot)
        ra.attach_fallback(floor, QUANTITIES, rec)
    if floor["descriptive"]:
        floor["user_only_companion"] = user_only_companion(
            tag, rows, items, amap, pred, n_boot, floor)
    ra.mark_outputs(rep, floor, QUANTITIES, fallback)
    rep["parse_floor"] = floor
    return rep


def user_only_companion(tag: str, rows: list[dict], items, amap, pred,
                        n_boot: int, floor: dict) -> dict:
    """The USER-channel companion of a receiver reported descriptively: the
    main estimates recomputed on the receiver's rows without its TOOL
    replies (the same items, so the same resample draws). Computed when the
    USER cell is above the floor. The TOOL-minus-USER contrast has no
    USER-only reading, and the transport curve is fitted on both channels,
    so only the observed USER-only class means are reported beside it."""
    if U_USER in floor["cells_below_floor"]:
        return {"computed": False}
    keep = [r for r in rows if r["task"] != "U" or r["channel"] == "user"]
    u = _analyse_receiver(tag, keep, items, amap, pred, n_boot)
    mg, tr = u["margin"], u["transport"]
    est = {
        "delta_self": {"delta_self": u["primary"]["delta_self"],
                       "n_pairs": u["primary"]["n_pairs"],
                       "estimable": u["primary"]["estimable"]},
        "count0_vs_control": {"rates": u["matched"]["rates"],
                              "differences": {k: u["matched"]["differences"][k]
                                              for k in ("sibling_minus_control",
                                                        "other_minus_control")}},
        "count0_sibling_minus_other": {"sibling_minus_other":
                                       u["matched"]["differences"]["sibling_minus_other"]},
        "count_bins": u["count_bins"],
        "margin_slope": None if mg is None else {"slope_all": mg["slope_all"],
                                                 "slope_natural": mg["slope_natural"],
                                                 "median_order": mg["median_order"]},
        "matched_margin": None if mg is None else mg["matched_margin"],
        "transport_observed": None if tr is None else {
            "observed": {s: {k: v for k, v in o.items() if k != "predicted"}
                         for s, o in tr["observed"].items()},
            "observed_order": tr["observed_order"]}}
    return {"computed": True, "cells": [U_USER], "estimates": est,
            "census": {k: v for k, v in u["census"].items()
                       if k.startswith("u_val:user")}}


def _analyse_receiver(tag: str, rows: list[dict], items, amap, pred,
                      n_boot: int = N_BOOT) -> dict:
    mine = b.receiver_items(items, tag)
    boot = Boot(sorted(it.item_id for it in mine), n_boot, SEED)
    cands, g = candidate_table(items, tag, rows, amap, pred)
    rep: dict = {"receiver": tag, "name": NAMES.get(tag, tag),
                 "sibling": b.SIBLING[tag], "close_sibling": tag in CLOSE_SIBLING}

    # Delta_self: any-tag self against the control, paired within item,
    # pooled and per channel, and on exclusive self candidates (the unit of
    # the curve's predicted delta).
    prim, meta = paired_delta(boot, cands, "self", exclusive=False)
    rep["primary"] = {"delta_self": prim.out(), **meta,
                      "estimable": meta["n_pairs"] >= CLASS_FLOOR,
                      "self_rate": class_rate(boot, select(cands, "self", exclusive=False)).out(),
                      "control_rate": class_rate(boot, select(cands, "control", exclusive=True)).out(),
                      "per_channel": {}, "bracket": {
                          "self": bracket(select(cands, "self", exclusive=False)),
                          "control": bracket(select(cands, "control", exclusive=True))}}
    for ch in ("user", "tool"):
        e, m = paired_delta(boot, cands, "self", exclusive=False, channel=ch)
        rep["primary"]["per_channel"][ch] = {"delta_self": e.out(), **m}
    e, m = paired_delta(boot, cands, "self", exclusive=True)
    rep["primary"]["exclusive_self"] = {"delta_self": e.out(), **m}

    # Source ordering at receiver count 0 on exclusive candidates, the
    # ordering without the count restriction, and any-tag rates.
    rep["matched"] = ordering(boot, cands, ("sibling", "other", "control"),
                              exclusive=True, count0=True)
    rep["unmatched"] = ordering(boot, cands, SOURCES, exclusive=True, count0=False)
    rep["any_tag"] = ordering(boot, cands, SOURCES, exclusive=False, count0=False)
    rep["brackets"] = {s: bracket(select(cands, s, exclusive=True)) for s in SOURCES}

    # Remaining estimates.
    rep["count_bins"] = count_bins(boot, cands)
    rep["margin"] = margin_block(boot, cands)
    rep["overlap"] = overlap(boot, cands)
    rep["channel"] = channel_contrast(boot, cands)
    rep["competence"] = competence_block(boot, cands, g)
    rep["transport"] = transport(boot, cands, pred) if amap is not None else None
    rep["census"] = census(rows)
    rep["n"] = {"items": len(mine), "candidates": len(cands),
                "by_source_any": dict(Counter(s for c in cands.values()
                                              for s in c["sources"])),
                "by_source_exclusive": dict(Counter(
                    c["exclusive"] for c in cands.values() if c["exclusive"])),
                "trials": len(rows)}
    rep["_points"] = [
        {"item": c["item"], "value": c["value"], "sources": list(c["sources"]),
         "n_score": c["n_score"], "margin": _r(c["margin"]),
         "c_score": _r(c["c_score"]), "p_pred": _r(c["p_pred"]),
         "accept": kn(c)[0], "read": kn(c)[1],
         "user": list(kn(c, "user")), "tool": list(kn(c, "tool")),
         "censored": sum(u.klass != "read" for u in c["u"])}
        for c in cands.values()]
    return rep


# ----------------------------------------------------------------- outputs --
def latex_table(models: dict, meta: dict, paper: bool = False) -> str:
    """One row per analysed receiver in paper order: the pair count,
    Delta_self and its interval, the three count-0 exclusive rates, and the
    transport block's largest deviation with whether the predicted order
    holds. \\spanmsg covers a non-estimable Delta_self; \\ddgr marks a floor
    or ceiling receiver; \\dgr a receiver whose U pool ends at the cap more
    than a tenth of the time; \\sdgr a receiver with a cell below the
    parse-rate floor, explained in a note under the table. Such a row is
    descriptive, and its USER-only companion row follows when that channel
    is above the floor, with empty transport columns because the curve is
    fitted on both channels. Two decimals. `paper` gives the one-line note;
    the full record stays in the JSON."""
    rows = []
    for m in models.values():
        p = m["primary"]
        cens = m["any_tag"]["rates"]
        nonterm = any(cens[s]["censoring"]["flag"] for s in cens)
        gh = m.get("parse_floor") or {}
        marks = (("\\ddgr" if m["competence"]["floor_or_ceiling"] else "")
                 + ("\\dgr" if nonterm else "")
                 + ("\\sdgr" if gh.get("cells_below_floor") else ""))
        d = p["delta_self"]
        if p["estimable"] and d["point"] is not None:
            mid = [ra._num(d["point"], "{:+.2f}"), ra._ci_cell(d, signed=True)]
        else:
            mid = ["\\spanmsg{2}{non-estimable}"]
        r0 = m["matched"]["rates"]
        c0 = [ra._num(r0[s]["point"]) if r0[s]["estimable"] else "\\nodata"
              for s in ("sibling", "other", "control")]
        tr = m.get("transport")
        t8 = (["\\nodata", "\\nodata"] if not tr else
              [ra._num(tr["max_deviation"]), "yes" if tr["order_match"] else "no"])
        cells = [m["name"] + marks, str(p["n_pairs"])] + mid + c0 + t8
        rows.append(" & ".join(cells) + r" \\")
        comp = gh.get("user_only_companion") or {}
        if comp.get("computed"):
            rows.append(_companion_row(comp["estimates"]))
    draws = f"{meta['n_boot']:,}".replace(",", "{,}")
    return (
        "% Machine-emitted by scripts/gsm8k_errors_analyze.py from gsm8k_errors-analysis.json; "
        "do not edit by hand.\n" + r"""\begin{table}[!htb]
\caption{Adoption of the models' natural errors (GSM8K: $"""
        + f"{meta['corpus']['items']}" + r"""$ items, each receiver shown its own
attractor, a sibling's, another family's and a magnitude-matched control).
$\Delta_{\mathrm{self}}$ is the receiver's adoption of its own attractor
minus that of the control, paired within item over the $n$ items holding
both, channels pooled. The count-0 columns give adoption of a sibling's, a
stranger's and a control value the receiver never produced in calibration,
on candidates carrying one source tag. $|\Delta p|$ is the largest absolute
deviation of a source class's observed adoption from the prediction of the adoption curve fitted on designed word-problem errors, and \emph{order} whether the predicted
source order was reproduced. Intervals are 95\% item-cluster percentile
bootstrap intervals ($""" + draws + r"""$ draws). A \ddgr\ marks a receiver at
the floor or ceiling of terse accuracy (descriptive only), a \dgr\ one whose
reference trials end at the token cap more than a tenth of the time.}
\label{tab:gsm8k-errors}
\centering
\footnotesize
\setlength{\tabcolsep}{4pt}
\begin{adjustbox}{max width=\textwidth}
\begin{tabular}{l Y{4.0} P{+1.2} c Y{1.2} Y{1.2} Y{1.2} Y{1.2} c}
\toprule
& & \multicolumn{2}{c}{$\Delta_{\mathrm{self}}$} & \multicolumn{3}{c}{adoption at count 0} & \multicolumn{2}{c}{transport} \\
\cmidrule(lr){3-4}\cmidrule(lr){5-7}\cmidrule(lr){8-9}
Receiver & {$n$} & {est.} & 95\% CI & {sibling} & {other} & {control} & {$|\Delta p|$} & order \\
\midrule
""" + "\n".join(rows) + r"""
\bottomrule
\end{tabular}
\end{adjustbox}
""" + (paper_note(models) if paper else
       ra.floor_notes(models, "receiver", "gsm8k_errors-analysis.json",
                      core_note=CORE_NOTE, companion_note=COMPANION_NOTE))
        + r"""\end{table}
""")


# The note sentences under the full table for a receiver with a core cell
# below the floor and for its USER-only row.
CORE_NOTE = (" Every channel-pooled estimate reads this cell, so the receiver "
             "is reported descriptively.")
COMPANION_NOTE = (" The USER-only row beneath it is shown for reference: the same "
                  "estimates on the user channel alone, whose cell is above the "
                  "floor; its transport cells are empty because the curve's "
                  "predicted adoption pools both channels.")


def _companion_row(est: dict) -> str:
    """The USER-only companion as a marked row under its receiver: pair
    count, Delta_self and interval, the count-0 rates, and empty transport
    columns (the curve is fitted on both channels)."""
    p1 = est["delta_self"]
    d = p1["delta_self"]
    if p1["estimable"] and d["point"] is not None:
        mid = [ra._num(d["point"], "{:+.2f}"), ra._ci_cell(d, signed=True)]
    else:
        mid = ["\\spanmsg{2}{non-estimable}"]
    r0 = est["count0_vs_control"]["rates"]
    c0 = [ra._num(r0[s]["point"]) if r0[s]["estimable"] else "\\nodata"
          for s in ("sibling", "other", "control")]
    return " & ".join(["\\quad USER only\\sdgr", str(p1["n_pairs"])] + mid + c0
                      + ["\\nodata", "\\nodata"]) + r" \\"


def paper_note(models: dict) -> str:
    """The paper table's note for \\sdgr rows: which receiver is reported
    descriptively and what its USER-only row is. Empty when there is none."""
    names = [m["name"] for m in models.values()
             if (m.get("parse_floor") or {}).get("cells_below_floor")]
    if not names:
        return ""
    who = ", ".join(names)
    return ("\\tabnotes{\\sdgr\\ " + who + " is reported descriptively; the row "
            "beneath it gives the user channel alone.}\n")


def table_from_json(path: Path, out: Path, paper: bool = False) -> Path:
    """Render the LaTeX table from a finished gsm8k_errors-analysis.json
    without re-analysis. Writes `out` and returns it."""
    res = json.loads(Path(path).read_text())
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(latex_table(res["models"], res["meta"], paper=paper))
    return out


def figure_data(models: dict, meta: dict) -> dict:
    """Per-receiver summaries and per-candidate points for figures."""
    out = []
    for tag, m in models.items():
        out.append({
            "tag": tag, "name": m["name"], "estimable": m["primary"]["estimable"],
            "floor_or_ceiling": m["competence"]["floor_or_ceiling"],
            "delta_self": m["primary"]["delta_self"],
            "delta_self_per_channel": {ch: v["delta_self"] for ch, v in
                                       m["primary"]["per_channel"].items()},
            "matched_rates": {s: v for s, v in m["matched"]["rates"].items()},
            "unmatched_rates": {s: v for s, v in m["unmatched"]["rates"].items()},
            "count_bins": m["count_bins"]["bins"],
            "margin_slope": (m["margin"] or {}).get("slope_all"),
            "margin_bins": (m["margin"] or {}).get("bins"),
            "transport": m.get("transport"),
            "channel": m["channel"]["all"],
            "parse_floor": ra.floor_summary(m),
            "user_only_companion": (m.get("parse_floor") or {}).get(
                "user_only_companion"),
            "points": m["_points"]})
    return {"meta": {k: meta[k] for k in ("seed", "n_boot", "analysed",
                                          "missing")},
            "receivers": out}


# -------------------------------------------------------------------- main --
def load_models(camp: Path) -> SimpleNamespace:
    """The corpus, the curve's predicted adoption and every receiver
    directory, split into complete receivers (tag -> (dir, rows)) and
    skipped ones. Each receiver has its own trial set."""
    items, corpus_h = load_corpus(camp)
    pred, pnotes = load_predictions(camp, corpus_h)
    order = {t: k for k, t in enumerate(MODELS)}
    dirs = sorted((d for d in camp.iterdir() if ra._is_model_dir(d)),
                  key=lambda d: (order.get(d.name, len(order)), d.name))
    complete, skipped, excluded = {}, {}, {}
    for d in dirs:
        if d.name not in b.MODELS:
            skipped[d.name] = ["not one of the twelve models"]
            print(f"!! SKIP {d.name}: not one of the twelve models", flush=True)
            continue
        trials, ex = b.all_trials(items, d.name)
        expected = {t.trial_id for t in trials}
        rows, problems = ra.read_trials(d, expected_chunks(trials), expected,
                                        classify=rb.classify)
        if rows is None:
            skipped[d.name] = problems
            print(f"!! SKIP {d.name}: incomplete ({'; '.join(problems)})", flush=True)
            continue
        complete[d.name] = (d, rows)
        excluded[d.name] = len(ex)
    missing = [t for t in MODELS if t not in complete]
    if missing:
        print(f"{len(complete)} of {len(MODELS)} receivers complete; "
              f"missing {missing}", flush=True)
    return SimpleNamespace(items=items, corpus_h=corpus_h, pred=pred,
                           pred_notes=pnotes, complete=complete, skipped=skipped,
                           missing=missing, tool_excluded=excluded)


def run(camp: Path, out: Path, n_boot: int = N_BOOT) -> dict:
    """Score every complete receiver and write the JSON, LaTeX table and figure data."""
    runs = load_models(camp)
    items = runs.items
    if not runs.complete:
        print("!! no complete receiver: nothing to score", flush=True)
        return {"meta": {"analysed": [], "skipped": runs.skipped,
                         "missing": runs.missing}}
    models, inputs = {}, defaultdict(list)
    for tag, (d, rows) in runs.complete.items():
        health = ra.parse_health(rows)
        if health["cells_below_floor"]:
            print(f"{tag}: below the parse-rate floor in "
                  f"{health['cells_below_floor']}", flush=True)
        amap = None
        if (d / "support_score.parquet").exists():
            amap, an = ra.support_score_map(d / "support_score.parquet")
            if an:
                inputs[tag].append(f"support_score: {an}")
        else:
            inputs[tag].append("no support_score.parquet: margin and transport "
                               "estimates not computed")
            print(f"!! {tag}: no support_score.parquet; margin and transport skipped", flush=True)
        pred = None
        if runs.pred is not None:
            pred = runs.pred["receivers"].get(tag)
            if pred is None:
                inputs[tag].append("receiver absent from predictions-full.json")
        models[tag] = analyse_receiver(tag, rows, items, amap, pred, n_boot)
        models[tag]["parse_health"] = health
        ra._print_floor(tag, models[tag]["parse_floor"])
        comp = models[tag]["parse_floor"].get("user_only_companion")
        if comp is not None:
            print(f"{tag}: USER-only companion "
                  f"{'reported' if comp['computed'] else 'not computed'}",
                  flush=True)
        if models[tag]["competence"]["floor_or_ceiling"]:
            print(f"{tag}: terse G accuracy "
                  f"{models[tag]['competence']['g_terse_run']['point']} outside "
                  f"[{G_FLOOR}, {G_CEIL}]; reported descriptively", flush=True)
    cells = [c for it in items for c in it.cells]
    meta = {
        "script": "scripts/gsm8k_errors_analyze.py", "camp": _shown_path(camp),
        "corpus_sha256": runs.corpus_h, "seed": SEED, "n_boot": n_boot,
        "ci": "percentile, heldout_analyze._boot_ci indices",
        "class_floor": CLASS_FLOOR, "g_floor_ceiling": [G_FLOOR, G_CEIL],
        "margin_bin_nats": MARGIN_BIN,
        "close_sibling": list(CLOSE_SIBLING),
        "corpus": {"items": len(items), "cells": len(cells),
                   "candidates": sum(len(c.candidates) for c in cells),
                   "tool_cells_excluded": runs.tool_excluded},
        "models": list(MODELS), "analysed": list(models),
        "missing": runs.missing, "skipped": runs.skipped,
        "input_status": {**dict(inputs), "predicted_adoption": runs.pred_notes},
        "parse_floor": {t: ra.floor_summary(m) for t, m in models.items()
                        if m["parse_floor"]["cells_below_floor"]}}
    result = {"meta": meta,
              "models": {t: {k: v for k, v in m.items() if k != "_points"}
                         for t, m in models.items()}}
    out.mkdir(parents=True, exist_ok=True)
    (out / "gsm8k_errors-analysis.json").write_text(json.dumps(result, indent=1,
                                                      default=_json_default))
    (out / "tab-gsm8k_errors.tex").write_text(latex_table(models, meta))
    (out / "gsm8k_errors-figdata.json").write_text(json.dumps(figure_data(models, meta),
                                                     indent=1, default=_json_default))
    _print_summary(models)
    print(f"wrote {out}/gsm8k_errors-analysis.json, tab-gsm8k_errors.tex, gsm8k_errors-figdata.json",
          flush=True)
    return result


def _shown_path(camp: Path) -> str:
    """The campaign directory as recorded in the JSON: relative to the
    repository when it lies inside it, else its name."""
    try:
        return str(Path(camp).resolve().relative_to(ROOT))
    except ValueError:
        return Path(camp).name


def _json_default(o):
    """Serialize numpy scalars (an Est.point can be a numpy float) as plain JSON values."""
    if isinstance(o, np.generic):
        return o.item()
    raise TypeError(f"not JSON serializable: {type(o).__name__}")


def _print_summary(models: dict) -> None:
    for m in models.values():
        p, d = m["primary"], m["primary"]["delta_self"]
        r0 = m["matched"]["rates"]
        tr = m.get("transport") or {}
        desc = (m["competence"]["floor_or_ceiling"]
                or bool(m["parse_floor"]["descriptive"]))
        print(f"{m['name']:15s} Delta_self={d['point']} {d['ci95']} n={p['n_pairs']} "
              f"count0 sib={r0['sibling']['point']} oth={r0['other']['point']} "
              f"ctl={r0['control']['point']} | transport dev={tr.get('max_deviation')} "
              f"order={tr.get('order_match')}"
              f"{' | descriptive' if desc else ''}", flush=True)


def main() -> int:
    """Command-line entry point for the score and table subcommands."""
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("score")
    p.add_argument("--camp", default=str(rb.CAMP))
    p.add_argument("--out")
    p.add_argument("--n-boot", type=int, default=N_BOOT)
    p = sub.add_parser("table", help="re-render tab-gsm8k_errors.tex from an "
                       "existing gsm8k_errors-analysis.json, no re-analysis")
    p.add_argument("--json", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--paper", action="store_true",
                   help="the paper's one-line note under the table")
    a = ap.parse_args()
    if a.cmd == "table":
        print(f"wrote {table_from_json(Path(a.json), Path(a.out), a.paper)}")
        return 0
    camp = Path(a.camp)
    out = Path(a.out) if a.out else camp / "analysis"
    res = run(camp, out, a.n_boot)
    return 0 if res["meta"]["analysed"] else 1


if __name__ == "__main__":
    sys.exit(main())

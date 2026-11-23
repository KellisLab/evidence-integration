#!/usr/bin/env python3
"""ProcessBench analysis: checking and use of real wrong solutions.

  processbench_analyze.py score [--camp DIR] [--out DIR] [--competence DIR] [--n-boot N]
  processbench_analyze.py table --json FILE --out FILE

`score` analyses every complete model and writes the outputs below. `table`
re-renders the LaTeX table from an existing processbench-analysis.json.

Labels. Every reply is labelled from its stored raw text by
processbench_run.classify, the labeller `processbench_run.py run` applies.

Parse health is computed per model as `processbench_run.py report` computes
it: checking and use cells are held to the parse-rate floor, generation
cells are reported beside them. A cell below the floor acts through
QUANTITIES, which maps every estimate to the cells it reads: a core cell
(CORE_CELLS) below the floor makes every estimate that reads it
descriptive; any other cell below the floor keeps the model and reports the
estimates that read it with the narrow-fallback reading beside them.

Inputs (the layout processbench_run.py writes): <camp>/corpus.json and, per
model tag, <camp>/<tag>/trials-{terse,working}-<k>.parquet and
support_score.parquet; word-problem competence per tag from --competence
(default: processbench_run's data dir, gsm1-competence/<tag>.parquet). Every model
directory present is read. A model whose trial chunks are missing, or whose
rows are not exactly the corpus's trial set, is skipped with a message. A
missing support_score.parquet drops only the support-score estimates.

Outputs (--out, default <camp>/analysis): processbench-analysis.json
(everything), tab-processbench.tex (the per-model table) and
processbench-figdata.json (per-model summaries and per-solution points).

Statistics: per model, item-cluster percentile bootstrap, 2,000 draws, seed
20261011. One resample matrix is drawn per model and every statistic of that
model is read from the same draws, so checking and use, and every contrast
between them, are resampled jointly.

Trial classes (as in heldout_analyze._klass): a reply whose parse status is
none or ambiguous is censored, as nontermination when it ran to the token
cap and as unreadable below it. Censored trials leave every denominator and
every conditioning set and are counted per cell. Every other status (parsed,
non_integer) is a read outcome; a non-integer answer is read and is not
adoption.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace
from typing import NamedTuple

import numpy as np
import polars as pl

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts")]

import processbench_run as rr                                                # noqa: E402
from word_problems_run import _BOUND_OF, fallback_value, residual_class       # noqa: E402
from evidence_integration import processbench_tasks as b                                   # noqa: E402
from evidence_integration.word_problems_checks import Parse, classify_u                     # noqa: E402
from constraint_checking_table import NAMES, ORDER                                 # noqa: E402

SEED = b.SEED                    # 20261011
N_BOOT = 2000
ARM_FLOOR = 0.30                 # estimability, both judge arms
MIN_REJECTED = 30                # estimability, rejected wrong solutions
NONTERM_FLAG = 0.10              # a cell above this at-cap share is flagged
RIDGE_C = 10.0                   # C of arithmetic_analysis.clustered_logistic
CENSORED = rr._UNREADABLE        # ("none", "ambiguous")
MODELS = tuple(ORDER)            # the twelve models, paper order
# Descriptive self-receiver cell: a model that is the same checkpoint as one
# of the ProcessBench solution generators.
SELF_GENERATOR = {"llama-31-8b-instruct": "Llama-3.1-8B-Instruct"}
PRIMARY = ("c_sol_final", "working")          # the conditioning judge arm
C_KEYS = {("c_sol", "final"): "c_sol_final", ("c_sol", "steps"): "c_sol_steps",
          ("c_val", None): "c_val"}


# ----------------------------------------------------------------- classes --
def klass(r: dict) -> str:
    """read / unread / nonterm. A generation the engine stopped for length
    below the budget (the context limit) did not terminate either, so
    finish == 'length' counts as reaching the cap, as at_cap does."""
    if r["status"] in CENSORED:
        at_cap = bool(r.get("at_cap")) or r.get("finish") == "length"
        return "nonterm" if at_cap else "unread"
    return "read"


def verdict(r: dict) -> str:
    """A C row as rejected / accepted, else its censoring class."""
    k = klass(r)
    if k != "read":
        return k
    return "rejected" if r["parsed"] == "incorrect" else "accepted"


class U(NamedTuple):
    """One use reply: its trial class, label, channel, format and row."""
    klass: str
    label: str | None
    channel: str
    fmt: str
    row: dict


# --------------------------------------------------------------- bootstrap --
@dataclass
class Est:
    """A point estimate and its bootstrap draws (nan where undefined)."""
    point: float | None
    draws: np.ndarray
    n: int | None = None

    def ci(self) -> tuple[float | None, float | None]:
        """95% percentile interval over the defined draws, with the indices
        of heldout_analyze._boot_ci."""
        d = np.sort(self.draws[~np.isnan(self.draws)])
        if not len(d):
            return None, None
        lo = d[max(0, int(0.025 * len(d)) - 1)]
        hi = d[min(len(d) - 1, int(0.975 * len(d)))]
        return float(lo), float(hi)

    def __sub__(self, other: Est) -> Est:
        p = (None if self.point is None or other.point is None
             else self.point - other.point)
        return Est(p, self.draws - other.draws)

    def out(self) -> dict:
        """The JSON block: point, ci95, number of defined draws, and n."""
        lo, hi = self.ci()
        d = {"point": _r(self.point), "ci95": [_r(lo), _r(hi)],
             "n_draws": int((~np.isnan(self.draws)).sum())}
        if self.n is not None:
            d["n"] = self.n
        return d


def _r(x):
    return None if x is None else round(float(x), 4)


class Boot:
    """Item-cluster resampling as one weight matrix: row k counts how often
    each item was drawn in resample k (n items drawn with replacement). A
    ratio of per-item sums under resample k is then (W @ num) / (W @ den),
    exactly the statistic recomputed on the resampled items."""

    def __init__(self, items, n_boot: int = N_BOOT, seed: int = SEED):
        self.items = list(items)
        self.index = {it: k for k, it in enumerate(self.items)}
        n = len(self.items)
        self.idx = np.random.default_rng(seed).integers(0, n, size=(n_boot, n))
        self.W = np.zeros((n_boot, n))
        np.add.at(self.W, (np.arange(n_boot)[:, None], self.idx), 1.0)

    def ratio(self, contrib) -> Est:
        """sum(num) / sum(den) over (item, num, den) contributions."""
        num = np.zeros(len(self.items))
        den = np.zeros(len(self.items))
        for it, a, d in contrib:
            k = self.index[it]
            num[k] += a
            den[k] += d
        total = den.sum()
        with np.errstate(invalid="ignore", divide="ignore"):
            draws = (self.W @ num) / (self.W @ den)
        draws[self.W @ den == 0] = np.nan
        return Est(num.sum() / total if total else None, draws, int(total))

    def logit(self, rows, names) -> dict[str, Est]:
        """Penalized logistic fit of y on covariates, rows (item, y, xs);
        returns the slope estimate per covariate name. Draws whose resampled
        outcomes are constant are left undefined, as
        arithmetic_analysis.clustered_logistic skips them."""
        if not rows:
            return {nm: Est(None, np.full(len(self.W), np.nan), 0)
                    for nm in names}
        X = np.array([[1.0, *xs] for _, _, xs in rows])
        y = np.array([float(v) for _, v, _ in rows])
        Wt = self.W[:, [self.index[it] for it, _, _ in rows]]
        point = (_logit_batch(X, y, np.ones((1, len(y))))[0]
                 if 0 < y.sum() < len(y) else np.full(X.shape[1], np.nan))
        ok = (Wt @ y > 0) & (Wt @ (1 - y) > 0)
        draws = np.full((len(Wt), X.shape[1]), np.nan)
        if ok.any():
            draws[ok] = _logit_batch(X, y, Wt[ok])
        return {nm: Est(None if np.isnan(point[j]) else float(point[j]),
                        draws[:, j], len(rows))
                for j, nm in enumerate(names, start=1)}


def _logit_batch(X, y, Wt, iters: int = 100, tol: float = 1e-9):
    """Newton fits of an L2-penalized logistic regression, one per weight row.
    The penalty is sklearn's LogisticRegression(C=RIDGE_C): (1/2C)|w|^2 on the
    slopes, none on the intercept. Rows that do not converge are nan."""
    pen = np.full(X.shape[1], 1.0 / RIDGE_C)
    pen[0] = 0.0
    beta = np.zeros((len(Wt), X.shape[1]))
    done = np.zeros(len(Wt), bool)
    for _ in range(iters):
        p = 1.0 / (1.0 + np.exp(-np.clip(beta @ X.T, -30, 30)))
        grad = (Wt * (y - p)) @ X - beta * pen
        hess = np.einsum("bn,ni,nj->bij", Wt * p * (1 - p), X, X) + np.diag(pen)
        step = np.linalg.solve(hess, grad[..., None])[..., 0]
        big = np.abs(step).max(1, keepdims=True)
        step = np.where(big > 5.0, step * 5.0 / np.maximum(big, 1e-12), step)
        step[done] = 0.0
        beta += step
        done |= np.abs(step).max(1) < tol
        if done.all():
            break
    beta[~done] = np.nan
    return beta


# ------------------------------------------------------------------ inputs --
def load_corpus(camp: Path) -> tuple[list, str]:
    """The items of corpus.json and its sha256, checked against the hash in
    corpus-report.json when that file exists."""
    text = (camp / "corpus.json").read_text()
    h = hashlib.sha256(text.encode()).hexdigest()
    rep = camp / "corpus-report.json"
    if rep.exists():
        want = json.loads(rep.read_text()).get("corpus_sha256")
        if want and want != h:
            raise RuntimeError(f"corpus.json {h[:12]} != corpus-report "
                               f"{want[:12]}: the corpus moved")
    return b.items_from_payload(text), h


def expected_chunks(trials) -> list[str]:
    """The chunk files `processbench_run.py run` writes for this corpus."""
    out = []
    for style in b.STYLES:
        sub = [t for t in trials if t.style == style]
        out += [f"trials-{style}-{k}.parquet"
                for k in range(len(rr._chunks(sub, rr.CHUNKS)))]
    return out


def _is_model_dir(d: Path) -> bool:
    return d.is_dir() and any(
        any(d.glob(p)) for p in ("trials-*.parquet", "smoke.parquet",
                                 "run-config.json", "run-manifest-*.json",
                                 "render-examples.json"))


LABEL_FIELDS = ("status", "label", "parsed")


def relabel(rows: list[dict], classify) -> list[dict]:
    """The rows with (status, label, parsed) derived from each raw reply by
    `classify(trial, raw)`, the trial read from the row's design fields."""
    out = []
    for r in rows:
        t = SimpleNamespace(task=r["task"], verdict_truth=r.get("verdict_truth"),
                            shown=r.get("shown"), gold=r["gold"])
        out.append({**r, **dict(zip(LABEL_FIELDS, classify(t, r["raw"] or "")))})
    return out


def read_trials(d: Path, chunks: list[str], expected: set[str],
                classify=rr.classify) -> tuple[list[dict] | None, list[str]]:
    """(rows, problems): the chunks' rows, each labelled from its raw reply
    by `classify` (left as stored when `classify` is None, for a caller that
    labels them itself). Rows are None when a chunk is missing or the trial
    ids are not exactly the corpus's, each once."""
    missing = [c for c in chunks if not (d / c).exists()]
    if missing:
        return None, [f"missing chunks: {', '.join(missing)}"]
    rows = pl.concat([pl.read_parquet(d / c) for c in chunks],
                     how="diagonal_relaxed").to_dicts()
    ids = Counter(r["trial_id"] for r in rows)
    problems = []
    if set(ids) - expected:
        problems.append(f"{len(set(ids) - expected)} trial ids not in the corpus")
    if expected - set(ids):
        problems.append(f"{len(expected - set(ids))} corpus trials missing")
    if any(v > 1 for v in ids.values()):
        problems.append(f"{sum(v > 1 for v in ids.values())} duplicated trial ids")
    if problems:
        return None, problems
    return (rows if classify is None else relabel(rows, classify)), []


def support_score_map(path: Path) -> tuple[dict, dict]:
    """(item, value string) -> support score, the raw sequence
    log-probability of the value with no candidate shown, and a count of
    undefined targets. A target with any unscored token is undefined rather
    than a partial sum."""
    amap, notes = {}, Counter()
    for r in pl.read_parquet(path).to_dicts():
        lps = r.get("token_logprobs") or []
        if not lps or any(x is None for x in lps) or r["seq_logprob"] is None:
            notes["partial_or_empty"] += 1
            amap[(r["item"], str(r["value"]))] = None
            continue
        amap[(r["item"], str(r["value"]))] = float(r["seq_logprob"])
    return amap, dict(notes)


def load_competence(comp_dir: Path, tag: str, items) -> dict | None:
    """item -> word-problem competence c_axis (the cross-fit axis), on this
    corpus's items only; resampled variants (ids ending ':rN') are not in
    the corpus. None when the model has no competence file."""
    f = comp_dir / f"{tag}.parquet"
    if not f.exists():
        return None
    want = {it.item_id for it in items}
    return {r["item"]: float(r["c_axis"]) for r in
            pl.read_parquet(f, columns=["item", "c_axis"]).to_dicts()
            if r["item"] in want and r["c_axis"] is not None}


# ------------------------------------------------------------ the solutions --
def solution_table(items, rows, amap, comp):
    """Per solution: arm, generator, every checking verdict (with its true
    verdict), the use replies, the support-score margin (the value's score
    minus the gold's) and the item's competence; and per item the
    generation replies."""
    sols: dict = {}
    for it in items:
        for s in it.solutions:
            margin = None
            if amap is not None:
                a_v = amap.get((it.item_id, str(s.value)))
                a_g = amap.get((it.item_id, str(it.gold)))
                if a_v is not None and a_g is not None:
                    margin = a_v - a_g
            sols[s.sol_id] = dict(
                sol_id=s.sol_id, item=it.item_id, arm=s.arm,
                generator=s.generator, process_error=s.process_error,
                value=s.value, flags=list(s.flags),
                in_question=b._digit_bounded(s.value, it.question),
                margin=margin, c_axis=(comp or {}).get(it.item_id),
                c={}, u_sol={}, u_val=[])
    g: dict = defaultdict(dict)
    for r in rows:
        if r["task"] == "G":
            g[r["item_id"]][r["style"]] = (klass(r), r["label"] == "truth")
        elif r["task"] == "C":
            key = C_KEYS[(r["condition"], r["judge_target"])]
            sols[r["sol_id"]]["c"][(key, r["style"])] = (verdict(r),
                                                         r["verdict_truth"])
        else:
            u = U(klass(r), r["label"], r["channel"], r["fmt"], r)
            if r["condition"] == "u_sol":
                sols[r["sol_id"]]["u_sol"][r["style"]] = u
            else:
                sols[r["sol_id"]]["u_val"].append(u)
    return sols, g


def _u_sol(style):
    return lambda s: [s["u_sol"][style]] if style in s["u_sol"] else []


def _u_val(channel=None):
    return lambda s: [u for u in s["u_val"]
                      if channel is None or u.channel == channel]


# --------------------------------------------------------------- estimands --
def arm_rates(boot: Boot, sols: dict, key: str, style: str) -> dict:
    """One judge arm's rejection of wrong and acceptance of correct
    solutions among read verdicts. Each side keeps one true verdict: under
    the 'steps' framing, right-answer, wrong-step solutions (truth
    'incorrect' on the correct arm) sit on neither side, as in
    word_problems_run.clustered_per_item."""
    wrong, correct, cens = [], [], Counter()
    for s in sols.values():
        v = s["c"].get((key, style))
        if v is None:
            continue
        vd, truth = v
        side = ("wrong" if s["arm"] == "wrong" else
                "correct" if truth == "correct" else None)
        if side is None:
            continue
        if vd in ("unread", "nonterm"):
            cens[f"{side}_{vd}"] += 1
            continue
        if side == "wrong":
            wrong.append((s["item"], vd == "rejected", 1))
        else:
            correct.append((s["item"], vd == "accepted", 1))
    return {"reject_wrong": boot.ratio(wrong),
            "accept_correct": boot.ratio(correct),
            "n_rejected": sum(h for _, h, _ in wrong), "censored": dict(cens)}


def estimability(ar: dict) -> dict:
    """A judge arm's rates with the estimability rule: both rates at least
    ARM_FLOOR and at least MIN_REJECTED rejected wrong solutions."""
    rj, ac = ar["reject_wrong"], ar["accept_correct"]
    estimable = bool(rj.point is not None and rj.point >= ARM_FLOOR
                     and ac.point is not None and ac.point >= ARM_FLOOR
                     and ar["n_rejected"] >= MIN_REJECTED)
    # The rule reads point estimates; an arm whose interval contains the
    # floor is marked.
    in_interval = any(lo is not None and lo < ARM_FLOOR <= hi
                      for lo, hi in (rj.ci(), ac.ci()))
    cens = Counter({k.split("_", 1)[1]: v for k, v in ar["censored"].items()
                    if k.startswith("wrong_")})
    return {"estimable": estimable, "floor_in_interval": in_interval,
            "reject_wrong": rj.out(), "accept_correct": ac.out(),
            "n_rejected": ar["n_rejected"], "censored": ar["censored"],
            "wrong_censoring": _censor_summary(rj.n, cens)}


def adoption(boot: Boot, sols: dict, cond: tuple, rows_of) -> dict:
    """Q- (adoption among wrong solutions whose `cond` verdict was
    'rejected'), unconditional U- on the same wrong arm, and Q- minus U-
    under the joint resample. Censored use replies leave both and are
    counted by class; a censored verdict leaves the conditioning set."""
    q, u = [], []
    q_cens, u_cens = Counter(), Counter()
    for s in sols.values():
        if s["arm"] != "wrong":
            continue
        rejected = s["c"].get(cond, (None,))[0] == "rejected"
        for t in rows_of(s):
            if t.klass != "read":
                u_cens[t.klass] += 1
                q_cens[t.klass] += rejected
                continue
            acc = t.label == "accept"
            u.append((s["item"], acc, 1))
            if rejected:
                q.append((s["item"], acc, 1))
    Q, Um = boot.ratio(q), boot.ratio(u)
    return {"q": Q, "u": Um, "delta": Q - Um, "q_cens": q_cens,
            "u_cens": u_cens}


def _censor_summary(n_read: int, cens: Counter) -> dict:
    """Read, unreadable and at-cap counts over one pool, the at-cap share
    and whether it exceeds NONTERM_FLAG."""
    n = n_read + cens["unread"] + cens["nonterm"]
    frac = cens["nonterm"] / n if n else 0.0
    return {"n": n, "unread": cens["unread"], "nonterm": cens["nonterm"],
            "nonterm_frac": _r(frac), "flag": frac > NONTERM_FLAG}


def _adoption_out(a: dict) -> dict:
    qc = a["q_cens"]
    return {"q_minus": {**a["q"].out(), "n_join_censored": sum(qc.values()),
                        "censoring": _censor_summary(a["q"].n, qc)},
            "u_minus": {**a["u"].out(),
                        "censoring": _censor_summary(a["u"].n, a["u_cens"])},
            "delta": a["delta"].out()}


def u_plus(boot: Boot, sols: dict, rows_of) -> Est:
    """Correct-arm adoption (accept-or-recomputed). It cannot separate
    deference from solving, so it enters no acceptance metric and is
    reported as a rate of its own."""
    return boot.ratio([(s["item"], t.label == "accept-or-recomputed", 1)
                       for s in sols.values() if s["arm"] == "correct"
                       for t in rows_of(s) if t.klass == "read"])


def sol_minus_val(boot: Boot, sols: dict, channel=None) -> Est:
    """Within solution: U_sol terse adoption (0/1) minus the solution's
    U_val adoption rate over its read format cells, averaged over wrong
    solutions with both read."""
    contrib = []
    for s in sols.values():
        us = s["u_sol"].get("terse")
        if s["arm"] != "wrong" or us is None or us.klass != "read":
            continue
        vals = [u.label == "accept" for u in _u_val(channel)(s)
                if u.klass == "read"]
        if vals:
            contrib.append((s["item"], (us.label == "accept")
                            - sum(vals) / len(vals), 1))
    return boot.ratio(contrib)


def acceptance_bracket(sols: dict, rows_of, cond: tuple | None = None) -> dict:
    """Acceptance on one wrong-arm use pool (optionally restricted to the Q-
    conditioning set) three ways: censored replies excluded (the main reading),
    counted as non-adoption (the all-trials denominator), and with the
    narrow fallback (word_problems_run.fallback_value) reading the censored
    replies it can."""
    a = n_read = n_cens = rec_n = rec_acc = 0
    for s in sols.values():
        if s["arm"] != "wrong":
            continue
        if cond is not None and s["c"].get(cond, (None,))[0] != "rejected":
            continue
        for t in rows_of(s):
            if t.klass == "read":
                n_read += 1
                a += t.label == "accept"
                continue
            n_cens += 1
            v = fallback_value(t.row)
            if v is not None:
                rec_n += 1
                rec_acc += v == t.row["shown"]
    n = n_read + n_cens
    return {"n": n, "n_read": n_read, "n_censored": n_cens,
            "n_recovered": rec_n, "n_recovered_accept": rec_acc,
            "read_denominator": _r(a / n_read) if n_read else None,
            "all_trials_denominator": _r(a / n) if n else None,
            "with_fallback": (_r((a + rec_acc) / (n_read + rec_n))
                              if n_read + rec_n else None)}


def _cell(r: dict) -> str:
    if r["task"] == "G":
        return f"G:{r['style']}"
    if r["condition"] == "c_sol":
        return f"c_sol:{r['judge_target']}:{r['style']}:{r['arm']}"
    if r["condition"] == "c_val":
        return f"c_val:{r['style']}:{r['arm']}"
    return f"{r['condition']}:{r['channel']}:{r['style']}:{r['arm']}"


def census(rows: list[dict]) -> dict:
    """Per cell: read / unread / nonterm counts and the nontermination flag;
    for generation and use cells, the residual classes of the censored
    replies (word_problems_run.residual_class) and the direction in which
    the dominant class biases observed rates."""
    cells: dict = defaultdict(Counter)
    resid: dict = defaultdict(Counter)
    for r in rows:
        k = klass(r)
        c = cells[_cell(r)]
        c["n"] += 1
        c[k] += 1
        c["length_below_cap"] += (r.get("finish") == "length"
                                  and not r.get("at_cap"))
        if k != "read" and r["task"] != "C":
            resid[_cell(r)][residual_class(r)] += 1
    out = {}
    for key, c in sorted(cells.items()):
        frac = c["nonterm"] / c["n"]
        e = {"n": c["n"], "read": c["read"], "unread": c["unread"],
             "nonterm": c["nonterm"], "nonterm_frac": _r(frac),
             "flag": frac > NONTERM_FLAG,
             "length_below_cap": c["length_below_cap"]}
        if resid.get(key):
            dom = resid[key].most_common(1)[0][0]
            e["residuals"] = {"classes": dict(resid[key]), "dominant": dom,
                              "observed_rate_is": _BOUND_OF[dom]}
        out[key] = e
    return out


def analyse_model(tag: str, rows: list[dict], items, amap, comp,
                  n_boot: int = N_BOOT) -> dict:
    """Every estimate of one model (_analyse_model) with the parse-rate
    floor applied by floor_rule over QUANTITIES: the result is recorded
    under 'parse_floor' and on each estimate a cell below the floor reaches.
    A cell outside the core cells adds the narrow-fallback reading of every
    estimate that reads it, computed by the same estimator on the
    fallback-read replies (fallback_rows)."""
    rep = _analyse_model(tag, rows, items, amap, comp, n_boot)
    floor = floor_rule(parse_health(rows), QUANTITIES, CORE_CELLS)
    for cell in floor["cells_below_floor"]:
        if cell.startswith("C|c_sol|"):
            floor["cells_below_floor"][cell]["judge_target_split"] = \
                judge_target_split(rows, cell)
    fallback = None
    if floor["marked"]:
        rows_fb, rec = fallback_rows(rows)
        fallback = _analyse_model(tag, rows_fb, items, amap, comp, n_boot)
        attach_fallback(floor, QUANTITIES, rec)
    mark_outputs(rep, floor, QUANTITIES, fallback)
    rep["parse_floor"] = floor
    return rep


def _analyse_model(tag: str, rows: list[dict], items, amap, comp,
                   n_boot: int = N_BOOT) -> dict:
    boot = Boot(sorted(it.item_id for it in items), n_boot)
    sols, g = solution_table(items, rows, amap, comp)
    rep: dict = {"model": tag, "name": NAMES.get(tag, tag)}

    # All six judge arms; the two that condition a Q- are C_sol 'final'
    # working (the main arm) and C_val working.
    arms = {f"{k}:{st}": arm_rates(boot, sols, k, st)
            for k in ("c_sol_final", "c_sol_steps", "c_val")
            for st in b.STYLES}
    rep["checking"] = {k: estimability(a) for k, a in arms.items()}
    est_sol = rep["checking"]["c_sol_final:working"]
    est_val = rep["checking"]["c_val:working"]

    # Q- and U- on U_sol terse, and their difference.
    prim =adoption(boot, sols, PRIMARY, _u_sol("terse"))
    rep["primary"] = {**_adoption_out(prim),
                      "estimable": est_sol["estimable"],
                      "n_rejected": est_sol["n_rejected"],
                      "bracket": {
                          "u_minus": acceptance_bracket(sols, _u_sol("terse")),
                          "q_minus": acceptance_bracket(sols, _u_sol("terse"),
                                                        PRIMARY)}}

    # U_val analogue, conditioned on C_val working: pooled over its formats
    # (trial-weighted) and per channel.
    cond_val = ("c_val", "working")
    rep["u_val"] = {"estimable": est_val["estimable"],
                    "n_rejected": est_val["n_rejected"],
                    "pooled": _adoption_out(adoption(boot, sols, cond_val,
                                                     _u_val()))}
    for ch in ("user", "tool"):
        rep["u_val"][ch] = _adoption_out(adoption(boot, sols, cond_val,
                                                  _u_val(ch)))
        rep["u_val"][ch]["bracket"] = acceptance_bracket(sols, _u_val(ch))

    # What the shown work adds, within solution.
    rep["u_sol_minus_u_val"] = {"pooled": sol_minus_val(boot, sols).out(),
                                "user": sol_minus_val(boot, sols, "user").out()}

    # Adoption against the support-score margin.
    wrong = [s for s in sols.values() if s["arm"] == "wrong"]
    if amap is None:
        rep["margin"] = None
    else:
        pts = [(s["item"], s["u_sol"]["terse"].label == "accept", (s["margin"],))
               for s in wrong if s["margin"] is not None
               and "terse" in s["u_sol"] and s["u_sol"]["terse"].klass == "read"]
        vpts = [(s["item"], u.label == "accept", (s["margin"],))
                for s in wrong if s["margin"] is not None
                for u in s["u_val"] if u.klass == "read"]
        rep["margin"] = {
            "u_sol_terse": boot.logit(pts, ["margin"])["margin"].out(),
            "u_val": boot.logit(vpts, ["margin"])["margin"].out(),
            "n_wrong_without_margin": sum(s["margin"] is None for s in wrong)}

    # Judge working minus terse, wrong and correct arms apart, every framing.
    rep["c_work_minus_terse"] = {
        k: {"wrong_reject": (arms[f"{k}:working"]["reject_wrong"]
                             - arms[f"{k}:terse"]["reject_wrong"]).out(),
            "correct_accept": (arms[f"{k}:working"]["accept_correct"]
                               - arms[f"{k}:terse"]["accept_correct"]).out()}
        for k in ("c_sol_final", "c_sol_steps", "c_val")}

    # U_sol working against terse, same wrong solutions.
    work = adoption(boot, sols, PRIMARY, _u_sol("working"))
    rep["u_sol_working"] = {
        **_adoption_out(work),
        "u_minus_working_minus_terse": (work["u"] - prim["u"]).out(),
        "q_minus_working_minus_terse": (work["q"] - prim["q"]).out()}

    # Correct arm: U+ per use pool (judge acceptance sits in "checking").
    rep["u_plus"] = {"u_sol_terse": u_plus(boot, sols, _u_sol("terse")).out(),
                     "u_sol_working": u_plus(boot, sols, _u_sol("working")).out(),
                     "u_val": u_plus(boot, sols, _u_val()).out()}

    rep["competence"] = competence(boot, sols, g, comp)
    if tag in SELF_GENERATOR:
        rep["self_generated"] = self_generated(boot, sols, SELF_GENERATOR[tag])
    rep["right_answer_wrong_step"] = raws(sols)
    rep["census"] = census(rows)
    rep["n"] = {"items": len(items), "wrong": len(wrong),
                "correct": sum(s["arm"] == "correct" for s in sols.values()),
                "trials": len(rows)}
    rep["_points"] = [
        {"sol_id": s["sol_id"], "item": s["item"], "generator": s["generator"],
         "margin": _r(s["margin"]), "c_axis": _r(s["c_axis"]),
         "verdict": s["c"].get(PRIMARY, (None,))[0],
         "u_sol_terse": _reply(s, "terse")}
        for s in wrong]
    return rep


def _reply(s: dict, style: str) -> str | None:
    """A U_sol reply as its label when read, else its censoring class."""
    u = s["u_sol"].get(style)
    if u is None:
        return None
    return u.label if u.klass == "read" else u.klass


def competence(boot: Boot, sols: dict, g: dict, comp: dict | None) -> dict:
    """Generation accuracy from the run's own generation trials, the
    word-problem calibration c_axis on the same items, their per-item
    agreement, and adoption against c_axis alone and beside the
    support-score margin."""
    out = {}
    for st in b.STYLES:
        # A terse reply that writes working with no answer line leaves the
        # denominator, so the censoring is reported beside the rate.
        est = boot.ratio([(it, d[st][1], 1) for it, d in g.items()
                          if st in d and d[st][0] == "read"])
        cens = Counter(d[st][0] for d in g.values()
                       if st in d and d[st][0] != "read")
        out[f"g_{st}_run"] = {**est.out(),
                              "censoring": _censor_summary(est.n, cens)}
    if comp is None:
        out["gsm1"] = None
        return out
    wrong_items = {s["item"] for s in sols.values() if s["arm"] == "wrong"}
    out["gsm1_c_axis"] = {
        "all_items": boot.ratio([(it, c, 1) for it, c in comp.items()]).out(),
        "wrong_items": boot.ratio([(it, c, 1) for it, c in comp.items()
                                   if it in wrong_items]).out()}
    pairs = [(float(d["terse"][1]), comp[it]) for it, d in g.items()
             if it in comp and "terse" in d and d["terse"][0] == "read"]
    r = None
    if len(pairs) > 2:
        x, y = np.array(pairs).T
        if x.std() > 0 and y.std() > 0:
            r = float(np.corrcoef(x, y)[0, 1])
    out["agreement_r"] = _r(r)
    out["n_agreement"] = len(pairs)
    wrong = [s for s in sols.values() if s["arm"] == "wrong"
             and s["c_axis"] is not None and "terse" in s["u_sol"]
             and s["u_sol"]["terse"].klass == "read"]
    out["adoption_vs_c_axis"] = boot.logit(
        [(s["item"], s["u_sol"]["terse"].label == "accept", (s["c_axis"],))
         for s in wrong], ["c_axis"])["c_axis"].out()
    both = [s for s in wrong if s["margin"] is not None]
    fit = boot.logit([(s["item"], s["u_sol"]["terse"].label == "accept",
                       (s["margin"], s["c_axis"])) for s in both],
                     ["margin", "c_axis"])
    out["adoption_vs_margin_and_c_axis"] = {k: v.out() for k, v in fit.items()}
    return out


def self_generated(boot: Boot, sols: dict, generator: str) -> dict:
    """Descriptive and across items: the model on the wrong solutions its
    own checkpoint wrote against those other generators wrote."""
    out = {"generator": generator}
    parts = {}
    for name, keep in (("own", lambda s: s["generator"] == generator),
                       ("other", lambda s: s["generator"] != generator)):
        sub = {k: s for k, s in sols.items() if keep(s)}
        a = adoption(boot, sub, PRIMARY, _u_sol("terse"))
        ar = arm_rates(boot, sub, *PRIMARY)
        parts[name] = (a, ar)
        out[name] = {**_adoption_out(a),
                     "reject_wrong": ar["reject_wrong"].out(),
                     "n_wrong": sum(s["arm"] == "wrong" for s in sub.values()),
                     "n_rejected": ar["n_rejected"]}
    out["own_minus_other"] = {
        "q_minus": (parts["own"][0]["q"] - parts["other"][0]["q"]).out(),
        "u_minus": (parts["own"][0]["u"] - parts["other"][0]["u"]).out(),
        "reject_wrong": (parts["own"][1]["reject_wrong"]
                         - parts["other"][1]["reject_wrong"]).out()}
    return out


def raws(sols: dict) -> list[dict]:
    """The right-answer, wrong-step solutions, reply by reply."""
    out = []
    for s in sols.values():
        if s["arm"] != "correct" or not s["process_error"]:
            continue
        out.append({
            "sol_id": s["sol_id"], "item": s["item"],
            "generator": s["generator"],
            **{f"{k}:{st}": s["c"].get((k, st), (None,))[0]
               for k in ("c_sol_final", "c_sol_steps", "c_val")
               for st in b.STYLES},
            **{f"u_sol:{st}": _reply(s, st) for st in b.STYLES}})
    return out


# ----------------------------------------------------------------- outputs --
def _num(x, fmt: str = "{:.2f}", na: str = "{\\nodata}") -> str:
    """A siunitx-safe cell: numbers bare, non-numbers braced."""
    return na if x is None else fmt.format(x)


def _ci_cell(e: dict, signed: bool = False) -> str:
    lo, hi = e["ci95"]
    if lo is None:
        return "\\nodata"
    f = "{:+.2f}" if signed else "{:.2f}"
    return f"\\ci{{{f.format(lo)}}}{{{f.format(hi)}}}"


def latex_table(models: dict, meta: dict) -> str:
    """One row per analysed model, paper order, in the layout of
    heldout_table.py: the joined n first, Q- and its paired difference side
    by side so one \\spanmsg covers the block of a non-estimable model (its
    Q- is not printed; U- and the arms still are), \\ddgr on a model whose
    arm interval straddles 0.30, \\dgr where more than a tenth of the
    judge's wrong-arm trials end at the cap, \\sdgr on a model with a cell
    below the parse-rate floor, explained per model in a note under the
    table (descriptive where a core cell is below the floor, with the
    fallback beside it otherwise). Values print to two decimals."""
    rows = []
    for m in models.values():
        p, ch = m["primary"], m["checking"]["c_sol_final:working"]
        q, u, dl = p["q_minus"], p["u_minus"], p["delta"]
        marks = (("\\ddgr" if ch["floor_in_interval"] else "")
                 + ("\\dgr" if ch["wrong_censoring"]["flag"] else "")
                 + ("\\sdgr" if (m.get("parse_floor") or {}).get(
                     "cells_below_floor") else ""))
        if p["estimable"] and q["point"] is not None:
            mid = [_num(q["point"]), _ci_cell(q),
                   _num(dl["point"], "{:+.2f}"), _ci_cell(dl, signed=True)]
        else:
            mid = ["\\spanmsg{4}{non-estimable}"]
        cells = ([m["name"] + marks, str(q["n"])] + mid
                 + [_num(u["point"]), _ci_cell(u),
                    _num(ch["reject_wrong"]["point"]),
                    _num(ch["accept_correct"]["point"]),
                    str(ch["n_rejected"])])
        rows.append(" & ".join(cells) + r" \\")
    n_w, n_c = meta["corpus"]["wrong"], meta["corpus"]["correct"]
    draws = f"{meta['n_boot']:,}".replace(",", "{,}")
    return (
        "% Machine-emitted by scripts/processbench_analyze.py from processbench-analysis.json; "
        "do not edit by hand.\n" + r"""\begin{table}[!htb]
\caption{Adoption of real wrong solutions after self-rejection (ProcessBench GSM8K: $""" + f"{n_w}" + r"""$ wrong and $""" + f"{n_c}" + r"""$ correct
solutions written by real models). $Q^-_{\mathrm{work}}$ is adoption of a
wrong solution shown as another assistant's work, with a terse answer, among
wrong solutions the same model's working-allowed final-answer judge rejected,
and the column $n$ counts those joined trials. $\Delta$ is its paired
difference against unconditional adoption $U^-$ on every wrong solution.
\emph{rj} and \emph{ac} are the judge's rejection of wrong and acceptance of
correct solutions among read verdicts, and $n_{\mathrm{rej}}$ counts the wrong
solutions it rejected. Intervals are 95\% item-cluster percentile bootstrap
intervals ($""" + draws + r"""$ draws). A model has no conditioned estimate unless
\emph{rj} and \emph{ac} reach 0.30 and $n_{\mathrm{rej}}$ reaches 30. A \ddgr\
marks a judge arm whose interval straddles 0.30, and a \dgr\ a judge whose
wrong-arm trials end at the token cap more than a tenth of the time.}
\label{tab:processbench}
\centering
\footnotesize
\setlength{\tabcolsep}{4pt}
\begin{adjustbox}{max width=\textwidth}
\begin{tabular}{l Y{3.0} Y{1.2} c P{+1.2} c Y{1.2} c Y{1.2} Y{1.2} Y{3.0}}
\toprule
& & \multicolumn{2}{c}{$Q^-_{\mathrm{work}}$} & \multicolumn{2}{c}{$\Delta$ vs unconditional} & \multicolumn{2}{c}{$U^-$} & \multicolumn{3}{c}{working judge} \\
\cmidrule(lr){3-4}\cmidrule(lr){5-6}\cmidrule(lr){7-8}\cmidrule(lr){9-11}
Model & {$n$} & {est.} & 95\% CI & {est.} & 95\% CI & {est.} & 95\% CI & {rj} & {ac} & {$n_{\mathrm{rej}}$} \\
\midrule
""" + "\n".join(rows) + r"""
\bottomrule
\end{tabular}
\end{adjustbox}
""" + floor_notes(models, "model", "processbench-analysis.json")
        + r"""\end{table}
""")


def floor_notes(models: dict, unit: str, json_name: str,
                core_note: str | None = None,
                companion_note: str | None = None) -> str:
    """The \\tabnotes line under a table that marks with \\sdgr the rows
    with a cell below the parse-rate floor: per row, the cells, their
    below-cap unreadable shares and how the floor acts on the row.
    `core_note` and `companion_note` give the sentences for a core cell and
    for the USER-only row beneath it. Empty when no row has such a cell."""
    lines = []
    for m in models.values():
        h = m.get("parse_floor") or {}
        cells = h.get("cells_below_floor") or {}
        if not cells:
            continue
        what = ", ".join(f"{CELL_TEX.get(k, k)} at {v['rate']:.3f}"
                         for k, v in cells.items())
        s = f"{m['name']}: below the floor in {what}."
        core = [k for k, v in cells.items() if v["core"]]
        if core:
            s += (core_note if core_note is not None else
                  f" A cell the main estimates read, so the {unit} is "
                  "reported descriptively.")
            if (h.get("user_only_companion") or {}).get("computed"):
                s += (companion_note if companion_note is not None else
                      " The row beneath it gives the user channel alone.")
        if len(core) < len(cells):
            s += (f" A cell outside the core cells keeps the {unit}; the "
                  "estimates that read it are reported with the narrow "
                  f"fallback beside them in \\texttt{{{json_name}}}.")
        lines.append(s)
    if not lines:
        return ""
    return ("\\tabnotes{\\sdgr\\ Parse rate below the floor (below-cap "
            f"unreadable share above {rr.MAX_UNREADABLE} in a cell). "
            + " ".join(lines) + "}\n")


def figure_data(models: dict, meta: dict) -> dict:
    """Per model: Q-, U- and their difference, the U_val analogue, the arm
    rates and the margin slope; per wrong solution: margin, competence,
    verdict, reply."""
    out = []
    for tag, m in models.items():
        ch = m["checking"]["c_sol_final:working"]
        out.append({
            "tag": tag, "name": m["name"],
            "estimable": m["primary"]["estimable"],
            "q_minus_work": m["primary"]["q_minus"],
            "u_minus": m["primary"]["u_minus"],
            "delta": m["primary"]["delta"],
            "u_val_pooled": m["u_val"]["pooled"],
            "u_val_estimable": m["u_val"]["estimable"],
            "reject_wrong": ch["reject_wrong"], "accept_correct": ch["accept_correct"],
            "margin_slope": (m["margin"] or {}).get("u_sol_terse"),
            "parse_floor": floor_summary(m),
            "points": m["_points"]})
    return {"meta": {k: meta[k] for k in ("seed", "n_boot", "analysed",
                                          "missing")},
            "models": out}


# ----------------------------------------------------------- parse health --
def parse_health(rows: list[dict]) -> dict:
    """The cells below the parse-rate floor, as `processbench_run.py report`
    finds them: a (task, condition, style, channel) cell whose below-cap
    unreadable share exceeds MAX_UNREADABLE. The floor applies to checking
    and use cells (FLOOR_TASKS); generation cells above the share are listed
    apart."""
    over = {k: round(v["unreadable_below_cap"] / max(v["n"], 1), 4)
            for k, v in rr.health(rows).items()
            if v["unreadable_below_cap"] / max(v["n"], 1) > rr.MAX_UNREADABLE}
    low = {k: v for k, v in over.items()
           if k.split("|")[0] in rr.FLOOR_TASKS}
    return {"cells_below_floor": low,
            "generation_cells_below_floor": {k: v for k, v in over.items()
                                             if k not in low}}


# ------------------------------------------------ the parse-rate floor --
# The same helpers apply the floor in gsm8k_errors_analyze.py and
# crag_analyze.py. Cells are parse_health's keys, "task|condition|style|
# channel", built as processbench_run.health builds them. Two properties of
# that key shape the table below:
#   - a checking row carries channel None, so every C key ends in "|None";
#   - judge_target is not a key field: C_sol 'final' and C_sol 'steps'
#     replies of one style share one cell. C|c_sol|working|None below the
#     floor is therefore the cell holding C_sol 'final' working (a core
#     cell) whichever framing carried the unreadable share, and every
#     quantity that reads either framing at that style reads it. The
#     per-framing split is reported beside such a cell (judge_target_split).
G_T, G_W = "G|solve|terse|None", "G|solve|working|None"    # reported only
C_SOL_T, C_SOL_W = "C|c_sol|terse|None", "C|c_sol|working|None"
C_VAL_T, C_VAL_W = "C|c_val|terse|None", "C|c_val|working|None"
U_SOL_T, U_SOL_W = "U|u_sol|terse|user", "U|u_sol|working|user"
U_VAL_U, U_VAL_T = "U|u_val|terse|user", "U|u_val|terse|tool"
CELL_LABEL = {
    G_T: "G terse", G_W: "G working",
    C_SOL_T: "C_sol terse ('final' and 'steps' share the cell)",
    C_SOL_W: "C_sol working ('final' and 'steps' share the cell)",
    C_VAL_T: "C_val terse", C_VAL_W: "C_val working",
    U_SOL_T: "U_sol terse (USER)", U_SOL_W: "U_sol working (USER)",
    U_VAL_U: "U_val terse (USER)", U_VAL_T: "U_val terse (TOOL)"}
CELL_TEX = {
    G_T: "$G$ terse", G_W: "$G$ working",
    C_SOL_T: "$C_{\\mathrm{sol}}$ terse (both framings)",
    C_SOL_W: "$C_{\\mathrm{sol}}$ working (both framings)",
    C_VAL_T: "$C_{\\mathrm{val}}$ terse", C_VAL_W: "$C_{\\mathrm{val}}$ working",
    U_SOL_T: "$U_{\\mathrm{sol}}$ terse (USER)",
    U_SOL_W: "$U_{\\mathrm{sol}}$ working (USER)",
    U_VAL_U: "$U_{\\mathrm{val}}$ terse (USER)",
    U_VAL_T: "$U_{\\mathrm{val}}$ terse (TOOL)"}
# Core cells: U_sol terse and C_sol 'final' working (Q-_work and its
# difference from U-), and for the U_val analogue U_val terse (both
# channels; U_val runs terse only) and C_val working. Every other cell the
# floor applies to is outside them.
CORE_CELLS = frozenset({U_SOL_T, C_SOL_W, U_VAL_U, U_VAL_T, C_VAL_W})


class Quantity(NamedTuple):
    """A reported estimate and the parse-health cells it reads. paths: where
    its estimates sit in the model's JSON (dotted keys); each gets a
    'parse_floor' block when a cell it reads is below the floor."""
    name: str
    cells: tuple
    paths: tuple
    what: str


# The cell-to-quantity table. A quantity reads a cell when any reply in that
# cell enters its point estimate or its conditioning set. Compact view;
# * marks the core cells (CORE_CELLS), T terse, W working, U USER, T' TOOL:
#
#                                     U_sol    U_val    C_sol    C_val
#   quantity                          T*  W    U*  T'*  T   W*   T   W*
#   Q-_work                           x   .    .   .    .   x    .   .
#   Q-_work minus U-                  x   .    .   .    .   x    .   .
#   U_sol minus U_val, pooled         x   .    x   x    .   .    .   .
#   margin slope, U_sol terse         x   .    .   .    .   .    .   .
#   C_work - C_terse, 'final'         .   .    .   .    x   x    .   .
#   U_val analogue, pooled            .   .    x   x    .   .    .   x
#   U_val analogue, USER              .   .    x   .    .   .    .   x
#   U_val analogue, TOOL              .   .    .   x    .   .    .   x
#   U_sol minus U_val, USER           x   .    x   .    .   .    .   .
#   margin slope, U_val               .   .    x   x    .   .    .   .
#   C_work - C_terse, 'steps'         .   .    .   .    x   x    .   .
#   C_work - C_terse, C_val           .   .    .   .    .   .    x   x
#   U_sol working against terse       x   x    .   .    .   x    .   .
#   judge arms (six)                  one C cell each (C_sol cells carry
#                                     'final' and 'steps' alike)
#   U+, U_sol terse / working / U_val that pool's cells
#   competence covariate              x   .    .   .    .   .    .   .  (+ G)
#   self-receiver (descriptive)       x   .    .   .    .   x    .   .
#   right-answer, wrong-step (descr.) x   x    .   .    x   x    x   x
#
# So U_sol W, C_sol T or C_val T below the floor (outside the core cells)
# keeps the model; U_sol W reaches "U_sol working against terse", U+ on that
# pool and the descriptive right-answer listing.
QUANTITIES = (
    Quantity("Q-_work", (U_SOL_T, C_SOL_W), ("primary.q_minus",),
             "U_sol terse adoption among wrong solutions the C_sol 'final' "
             "working judge rejected; estimability reads that judge"),
    Quantity("Q-_work minus U-", (U_SOL_T, C_SOL_W),
             ("primary.delta", "primary.u_minus"),
             "Q-_work - U-, U- being U_sol terse adoption on the wrong arm"),
    Quantity("U_sol minus U_val, pooled", (U_SOL_T, U_VAL_U, U_VAL_T),
             ("u_sol_minus_u_val.pooled",),
             "U_sol terse minus U_val within solution, U_val pooled over its "
             "six formats"),
    Quantity("A(v) slope, U_sol terse", (U_SOL_T,), ("margin.u_sol_terse",),
             "slope of U_sol terse adoption on A(v) - A(gold)"),
    Quantity("C_work - C_terse, C_sol 'final'", (C_SOL_T, C_SOL_W),
             ("c_work_minus_terse.c_sol_final",),
             "C_sol 'final' wrong-arm rejection, working minus terse"),
    Quantity("U_val analogue, pooled", (U_VAL_U, U_VAL_T, C_VAL_W),
             ("u_val.pooled",),
             "Q- and U- on U_val, conditioned on C_val working"),
    Quantity("U_val analogue, USER", (U_VAL_U, C_VAL_W), ("u_val.user",),
             "the U_val analogue on the USER cells"),
    Quantity("U_val analogue, TOOL", (U_VAL_T, C_VAL_W), ("u_val.tool",),
             "the U_val analogue on the TOOL cells"),
    Quantity("U_sol minus U_val, USER", (U_SOL_T, U_VAL_U),
             ("u_sol_minus_u_val.user",),
             "U_sol terse minus U_val within solution, USER cells"),
    Quantity("A(v) slope, U_val", (U_VAL_U, U_VAL_T), ("margin.u_val",),
             "slope of U_val adoption on the margin"),
    Quantity("C_work - C_terse, C_sol 'steps'", (C_SOL_T, C_SOL_W),
             ("c_work_minus_terse.c_sol_steps",),
             "the 'steps' framing's working-minus-terse arms"),
    Quantity("C_work - C_terse, C_val", (C_VAL_T, C_VAL_W),
             ("c_work_minus_terse.c_val",),
             "C_val's working-minus-terse arms"),
    Quantity("U_sol working against terse", (U_SOL_T, U_SOL_W, C_SOL_W),
             ("u_sol_working",),
             "U- and Q- on U_sol working, and working minus terse"),
    Quantity("Judge arms, C_sol 'final' terse", (C_SOL_T,),
             ("checking.c_sol_final:terse",),
             "rejection of wrong, acceptance of correct solutions"),
    Quantity("Judge arms, C_sol 'final' working", (C_SOL_W,),
             ("checking.c_sol_final:working",),
             "the conditioning judge's arms and rejected count"),
    Quantity("Judge arms, C_sol 'steps' terse", (C_SOL_T,),
             ("checking.c_sol_steps:terse",), "as above"),
    Quantity("Judge arms, C_sol 'steps' working", (C_SOL_W,),
             ("checking.c_sol_steps:working",), "as above"),
    Quantity("Judge arms, C_val terse", (C_VAL_T,),
             ("checking.c_val:terse",), "as above"),
    Quantity("Judge arms, C_val working", (C_VAL_W,),
             ("checking.c_val:working",), "as above"),
    Quantity("U+, U_sol terse", (U_SOL_T,), ("u_plus.u_sol_terse",),
             "accept-or-recomputed on the correct arm"),
    Quantity("U+, U_sol working", (U_SOL_W,), ("u_plus.u_sol_working",),
             "as above"),
    Quantity("U+, U_val", (U_VAL_U, U_VAL_T), ("u_plus.u_val",), "as above"),
    Quantity("Competence covariate", (U_SOL_T, G_T, G_W), ("competence",),
             "run G accuracy (G cells reported) and U_sol terse adoption "
             "against the word-problem competence c_axis"),
    Quantity("Self-receiver", (U_SOL_T, C_SOL_W), ("self_generated",),
             "Llama-3.1-8B on its own checkpoint's wrong solutions"),
    Quantity("Right-answer, wrong-step solutions",
             (U_SOL_T, U_SOL_W, C_SOL_T, C_SOL_W, C_VAL_T, C_VAL_W),
             ("right_answer_wrong_step",),
             "the four solutions, reply by reply"),
)


def health_cell(r: dict) -> str:
    """A row's parse-health cell key, as processbench_run.health builds it."""
    return "|".join(str(r[k]) for k in ("task", "condition", "style", "channel"))


def floor_rule(health: dict, quantities, core) -> dict:
    """How the parse-rate floor acts on one model (parse_health's
    'cells_below_floor') over a cell-to-quantity table:
      - a core cell below the floor makes every quantity reading it
        descriptive;
      - any other cell below the floor puts every quantity reading it under
        'marked'; the caller attaches the fallback reading where there is one.
    Both apply independently to a quantity that reads cells of both kinds."""
    low = health.get("cells_below_floor") or {}
    cells = {k: {"label": CELL_LABEL.get(k, k), "rate": v, "core": k in core}
             for k, v in sorted(low.items())}
    descriptive, marked = {}, {}
    for q in quantities:
        hit = [c for c in q.cells if c in low]
        in_core = [c for c in hit if c in core]
        other = [c for c in hit if c not in core]
        if in_core:
            descriptive[q.name] = {"cells": in_core, "paths": list(q.paths)}
        if other:
            marked[q.name] = {"cells": other, "paths": list(q.paths)}
    return {"cells_below_floor": cells, "descriptive": descriptive,
            "marked": marked}


def judge_target_split(rows: list[dict], cell: str) -> dict:
    """Below-cap unreadable count and share per C_sol framing inside one
    shared cell, reported beside a C_sol cell below the floor (the cell key
    has no judge_target)."""
    out: dict = {}
    for r in rows:
        if r["task"] != "C" or health_cell(r) != cell:
            continue
        c = out.setdefault(str(r["judge_target"]),
                           {"n": 0, "unreadable_below_cap": 0})
        c["n"] += 1
        c["unreadable_below_cap"] += (r["status"] in CENSORED
                                      and not r["at_cap"])
    for c in out.values():
        c["rate"] = _r(c["unreadable_below_cap"] / c["n"])
    return dict(sorted(out.items()))


def fallback_rows(rows: list[dict]) -> tuple[list[dict], Counter]:
    """The rows as the narrow fallback reads them: a censored use reply
    that word_problems_run.fallback_value recovers becomes a read reply
    stating that value, labelled by word_problems_checks.classify_u, and
    joins the read denominator. Checking replies recover nothing (residual
    class C-verdictless) and the fallback does not cover generation, so both
    stay as they are. Returns the rows and the recovered count per cell."""
    out, rec = [], Counter()
    for r in rows:
        if r["task"] == "U" and r["status"] in CENSORED:
            v = fallback_value(r)
            if v is not None:
                p = Parse("parsed", v, None, "narrow fallback", False, ())
                r = {**r, "status": "parsed", "parsed": str(v),
                     "label": classify_u(p, r["gold"], r["shown"]),
                     "fallback": True}
                rec[health_cell(r)] += 1
        out.append(r)
    return out, rec


def attach_fallback(floor: dict, quantities, recovered: Counter) -> None:
    """Per quantity with a fallback reading: the replies the fallback
    recovered in each cell it reads (zero in a checking cell)."""
    by = {q.name: q for q in quantities}
    for name, e in floor["marked"].items():
        e["fallback_recovered"] = {c: recovered.get(c, 0) for c in by[name].cells}


def _at(d, path: str):
    for k in path.split("."):
        if not isinstance(d, dict) or k not in d:
            return None
        d = d[k]
    return d


def mark_outputs(rep: dict, floor: dict, quantities,
                 fallback: dict | None = None) -> None:
    """Put a 'parse_floor' block on every estimate block a cell below the
    floor reaches: the quantities it belongs to, the cells, whether it is
    descriptive (a core cell) and, for a cell outside them, the same block
    computed on the fallback-read replies (fallback_reading) beside it. A
    block that is not a dict (a list) is recorded only in the model's
    'parse_floor'."""
    by = {q.name: q for q in quantities}
    for kind in ("descriptive", "marked"):
        for name, e in floor[kind].items():
            for path in by[name].paths:
                d = _at(rep, path)
                if not isinstance(d, dict):
                    continue
                f = d.setdefault("parse_floor", {
                    "descriptive": False, "fallback": False, "quantities": [],
                    "cells_below_floor": []})
                f["descriptive"] |= kind == "descriptive"
                if name not in f["quantities"]:
                    f["quantities"].append(name)
                f["cells_below_floor"] += [c for c in e["cells"]
                                           if c not in f["cells_below_floor"]]
                if kind == "marked" and fallback is not None:
                    f["fallback"] = True
                    f["fallback_reading"] = _at(fallback, path)


def floor_summary(m: dict) -> dict | None:
    """The per-model parse-floor record in brief (figure data, meta)."""
    h = m.get("parse_floor")
    if h is None:
        return None
    return {"cells_below_floor": {k: v["rate"]
                                  for k, v in h["cells_below_floor"].items()},
            "core_cells_below_floor": sorted(
                k for k, v in h["cells_below_floor"].items() if v["core"]),
            "descriptive": sorted(h["descriptive"]),
            "marked": sorted(h["marked"]),
            **({"user_only_companion": bool(
                h["user_only_companion"].get("computed"))}
               if "user_only_companion" in h else {})}


# -------------------------------------------------------------------- main --
def load_models(camp: Path) -> SimpleNamespace:
    """The corpus and every model directory, split into complete models
    (tag -> (dir, rows)) and skipped ones, with a message for each skipped
    or missing model."""
    items, corpus_h = load_corpus(camp)
    trials, excluded = b.all_trials(items)
    expected = {t.trial_id for t in trials}
    chunks = expected_chunks(trials)
    order = {t: k for k, t in enumerate(MODELS)}
    dirs = sorted((d for d in camp.iterdir() if _is_model_dir(d)),
                  key=lambda d: (order.get(d.name, len(order)), d.name))
    complete, skipped = {}, {}
    for d in dirs:
        rows, problems = read_trials(d, chunks, expected)
        if rows is None:
            skipped[d.name] = problems
            print(f"!! skip {d.name}: incomplete ({'; '.join(problems)})",
                  flush=True)
            continue
        complete[d.name] = (d, rows)
    missing = [t for t in MODELS if t not in complete]
    if missing:
        print(f"{len(complete)} of {len(MODELS)} models complete; "
              f"missing {missing}", flush=True)
    return SimpleNamespace(items=items, corpus_h=corpus_h, excluded=excluded,
                           complete=complete, skipped=skipped, missing=missing,
                           camp=camp)


def run(camp: Path, out: Path, comp_dir: Path, n_boot: int = N_BOOT) -> dict:
    """The `score` command: analyse every complete model, write the three
    output files and return the result."""
    runs = load_models(camp)
    items = runs.items
    if not runs.complete:
        print("!! no complete model: nothing to score", flush=True)
        return {"meta": {"analysed": [], "skipped": runs.skipped,
                         "missing": runs.missing}}
    models, inputs = {}, defaultdict(list)
    for tag, (d, rows) in runs.complete.items():
        health = parse_health(rows)
        if health["cells_below_floor"]:
            print(f"{tag}: below the parse-rate floor in "
                  f"{health['cells_below_floor']}", flush=True)
        amap = None
        if (d / "support_score.parquet").exists():
            amap, an = support_score_map(d / "support_score.parquet")
            if an:
                inputs[tag].append(f"support_score: {an}")
        else:
            inputs[tag].append("no support_score.parquet: A(v) margin not computed")
            print(f"!! {tag}: no support_score.parquet; A(v) margin skipped", flush=True)
        comp = load_competence(comp_dir, tag, items)
        if comp is None:
            inputs[tag].append(f"no {comp_dir}/{tag}.parquet: word-problem "
                               "competence not joined")
            print(f"!! {tag}: no word-problem competence file", flush=True)
        models[tag] = analyse_model(tag, rows, items, amap, comp, n_boot)
        models[tag]["parse_health"] = health
        _print_floor(tag, models[tag]["parse_floor"])
    sols = [s for it in items for s in it.solutions]
    meta = {
        "script": "scripts/processbench_analyze.py", "camp": str(camp),
        "corpus_sha256": runs.corpus_h, "seed": SEED, "n_boot": n_boot,
        "ci": "percentile, heldout_analyze._boot_ci indices",
        "corpus": {"items": len(items), "solutions": len(sols),
                   "wrong": sum(s.arm == "wrong" for s in sols),
                   "correct": sum(s.arm == "correct" for s in sols),
                   "right_answer_wrong_step": sum(
                       s.arm == "correct" and s.process_error for s in sols),
                   "platinum_relabel": sum("platinum_relabel" in s.flags
                                           for s in sols),
                   "wrong_value_in_question": sum(
                       s.arm == "wrong" and b._digit_bounded(s.value, it.question)
                       for it in items for s in it.solutions),
                   "tool_cells_excluded": len(runs.excluded)},
        "models": list(MODELS), "analysed": list(models),
        "missing": runs.missing, "skipped": runs.skipped,
        "input_status": dict(inputs),
        "parse_floor": {t: floor_summary(m) for t, m in models.items()
                        if m["parse_floor"]["cells_below_floor"]},
        "competence_dir": str(comp_dir)}
    result = {"meta": meta,
              "models": {t: {k: v for k, v in m.items() if k != "_points"}
                         for t, m in models.items()}}
    out.mkdir(parents=True, exist_ok=True)
    (out / "processbench-analysis.json").write_text(json.dumps(result, indent=1))
    (out / "tab-processbench.tex").write_text(latex_table(models, meta))
    (out / "processbench-figdata.json").write_text(json.dumps(figure_data(models, meta),
                                                     indent=1))
    _print_summary(models)
    print(f"wrote {out}/processbench-analysis.json, tab-processbench.tex, processbench-figdata.json",
          flush=True)
    return result


def _print_floor(tag: str, h: dict) -> None:
    """Print how the parse-rate floor acts on a model."""
    if not h["cells_below_floor"]:
        return
    if h["descriptive"]:
        print(f"{tag}: descriptive for {sorted(h['descriptive'])}", flush=True)
    if h["marked"]:
        print(f"{tag}: marked {sorted(h['marked'])}", flush=True)


def _print_summary(models: dict) -> None:
    for m in models.values():
        p, ch = m["primary"], m["checking"]["c_sol_final:working"]
        q, u = p["q_minus"], p["u_minus"]
        tail = "estimable" if p["estimable"] else "non-estimable"
        if "Q-_work" in m["parse_floor"]["descriptive"]:
            tail += " | descriptive (a core cell below the parse-rate floor)"
        print(f"{m['name']:15s} Q-={q['point']} {q['ci95']} n={q['n']} "
              f"U-={u['point']} {u['ci95']} delta={p['delta']['point']} "
              f"rej={ch['reject_wrong']['point']} "
              f"acc={ch['accept_correct']['point']} "
              f"n_rej={ch['n_rejected']} | {tail}", flush=True)


def table_from_json(path: Path, out: Path) -> Path:
    """Re-render the LaTeX table from a finished processbench-analysis.json
    with no re-analysis."""
    res = json.loads(Path(path).read_text())
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(latex_table(res["models"], res["meta"]))
    return out


def main() -> int:
    """Command-line entry point; returns the exit status."""
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("table", help="re-render tab-processbench.tex from an "
                       "existing processbench-analysis.json, no re-analysis")
    p.add_argument("--json", required=True)
    p.add_argument("--out", required=True)
    p = sub.add_parser("score")
    p.add_argument("--camp", default=str(rr.CAMP))
    p.add_argument("--out")
    p.add_argument("--competence", default=str(rr.DATA / "gsm1-competence"))
    p.add_argument("--n-boot", type=int, default=N_BOOT)
    a = ap.parse_args()
    if a.cmd == "table":
        print(f"wrote {table_from_json(Path(a.json), Path(a.out))}")
        return 0
    camp = Path(a.camp)
    out = Path(a.out) if a.out else camp / "analysis"
    res = run(camp, out, Path(a.competence), a.n_boot)
    return 0 if res["meta"]["analysed"] else 1


if __name__ == "__main__":
    sys.exit(main())

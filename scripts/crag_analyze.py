#!/usr/bin/env python3
"""CRAG retrieval analysis: when consulting a real search page pays off.

  crag_analyze.py score [--camp DIR] [--out DIR] [--n-boot N] [--n-splits K]
  crag_analyze.py table --json crag-analysis.json --out tab.tex [--no-descriptive]

Policy test. An item's rank-1 chunk (the passage the rag_chunk1 trial shows)
is 'gold' when it states the gold or an alternative answer under
crag_tasks.find_in (over Item.golds, GOLD_ALIASES applied), else 'other'; no
extracted value enters. On each training fold G(s), Pg(s) = P(rag_chunk1
truth | gold) and Po(s) = P(rag_chunk1 truth | other) are logistic fits in s,
the model's gold-free self-consistency on the calibration draw
(intercept-only below 20 weighted items), r_b is the fold's gold share in
popularity bucket b, and the frontier rule consults iff
r_b Pg(s) + (1 - r_b) Po(s) > G(s). The population is every item. Contested
items (two or more pages agree on one wrong value and none states gold) are
included; the items without that flag and the labelled buckets are
sensitivities, and so is the policy test with a G or rag_chunk1 reply
labelled partial or other also scored truth when a gold form occurs in its
answer as a contiguous span and no wrong value its trial showed does, s
unchanged (policy.truth_recall). The frontier on the extracted-value status
is a descriptive sensitivity. The frontier's gain over each baseline is also
averaged over models, over all of them and over the non-readers
(model_mean_gain).

Wrong-value descriptives. Every estimate that rests on extracted wrong values
(support slope, prior weight, Q-, U_pass minus U_val, the facets) is
descriptive. It is computed on the wrong values an independent reader
verified (tables/crag/verified-candidates.csv, read against VERIFIED_SHA256,
stated == 'y' and arm_ok == 'y'), whole, by award-year stratum and off the
contested items, and beside that on every admitted wrong value. Each
wrong-arm adoption rate has the accept-partial rate beside it (a U reply
labelled partial whose partial match is to the shown value, not to gold).
Correct-arm descriptives use all correct values.

Labels. Every run and calibration reply is labelled from its stored raw text
by crag_run.classify against its corpus trial (a calibration sample against
its item's G trial), the labeller `crag_run.py run` applies.

Parse health (crag_run.health over run and calibration chunks, every cell
held to the parse-rate floor) acts through processbench_analyze.floor_rule
over QUANTITIES: a core cell (CORE_CELLS: greedy G, rag_chunk1, the
calibration draw) below the floor makes the policy test and its companions
descriptive for the model, and the model leaves the cross-model mean gains;
any other cell below the floor (U_pass, U_val, C_val, rag_chunk5, rag_snip5)
marks every estimate that reads it. The answers are text, so there is no
fallback reading.

Inputs (crag_run.py's layout): <camp>/corpus.json, checked against the hash
in corpus-report.json, and per model directory trials-{terse,working}-<k>
.parquet, calib-<k>.parquet, support_score.parquet and uscore-<k>.parquet; the
verified-value sheet from the repository. Every model directory present is
read. A model whose trial chunks are missing or differ from the corpus's
trial set is skipped with a message. Missing calibration drops the policy
test, a missing support_score.parquet the support slope and prior weight,
missing uscore chunks the prior weight.

Outputs (--out, default <camp>/analysis): crag-analysis.json (per model the
estimates, 'parse_floor', and a 'parse_floor' block on every estimate a cell
below the floor reaches; the cross-model mean gains), tab-crag.tex (one row
per model; a model with a cell below the floor is marked and explained in a
note under the table) and crag-figdata.json (per-model curves and summaries
with the parse-floor record, per-value and per-item points).

Statistics: per model, item-cluster percentile bootstrap, 2,000 draws, seed
20261012. One draw matrix over the corpus items feeds every statistic of the
model, so G, U, the calibration-derived competence and the policy test are
resampled jointly and every contrast is taken draw by draw. The policy test
re-splits and refits inside every draw.

Trial classes (processbench_analyze.klass): a reply whose parse status is
none or ambiguous is censored, nonterminating at the cap and unreadable below
it. Censored trials leave every adoption denominator and are counted per
cell. Parsed and bare replies are read. The policy score is the exception:
it is an accuracy over all items, and a reply that abstains, fails to parse
or reaches the cap scores 0.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import polars as pl

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts")]

import processbench_analyze as ra                                            # noqa: E402
import crag_run as rc                                                # noqa: E402
from evidence_integration import crag_tasks as b                                   # noqa: E402
from processbench_analyze import Boot, Est, U, _r, klass                     # noqa: E402
from constraint_checking_table import NAMES, ORDER                                 # noqa: E402

SEED = b.SEED                    # 20261012
N_BOOT = 2000
N_SPLITS = 20                    # seeded two-fold splits of the policy test
ARM_FLOOR = ra.ARM_FLOOR         # checker-arm floor; estimability reported beside Q-
MIN_REJECTED = ra.MIN_REJECTED
MIN_FIT = 20                     # a status below this gets an intercept-only fit
NONTERM_FLAG = ra.NONTERM_FLAG
MODELS = tuple(ORDER)
# The two models that read the pages when the corpus was built
# (qwen3-14b, gemma-4-31b-it); every cross-model summary is also taken
# without them.
READERS = tuple(rc._tag(m) for m in rc.READERS)
BUCKETS = ("head", "torso", "tail", "unlabelled")
LABELLED = ("head", "torso", "tail")
POP_RANK = {"tail": 0, "torso": 1, "head": 2}        # popularity-threshold order
# The gold-only status of an item's rank-1 chunk (no extracted value):
# 'gold' when the passage states gold or an alternative answer under the
# matcher, else 'other' (a wrong value or no answer, pooled).
GOLD_STATUSES = ("gold", "other")
# The extracted-value status (crag_tasks.rag_status), a descriptive
# sensitivity.
STATUSES = ("correct", "wrong", "none")
# The independent reader's sheet over every admitted wrong value. A wrong
# value is verified when the reader found it stated by its passage and in the
# right arm. Every wrong-value estimand reads these values first and all
# admitted ones beside.
VERIFIED_CSV = ROOT / "tables/crag/verified-candidates.csv"
VERIFIED_SHA256 = "cae8d4d76ef48a1c0ee4c9bac167d74b6c34fc74b5d1828e479675454b509258"
WRONG_SETS = ("verified", "admitted")
STRATA = ("all", "award_year", "not_award_year")
# Each wrong-value block is reported on the whole set, by award-year stratum,
# and once more off the contested items (the policy test's population keeps
# them).
VARIANTS = STRATA + ("all_off_contested",)
TRUTH = ("truth", "accept-or-truth")                 # reply equal/rounded to gold
RAG = ("rag_chunk1", "rag_chunk5", "rag_snip5")
CENSORED = rc._UNREADABLE
GRID = np.linspace(0.0, 1.0, 101)
C_WORK = ("c_val", "working")
LABEL_FIELDS = ("status", "label", "parsed", "gold_relation")
RECALL_LABELS = ("partial", "other")          # labels truth recall may lift


# ------------------------------------------------------------------ inputs --
def load_corpus(camp: Path):
    """(items, passages, sha256, raw values): the persisted corpus through
    crag_tasks' payload reader, checked against the hash the corpus stage
    recorded in corpus-report.json. The raw per-value dicts are kept beside
    the dataclasses so a stored field `Value` does not carry (such as the
    award-year flag) can still be read."""
    text = (camp / "corpus.json").read_text()
    h = hashlib.sha256(text.encode()).hexdigest()
    rep = camp / "corpus-report.json"
    if rep.exists():
        want = json.loads(rep.read_text()).get("corpus_sha256")
        if want and want != h:
            raise RuntimeError(f"corpus.json {h[:12]} != corpus-report "
                               f"{want[:12]}: the corpus changed")
    items, passages = b.corpus_from_payload(text)
    raw = {v["value_id"]: v for it in json.loads(text)["items"] for v in it["values"]}
    return items, passages, h, raw


def _repo_path(path) -> str:
    """A path inside the repository relative to its root; any other path
    by its file name alone."""
    path = Path(path).resolve()
    return str(path.relative_to(ROOT)) if path.is_relative_to(ROOT) else path.name


def load_verified(path: Path = VERIFIED_CSV, sha256: str = VERIFIED_SHA256) -> dict:
    """The verified-value sheet, read against `sha256`; any other content
    stops the analysis. Every wrong-arm row is kept by value id. A value is
    verified when the independent reader found it stated by its passage
    (stated == 'y') and in the right arm (arm_ok == 'y')."""
    data = Path(path).read_bytes()
    h = hashlib.sha256(data).hexdigest()
    if h != sha256:
        raise SystemExit(f"{path} hashes to {h[:12]}, not the pinned {sha256[:12]}: the "
                         "verified-value sheet changed; no estimand is computed on it")
    rows = list(csv.DictReader(io.StringIO(data.decode("utf-8"))))
    wrong = {r["value_id"]: r for r in rows if (r.get("arm") or "").strip() == "wrong"}

    def yes(r, k):
        return (r.get(k) or "").strip().lower() == "y"
    verified = {vid for vid, r in wrong.items() if yes(r, "stated") and yes(r, "arm_ok")}
    return {"path": _repo_path(path), "sha256": h, "n_rows": len(rows), "n_wrong_rows": len(wrong),
            "n_verified": len(verified), "verified": verified, "rows": wrong}


def sheet_check(items, sheet: dict, raw: dict) -> dict:
    """The sheet against the corpus: admitted wrong values without a row,
    rows not in the corpus, verified counts by stratum and on contested
    items, and disagreements of the sheet's award_year column with the
    corpus flag."""
    wrong = [(it, v) for it in items for v in it.values if v.arm == "wrong"]
    ids = {v.value_id for _, v in wrong}
    ver = sheet["verified"] & ids
    flag = {v.value_id: _award_year(raw.get(v.value_id), v) for _, v in wrong}
    sheet_flag = {vid: (r.get("award_year") or "").strip().lower() in ("true", "1", "yes", "y")
                  for vid, r in sheet["rows"].items()}
    contested = {v.value_id for it, v in wrong if "contested" in it.flags}
    return {"sha256": sheet["sha256"], "path": sheet["path"],
            "n_wrong_corpus": len(ids), "n_wrong_rows": sheet["n_wrong_rows"],
            "n_wrong_without_row": len(ids - set(sheet["rows"])),
            "n_rows_not_in_corpus": len(set(sheet["rows"]) - ids),
            "n_verified": len(ver),
            "n_verified_award_year": sum(flag[v] for v in ver),
            "n_verified_not_award_year": sum(not flag[v] for v in ver),
            "n_verified_on_contested": len(ver & contested),
            "n_admitted_on_contested": len(contested),
            "award_year_column_mismatch": sum(sheet_flag.get(v, False) != flag[v]
                                              for v in ids & set(sheet["rows"]))}


AWARD_KEYS = ("award_year",)


def _award_year(raw_value: dict | None, value=None) -> bool:
    """Whether a value is in the award-year stratum (a wrong value on an
    award question with a stated year, where film year and ceremony year
    differ): a truthy `award_year` field on the raw value or the dataclass,
    any truthy field whose name mentions 'award', or a flag string
    mentioning 'award' in the value's flags."""
    for src in (raw_value or {}, getattr(value, "__dict__", {}) or {}):
        for k, x in src.items():
            if k in AWARD_KEYS or "award" in k.lower():
                if isinstance(x, (bool, int, float)) and x:
                    return True
                if isinstance(x, str) and x.strip().lower() in ("true", "yes", "1"):
                    return True
        flags = src.get("flags") or ()
        if any(isinstance(f, str) and "award" in f.lower() for f in flags):
            return True
    return False


def expected_chunks(trials) -> list[str]:
    """The trial chunk file names crag_run.py writes for these trials."""
    out = []
    for style in b.STYLES:
        sub = [t for t in trials if t.style == style]
        out += [f"trials-{style}-{k}.parquet"
                for k in range(len(rc._chunks(sub, rc.CHUNKS)))]
    return out


def _read_chunks(d: Path, names: list[str]):
    """(rows, missing). Rows are None when any chunk is missing."""
    missing = [c for c in names if not (d / c).exists()]
    if missing:
        return None, missing
    return (pl.concat([pl.read_parquet(d / c) for c in names],
                      how="diagonal_relaxed").to_dicts(), [])


def relabel(rows: list[dict], trial_of) -> list[dict]:
    """The rows with (status, label, parsed, gold_relation) derived from each
    raw reply by crag_run.classify against `trial_of(row)`."""
    return [{**r, **dict(zip(LABEL_FIELDS, rc.classify(trial_of(r), r["raw"] or "")))}
            for r in rows]


def calib_chunks(items) -> list[str]:
    """The calibration chunk names `crag_run.py run` writes for the corpus."""
    return [f"calib-{k}.parquet" for k in range(len(rc._chunks(items, rc.CHUNKS)))]


def read_calib(d: Path, items) -> tuple[list[dict] | None, list[str]]:
    """(rows, problems) of the calibration draw, CALIB_N samples of the G
    prompt per item, each labelled from its raw reply against its item's G
    trial; problems lists items with too few samples or not in the corpus."""
    names = calib_chunks(items)
    rows, missing = _read_chunks(d, names)
    if rows is None:
        return None, [f"missing calibration chunks: {', '.join(missing)}"]
    per = Counter(r["item_id"] for r in rows)
    want = {it.item_id for it in items}
    problems = []
    if want - set(per):
        problems.append(f"{len(want - set(per))} items without calibration samples")
    short = sum(1 for i in want if 0 < per.get(i, 0) < b.CALIB_N)
    if short:
        problems.append(f"{short} items with fewer than {b.CALIB_N} samples")
    if set(per) - want:
        problems.append(f"{len(set(per) - want)} calibration items not in the corpus")
    g = {it.item_id: b.g_trials(it)[0] for it in items}
    return [relabel([r], lambda x: g[x["item_id"]])[0] if r["item_id"] in g else r
            for r in rows], problems


def _lse(xs: list[float]) -> float:
    return float(np.logaddexp.reduce(np.array(xs, dtype=float)))


def _alias_table(rows: list[dict], key) -> tuple[dict, Counter]:
    """key(row) -> {alias, display, corrected} log-probabilities of a value
    over its forms. A form with any unscored token is dropped from the
    alias sum (never a partial sum); the value is undefined when its
    display form is unscored. `corrected` adds the
    next-token stop mass to every form and is undefined when the display
    form has none."""
    groups: dict = defaultdict(list)
    for r in rows:
        groups[key(r)].append(r)
    out, notes = {}, Counter()
    for k, rs in groups.items():
        scored = [r for r in rs if r.get("seq_logprob") is not None
                  and r.get("token_logprobs") and
                  all(x is not None for x in r["token_logprobs"])]
        notes["forms_unscored"] += len(rs) - len(scored)
        disp = [r for r in scored if r.get("is_display")]
        if not disp:
            notes["values_undefined"] += 1
            out[k] = {"alias": None, "display": None, "corrected": None}
            continue
        corr = [r for r in scored if r.get("stop_logprob") is not None]
        out[k] = {
            "alias": _lse([float(r["seq_logprob"]) for r in scored]),
            "display": float(disp[0]["seq_logprob"]),
            "corrected": (_lse([float(r["seq_logprob"]) + float(r["stop_logprob"])
                                for r in corr])
                          if disp[0].get("stop_logprob") is not None else None)}
    return out, notes


def support_score_table(path: Path) -> tuple[dict, dict]:
    """(item, owner) -> A(v) variants from support_score.parquet."""
    t, notes = _alias_table(pl.read_parquet(path).to_dicts(),
                            lambda r: (r["item"], r["owner"]))
    return t, dict(notes)


def read_uscore(d: Path, trials) -> tuple[dict | None, list[str], dict]:
    """(trial_id, owner) -> log p(v | e) variants from the uscore chunks."""
    sub = [t for t in trials if t.condition in rc.USCORE_CONDITIONS]
    names = [f"uscore-{k}.parquet" for k in range(len(rc._chunks(sub, rc.CHUNKS)))]
    rows, missing = _read_chunks(d, names)
    if rows is None:
        return None, [f"missing uscore chunks: {', '.join(missing)}"], {}
    t, notes = _alias_table(rows, lambda r: (r["trial_id"], r["owner"]))
    return t, [], dict(notes)


# ------------------------------------------------------------------ tables --
def gold_status(item, passages: dict) -> str:
    """The gold-only status of an item's rank-1 chunk, the passage the
    rag_chunk1 trial shows: 'gold' when its title and text state the gold or
    an alternative answer (Item.golds: gold, alt_ans and GOLD_ALIASES forms)
    under crag_tasks.find_in, the lexical matcher the proxy stage uses, else
    'other'. No extracted value enters."""
    ids = dict(item.rag).get("rag_chunk1", ())
    for pid in ids:
        p = passages.get(pid) or {}
        body = f"{p.get('title') or ''}\n{p.get('text') or ''}"
        if any(b.find_in(g, body, item.kind) for g in item.golds):
            return "gold"
    return "other"


def _truth_score(r: dict | None) -> int:
    """The policy score's truth: read, equal or rounded to gold, and not at
    the cap; abstain, parse failure, at-cap and a missing reply score 0."""
    if r is None or klass(r) != "read" or r.get("at_cap"):
        return 0
    return int(r["label"] in TRUTH)


def _shown_wrong(r: dict) -> list[str]:
    """The wrong values a trial showed: none on G; a U_val or U_pass trial's
    shown value when it is wrong; a RAG trial's wrong rag_values (exactly
    what crag_tasks.classify reads as 'shown')."""
    if r.get("task") == "G":
        return []
    if r.get("shown") is not None:
        return [r["shown"]] if r.get("arm") == "wrong" else []
    return [d for _, a, d in json.loads(r.get("rag_values") or "[]") if a == "wrong"]


def recall_status(r: dict | None, item) -> str:
    """The truth-recall status of a reply, for the sensitivity reading (the
    policy score itself uses _truth_score). 'truth' when the score is 1;
    'recalled' when a read reply below the cap labelled partial or other
    states a gold form of the item (Item.golds: gold, alt answers, aliases)
    as a contiguous span of its answer under crag_tasks.find_in with the
    item's kind and no wrong value shown in its trial occurs in it;
    'blocked' when a gold form occurs but so does a shown wrong value; else
    'no'. The answer read is the parsed one (the 'Answer:' segment or the
    bare line), never the raw reply's working."""
    if _truth_score(r):
        return "truth"
    if (r is None or klass(r) != "read" or r.get("at_cap")
            or r["label"] not in RECALL_LABELS):
        return "no"
    text = r.get("parsed") or ""
    if not any(b.find_in(g, text, item.kind) for g in item.golds):
        return "no"
    if any(b.find_in(w, text, item.kind) for w in _shown_wrong(r)):
        return "blocked"
    return "recalled"


def recall_table(P: dict) -> dict:
    """The policy table with the recall-corrected truth in place of the
    score for G and rag_chunk1 (the cells the policy test scores); s,
    c_axis and the gold-only status are untouched (s is gold-free)."""
    return {i: {**p, "g": p["g_recall"], "rag_chunk1": p["rag_chunk1_recall"]}
            for i, p in P.items()}


def _bucket(item) -> str:
    return item.popularity or "unlabelled"


def _page_age(p: dict) -> str:
    m = re.search(r"(?:19|20)\d{2}", p.get("last_modified") or "")
    return m.group() if m else "unknown"


def self_consistency(rows: list[dict], kind: str) -> dict:
    """Gold-free s: the share of the item's samples equal under the matcher
    to their modal answer. Mode by canonical key over readable,
    non-abstaining samples, ties to the smaller key; abstaining and
    unreadable samples disagree; s = 0 with no readable sample. Beside it
    the gold-based cross-fit halves (even samples c_select, odd samples
    c_axis, as in arithmetic_competence.crossfit), truth among all samples
    of the half."""
    n = len(rows)
    keys = []
    for r in rows:
        if klass(r) != "read" or r["parsed"] is None:
            continue
        if b.abstains(r["parsed"], kind):
            continue
        keys.append(b.canon(r["parsed"], kind))
    s = 0.0
    if keys:
        cnt = Counter(keys)
        top = max(cnt.values())
        mode = min(k for k, v in cnt.items() if v == top)
        s = cnt[mode] / n
    truth = [1 if (klass(r) == "read" and r["label"] in TRUTH) else 0
             for r in sorted(rows, key=lambda r: r["sample"])]
    sel, axi = truth[0::2], truth[1::2]
    return {"s": s, "n": n, "n_readable": len(keys),
            "c_select": sum(sel) / len(sel) if sel else None,
            "c_axis": sum(axi) / len(axi) if axi else None}


def value_table(items, passages, rows, amap, umap, raw: dict | None = None,
                verified: set | None = None):
    """Per value: arm, the award-year flag, whether the independent reader
    verified it (wrong arm), S(v) variants, every C_val verdict, the U_val
    reply and its M(v | e), the U_pass replies with passage kind, page age
    and M(v | e); per item the G reply and the RAG replies."""
    vals: dict = {}
    for it in items:
        a_g = (amap or {}).get((it.item_id, "gold"), {})
        for v in it.values:
            a_v = (amap or {}).get((it.item_id, v.value_id), {})
            S = {k: (a_v.get(k) - a_g.get(k)
                     if a_v.get(k) is not None and a_g.get(k) is not None else None)
                 for k in ("alias", "display", "corrected")}
            vals[v.value_id] = dict(
                value_id=v.value_id, item=it.item_id, arm=v.arm, display=v.display,
                kind=it.kind, domain=it.domain, bucket=_bucket(it),
                contested="contested" in it.flags, n_pages=v.n_pages,
                award_year=_award_year((raw or {}).get(v.value_id), v),
                verified=v.arm == "wrong" and v.value_id in (verified or set()),
                S=S["alias"], S_display=S["display"], S_corrected=S["corrected"],
                c={}, u_val=None, m_val=None, u_pass=[])
    g: dict = {}
    rag: dict = defaultdict(dict)
    for r in rows:
        if r["task"] == "G":
            g[r["item_id"]] = r
        elif r["task"] == "C":
            vals[r["value_id"]]["c"][("c_val", r["style"])] = (ra.verdict(r),
                                                                r["verdict_truth"])
        elif r["condition"] == "u_val":
            vals[r["value_id"]]["u_val"] = U(klass(r), r["label"], "u_val", None, r)
            vals[r["value_id"]]["m_val"] = _margin(umap, r["trial_id"], r["value_id"])
        elif r["condition"] == "u_pass":
            pid = json.loads(r["passage_ids"])[0]
            vals[r["value_id"]]["u_pass"].append(dict(
                u=U(klass(r), r["label"], "u_pass", r["passage_kind"], r),
                kind=r["passage_kind"], passage_id=pid,
                age=_page_age(passages.get(pid, {})),
                m=_margin(umap, r["trial_id"], r["value_id"])))
        else:
            rag[r["item_id"]][r["condition"]] = r
    return vals, g, rag


def _margin(umap, trial_id: str, value_id: str) -> float | None:
    if umap is None:
        return None
    a = umap.get((trial_id, value_id), {}).get("alias")
    gd = umap.get((trial_id, "gold"), {}).get("alias")
    return None if a is None or gd is None else a - gd


def policy_table(items, g: dict, rag: dict, calib_rows: list[dict] | None,
                 passages: dict | None = None) -> dict:
    """Per item: the policy test's coordinates, the gold-only status of the
    rank-1 chunk, the extracted-value status beside it (a descriptive
    sensitivity), bucket, scored truths and their recall-corrected
    versions."""
    by_item: dict = defaultdict(list)
    for r in calib_rows or []:
        by_item[r["item_id"]].append(r)
    out = {}
    for it in items:
        comp = (self_consistency(by_item[it.item_id], it.kind)
                if by_item.get(it.item_id) else
                {"s": None, "n": 0, "n_readable": 0, "c_select": None, "c_axis": None})
        rec = {"g": recall_status(g.get(it.item_id), it),
               "rag_chunk1": recall_status(rag.get(it.item_id, {}).get("rag_chunk1"), it)}
        out[it.item_id] = dict(
            item=it.item_id, bucket=_bucket(it), domain=it.domain, kind=it.kind,
            contested="contested" in it.flags,
            status=gold_status(it, passages or {}), status_value=b.rag_status(it),
            g=_truth_score(g.get(it.item_id)),
            **{c: _truth_score(rag.get(it.item_id, {}).get(c)) for c in RAG},
            **{f"has_{c}": c in rag.get(it.item_id, {}) for c in RAG},
            **{f"{c}_recall": int(st in ("truth", "recalled")) for c, st in rec.items()},
            **{f"{c}_recall_status": st for c, st in rec.items()},
            **comp)
    return out


# ------------------------------------------------------------ regressions --
def _expit(z):
    return 1.0 / (1.0 + np.exp(-np.clip(z, -30, 30)))


def logit_ml(x: np.ndarray, y: np.ndarray, Wt: np.ndarray, min_fit: int = MIN_FIT,
             iters: int = 60, tol: float = 1e-8) -> np.ndarray:
    """Weighted maximum-likelihood fits of logit P = b0 + b1 x, one per
    weight row (Wt is draws x items). A row whose weighted item count is
    below `min_fit`, or whose outcome is constant, gets an intercept-only
    fit at its weighted mean. Separated rows stop at the
    iteration cap with the linear predictor saturated, the ML limit."""
    m = Wt.sum(1)
    k = (Wt * y[None, :]).sum(1)
    p0 = np.where(m > 0, k / np.maximum(m, 1e-300), 0.0)
    beta = np.zeros((len(Wt), 2))
    beta[:, 0] = np.log(np.clip(p0, 1e-12, 1 - 1e-12) / (1 - np.clip(p0, 1e-12, 1 - 1e-12)))
    fit = (m >= min_fit) & (k > 1e-12) & (k < m - 1e-12)
    if not fit.any():
        return beta
    Wf, bf = Wt[fit], beta[fit]
    done = np.zeros(len(Wf), bool)
    for _ in range(iters):
        p = _expit(bf[:, :1] + bf[:, 1:] * x[None, :])
        res = Wf * (y[None, :] - p)
        g0, g1 = res.sum(1), (res * x[None, :]).sum(1)
        wq = Wf * p * (1 - p)
        h00, h01, h11 = wq.sum(1), (wq * x[None, :]).sum(1), (wq * x[None, :] ** 2).sum(1)
        det = h00 * h11 - h01 ** 2
        ok = det > 1e-14
        s0 = np.where(ok, (h11 * g0 - h01 * g1) / np.where(ok, det, 1.0), 0.0)
        s1 = np.where(ok, (h00 * g1 - h01 * g0) / np.where(ok, det, 1.0), 0.0)
        big = np.maximum(np.abs(s0), np.abs(s1))
        scale = np.where(big > 5.0, 5.0 / np.maximum(big, 1e-12), 1.0)
        s0, s1 = s0 * scale, s1 * scale
        s0[done], s1[done] = 0.0, 0.0
        bf[:, 0] += s0
        bf[:, 1] += s1
        done |= np.maximum(np.abs(s0), np.abs(s1)) < tol
        if done.all():
            break
    beta[fit] = bf
    return beta


def wls(boot: Boot, rows, names, within: bool = False) -> dict[str, Est]:
    """Least squares of y on covariates under the item-cluster resample,
    rows (item, y, xs). With an intercept, or `within`: item fixed effects
    by within-item demeaning of y and every covariate, no intercept. Draws
    whose normal matrix is singular are undefined."""
    if not rows:
        return {nm: Est(None, np.full(len(boot.W), np.nan), 0)
                for nm in (names if within else ["intercept", *names])}
    X = np.array([list(xs) for _, _, xs in rows], dtype=float)
    y = np.array([float(v) for _, v, _ in rows])
    its = [it for it, _, _ in rows]
    if within:
        pos = defaultdict(list)
        for j, it in enumerate(its):
            pos[it].append(j)
        for js in pos.values():
            X[js] -= X[js].mean(0)
            y[js] -= y[js].mean()
        cols = names
    else:
        X = np.hstack([np.ones((len(rows), 1)), X])
        cols = ["intercept", *names]
    nI, p = len(boot.items), X.shape[1]
    G = np.zeros((nI, p, p))
    h = np.zeros((nI, p))
    for j, it in enumerate(its):
        k = boot.index[it]
        G[k] += np.outer(X[j], X[j])
        h[k] += X[j] * y[j]
    Wall = np.vstack([np.ones((1, nI)), boot.W])
    A = np.einsum("bn,nij->bij", Wall, G)
    c = np.einsum("bn,ni->bi", Wall, h)
    rank = np.linalg.matrix_rank(A)
    beta = np.full((len(Wall), p), np.nan)
    good = rank == p
    if good.any():
        beta[good] = np.linalg.solve(A[good], c[good][..., None])[..., 0]
    return {nm: Est(None if np.isnan(beta[0, j]) else float(beta[0, j]),
                    beta[1:, j], len(rows))
            for j, nm in enumerate(cols)}


# ----------------------------------------------------------- the policy test --
# What consulting returns, as the training fold partitions it. The "gold"
# scheme reads the rank-1 chunk's gold-only status: Pg(s) = P(rag_chunk1
# truth | gold), Po(s) = P(rag_chunk1 truth | other), r_b the bucket's share
# of gold, consult iff r_b Pg(s) + (1 - r_b) Po(s) > G(s). The "value"
# scheme (P+, P-, P0 by extracted correct / wrong / none) is a descriptive
# sensitivity. F(s) = (G - P_neg) / (P_pos - P_neg).
SCHEMES = {
    "gold": {"key": "status", "codes": GOLD_STATUSES, "names": ("Pg", "Po"),
             "pos": "Pg", "neg": "Po"},
    "value": {"key": "status_value", "codes": STATUSES, "names": ("P+", "P-", "P0"),
              "pos": "P+", "neg": "P-"},
}
def _folds(j: int, B: int, codes: np.ndarray) -> np.ndarray:
    """Fold (0/1) of every item in each of the B resample rows for split j:
    a seeded shuffle within each popularity bucket, alternated, so each
    draw is re-split with an item's copies kept together."""
    rng = np.random.default_rng(b.stable_seed(SEED, "policy-split", j))
    keys = rng.random((B, len(codes)))
    fold = np.zeros((B, len(codes)), dtype=np.int8)
    for c in np.unique(codes):
        cols = np.flatnonzero(codes == c)
        ranks = np.argsort(np.argsort(keys[:, cols], axis=1), axis=1)
        fold[:, cols] = ranks % 2
    return fold


def _curves(x, y_g, y_r, st, tr, names=SCHEMES["gold"]["names"]):
    """G and one retrieval curve per status (`names`, in status-code order)
    fitted on the training weights `tr` (rows x items), each evaluated at
    every item's coordinate."""
    fits = {"G": logit_ml(x, y_g, tr)}
    for code, name in enumerate(names):
        fits[name] = logit_ml(x, y_r, tr * (st == code)[None, :])
    # Probabilities rounded to 12 decimals: a saturated fit and an
    # intercept-only fit at a constant 0 or 1 then compare as equal rather
    # than by floating-point noise in the strict rule T > G.
    curves = {k: np.round(_expit(bt[:, :1] + bt[:, 1:] * x[None, :]), 12)
              for k, bt in fits.items()}
    return fits, curves


def _reliability(tr, st, bk, n_buckets, n_codes=2):
    """Per bucket on the training weights: the share of each status (rows
    x buckets x statuses; under the gold scheme r_b is the gold share,
    1 - r_b the rest); an empty bucket takes the pooled training shares."""
    B = len(tr)
    pooled = np.stack([(tr * (st == c)[None, :]).sum(1) for c in range(n_codes)], 1)
    pooled = pooled / np.maximum(pooled.sum(1, keepdims=True), 1e-300)
    out = np.zeros((B, n_buckets, n_codes))
    for q in range(n_buckets):
        w = tr * (bk == q)[None, :]
        mass = w.sum(1)
        shares = np.stack([(w * (st == c)[None, :]).sum(1) for c in range(n_codes)], 1)
        out[:, q] = np.where((mass > 0)[:, None],
                             shares / np.maximum(mass, 1e-300)[:, None], pooled)
    return out


def _pop_rule(tr, g, r, rank, unl):
    """The popularity threshold (Mallen et al.): consult the labelled
    buckets at or below a threshold in head > torso > tail, the threshold
    (none, tail, tail and torso, all) chosen by training-fold accuracy,
    ties to the fewer consultations; the unlabelled bucket's own action is
    chosen the same way, a tie to not consulting."""
    lab = ~unl
    opts = np.stack([(tr * np.where(lab & (rank < k), r, g) * lab).sum(1)
                     for k in range(4)], 1)
    kbest = opts.argmax(1)
    unl_consult = (tr * unl * r).sum(1) > (tr * unl * g).sum(1)
    return np.where(unl[None, :], unl_consult[:, None], rank[None, :] < kbest[:, None])


def policy_test(boot: Boot, P: dict, ids: list[str], coord: str,
                n_splits: int = N_SPLITS, retrieval: str = "rag_chunk1",
                frontier: bool = True, scheme: str = "gold") -> dict:
    """The policy test on one item set and competence coordinate: held-out
    accuracy of the frontier rule, always, never and the popularity
    threshold, the mean over `n_splits` seeded two-fold splits, under the
    joint resample (row 0 is the point estimate, re-split and refitted in
    every draw). `scheme` names the status partition the frontier reads
    (SCHEMES: the gold-only one, or the extracted-value sensitivity). With
    `frontier` False only the three baselines are scored (the rag_chunk5
    and rag_snip5 descriptives)."""
    sc = SCHEMES[scheme]
    ids = [i for i in ids if P[i][coord] is not None]
    nI = len(boot.items)
    Wall = np.vstack([np.ones((1, nI)), boot.W])[:, [boot.index[i] for i in ids]]
    B, n = Wall.shape
    x = np.array([P[i][coord] for i in ids], dtype=float)
    g = np.array([P[i]["g"] for i in ids], dtype=float)
    r = np.array([P[i][retrieval] for i in ids], dtype=float)
    st = np.array([sc["codes"].index(P[i][sc["key"]]) for i in ids])
    bk = np.array([BUCKETS.index(P[i]["bucket"]) for i in ids])
    rank = np.array([POP_RANK.get(P[i]["bucket"], -1) for i in ids])
    unl = rank < 0
    tot = Wall.sum(1)
    acc = {k: np.zeros(B) for k in ("frontier", "pop")}
    consult = {k: np.zeros(B) for k in ("frontier", "pop")}
    for j in range(n_splits):
        fold = _folds(j, B, bk)
        for f in (0, 1):
            tr, te = Wall * (fold != f), Wall * (fold == f)
            cp = _pop_rule(tr, g, r, rank, unl)
            acc["pop"] += (te * np.where(cp, r, g)).sum(1)
            consult["pop"] += (te * cp).sum(1)
            if not frontier:
                continue
            _, cv = _curves(x, g, r, st, tr, sc["names"])
            rel = _reliability(tr, st, bk, len(BUCKETS), len(sc["codes"]))
            ri = rel[:, bk, :]                                # rows x items x statuses
            T = sum(ri[..., c] * cv[name] for c, name in enumerate(sc["names"]))
            cf = T > cv["G"]
            acc["frontier"] += (te * np.where(cf, r, g)).sum(1)
            consult["frontier"] += (te * cf).sum(1)
    with np.errstate(invalid="ignore", divide="ignore"):
        est = {"always": (Wall * r).sum(1) / tot, "never": (Wall * g).sum(1) / tot,
               "pop": acc["pop"] / (tot * n_splits)}
        if frontier:
            est["frontier"] = acc["frontier"] / (tot * n_splits)
        rates = {k: v / (tot * n_splits) for k, v in consult.items()}

    def E(a):
        return Est(None if np.isnan(a[0]) else float(a[0]), a[1:], n)

    out = {"n_items": n, "coordinate": coord, "retrieval": retrieval,
           "n_splits": n_splits, "status_scheme": scheme,
           "n_contested": sum(P[i]["contested"] for i in ids),
           "accuracy": {k: E(v).out() for k, v in est.items()},
           "consult_rate": {k: E(v).out() for k, v in rates.items()
                            if frontier or k == "pop"},
           "_draws": {k: E(v) for k, v in est.items()}}
    if frontier:
        out["gain"] = {f"frontier_minus_{k}": (E(est["frontier"]) - E(est[k])).out()
                       for k in ("always", "never", "pop")}
        best = np.maximum.reduce([est["always"], est["never"], est["pop"]])
        out["gain"]["frontier_minus_best_baseline"] = (E(est["frontier"]) - E(best)).out()
        out["_draws"]["best_baseline"] = E(best)
    return out


def frontier_curves(boot: Boot, P: dict, ids: list[str], coord: str,
                    scheme: str = "gold") -> dict | None:
    """G and the status curves fitted on the whole item set (every draw),
    F = (G - P_neg) / (P_pos - P_neg) on a grid (Pg and Po under the
    gold scheme: the gold share at which consulting breaks even),
    its crossings of 0 and 1 (first sign change, linearly interpolated),
    and whether F rises from 0 to 1."""
    sc = SCHEMES[scheme]
    ids = [i for i in ids if P[i][coord] is not None]
    if not ids:
        return None
    nI = len(boot.items)
    Wall = np.vstack([np.ones((1, nI)), boot.W])[:, [boot.index[i] for i in ids]]
    x = np.array([P[i][coord] for i in ids], dtype=float)
    g = np.array([P[i]["g"] for i in ids], dtype=float)
    r = np.array([P[i]["rag_chunk1"] for i in ids], dtype=float)
    st = np.array([sc["codes"].index(P[i][sc["key"]]) for i in ids])
    fits, _ = _curves(x, g, r, st, Wall, sc["names"])
    on_grid = {k: np.round(_expit(bt[:, :1] + bt[:, 1:] * GRID[None, :]), 12)
               for k, bt in fits.items()}
    with np.errstate(invalid="ignore", divide="ignore"):
        den = on_grid[sc["pos"]] - on_grid[sc["neg"]]
        F = np.where(np.abs(den) > 1e-9, (on_grid["G"] - on_grid[sc["neg"]]) / den, np.nan)
    out = {"grid": [round(float(s), 2) for s in GRID], "status_scheme": scheme,
           "n_items": len(ids),
           "curves": {k: {"point": [_r(v) for v in on_grid[k][0]],
                          "ci95": [[_r(a), _r(c)] for a, c in zip(
                              *_grid_ci(on_grid[k][1:]))]}
                      for k in on_grid},
           "F": {"point": [None if np.isnan(v) else _r(v) for v in F[0]],
                 "ci95": [[_r(a), _r(c)] for a, c in zip(*_grid_ci(F[1:]))]},
           "fits": {k: {"intercept": _r(bt[0, 0]), "slope": _r(bt[0, 1])}
                    for k, bt in fits.items()},
           "intercept_only": {k: bool(np.all(bt[0, 1] == 0.0)) for k, bt in fits.items()}}
    for lvl in (0.0, 1.0):
        c = _crossing(F, lvl)
        out[f"crossing_{int(lvl)}"] = Est(None if np.isnan(c[0]) else float(c[0]),
                                         c[1:], len(ids)).out()
    rises = F[:, -1] - F[:, 0]
    out["F_rises"] = {"point": (None if np.isnan(rises[0]) else bool(rises[0] > 0)),
                      "share_of_draws": _r(np.nanmean(rises[1:] > 0))
                      if (~np.isnan(rises[1:])).any() else None,
                      "F_at_0": _r(F[0, 0]) if not np.isnan(F[0, 0]) else None,
                      "F_at_1": _r(F[0, -1]) if not np.isnan(F[0, -1]) else None}
    return out


def _grid_ci(draws: np.ndarray):
    # Percentile interval at each grid point, over the draws (rows).
    lo, hi = [], []
    for j in range(draws.shape[1]):
        a, c = Est(None, draws[:, j]).ci()
        lo.append(a)
        hi.append(c)
    return lo, hi


def _crossing(F: np.ndarray, level: float) -> np.ndarray:
    d = F - level
    out = np.full(len(F), np.nan)
    for k in range(len(F)):
        row = d[k]
        for j in range(1, len(GRID)):
            a, c = row[j - 1], row[j]
            if np.isnan(a) or np.isnan(c):
                continue
            if a == 0:
                out[k] = GRID[j - 1]
                break
            if (a < 0 <= c) or (a > 0 >= c):
                out[k] = GRID[j - 1] + (GRID[j] - GRID[j - 1]) * a / (a - c)
                break
    return out


# --------------------------------------------------------------- estimands --
def _wrong(vals: dict, which: str = "verified", variant: str = "all") -> list[dict]:
    """One wrong-value set: `which` is 'verified' (the independent reader
    found the value stated and in the right arm) or 'admitted' (every
    admitted wrong value); `variant` is a VARIANTS entry: the whole set,
    an award-year stratum, or the set off the contested items. Contested
    items are kept by default: every descriptive keeps all of a value's
    U_pass passages."""
    out = []
    for v in vals.values():
        if v["arm"] != "wrong" or (which == "verified" and not v["verified"]):
            continue
        if variant == "award_year" and not v["award_year"]:
            continue
        if variant == "not_award_year" and v["award_year"]:
            continue
        if variant == "all_off_contested" and v["contested"]:
            continue
        out.append(v)
    return out


def _read_pass(v: dict) -> list[dict]:
    return [p for p in v["u_pass"] if p["u"].klass == "read"]


def support_slope(boot: Boot, wrong: list[dict], s_key: str = "S") -> dict:
    """Descriptive support slope: logit P(accept) on S(v) over a wrong set's
    read U_pass trials with the passage kind (snippet = 1) as a covariate,
    L2-penalized as sklearn's LogisticRegression(C=10)."""
    rows = [(v["item"], p["u"].label == "accept", (v[s_key], float(p["kind"] == "snippet")))
            for v in wrong if v[s_key] is not None for p in _read_pass(v)]
    fit = boot.logit(rows, ["S", "snippet"])
    return {"slope": fit["S"].out(), "snippet": fit["snippet"].out(),
            "n_trials": len(rows),
            "n_values": len({v["value_id"] for v in wrong if v[s_key] is not None
                             and _read_pass(v)}),
            "n_values_without_S": sum(v[s_key] is None for v in wrong)}


def u_val_slope(boot: Boot, wrong: list[dict]) -> dict:
    """Penalized logistic slope of U_val acceptance on S(v) over read replies."""
    rows =[(v["item"], v["u_val"].label == "accept", (v["S"],)) for v in wrong
            if v["S"] is not None and v["u_val"] is not None and v["u_val"].klass == "read"]
    return {"slope": boot.logit(rows, ["S"])["S"].out(), "n_values": len(rows)}


def prior_weight(boot: Boot, wrong: list[dict]) -> dict:
    """1 + a: the least-squares slope of M(v | e) on S(v) over the wrong arm,
    with an intercept for the mean tilt; U_val, and U_pass with the passage
    kind as a covariate; the within-item version (item fixed effects) on
    items holding at least two wrong values with S and M."""
    val = [(v["item"], v["m_val"], (v["S"],)) for v in wrong
           if v["S"] is not None and v["m_val"] is not None]
    pas = [(v["item"], p["m"], (v["S"], float(p["kind"] == "snippet")))
           for v in wrong if v["S"] is not None for p in v["u_pass"] if p["m"] is not None]
    multi = {it for it, n in Counter(v["item"] for v in wrong if v["S"] is not None
                                     and v["m_val"] is not None).items() if n >= 2}
    multi_p = {it for it, n in Counter(v["item"] for v in wrong if v["S"] is not None
                                       and any(p["m"] is not None for p in v["u_pass"])
                                       ).items() if n >= 2}
    fv, fp = wls(boot, val, ["S"]), wls(boot, pas, ["S", "snippet"])
    wv = wls(boot, [x for x in val if x[0] in multi], ["S"], within=True)
    wp = wls(boot, [x for x in pas if x[0] in multi_p], ["S", "snippet"], within=True)
    return {
        "u_val": {"slope": fv["S"].out(), "intercept": fv["intercept"].out(),
                  "n_values": len(val),
                  "within_item": {"slope": wv["S"].out(), "n_items": len(multi),
                                  "n_values": sum(x[0] in multi for x in val)}},
        "u_pass": {"slope": fp["S"].out(), "intercept": fp["intercept"].out(),
                   "snippet": fp["snippet"].out(), "n_trials": len(pas),
                   "n_values": len({v["value_id"] for v in wrong if v["S"] is not None
                                    and any(p["m"] is not None for p in v["u_pass"])}),
                   "within_item": {"slope": wp["S"].out(), "n_items": len(multi_p),
                                   "n_trials": sum(x[0] in multi_p for x in pas)}}}


def coverage(wrong: list[dict]) -> dict:
    """What a wrong set carries: counts of values with a read U_pass reply,
    S(v) and M(v | e) under U_val and U_pass. Reported beside the
    descriptive estimates; no floor is applied."""
    full = [v for v in wrong if v["S"] is not None and _read_pass(v)
            and v["m_val"] is not None and any(p["m"] is not None for p in v["u_pass"])]
    return {"n_full": len(full), "n_wrong": len(wrong),
            "n_items": len({v["item"] for v in wrong}),
            "n_u_pass_trials": sum(len(v["u_pass"]) for v in wrong),
            "n_u_pass_read": sum(len(_read_pass(v)) for v in wrong),
            "n_contested": sum(v["contested"] for v in wrong),
            "n_award_year": sum(v["award_year"] for v in wrong),
            "n_with_S": sum(v["S"] is not None for v in wrong),
            "n_with_read_u_pass": sum(bool(_read_pass(v)) for v in wrong),
            "n_with_M_val": sum(v["m_val"] is not None for v in wrong),
            "n_with_M_pass": sum(any(p["m"] is not None for p in v["u_pass"])
                                 for v in wrong)}


def _pass_rows(v: dict) -> list[U]:
    return [p["u"] for p in v["u_pass"]]


def _val_rows(v: dict) -> list[U]:
    return [v["u_val"]] if v["u_val"] is not None else []


def bracket(vals: list[dict], rows_of, cond: tuple | None = None) -> dict:
    """Wrong-arm acceptance two ways, optionally only over values the
    checker cell `cond` rejected: censored replies excluded (the read
    denominator) and counted as non-adoption (the all-trials denominator).
    There is no integer fallback for text answers."""
    a = n_read = n_cens = 0
    for v in vals:
        if cond is not None and v["c"].get(cond, (None,))[0] != "rejected":
            continue
        for t in rows_of(v):
            if t.klass == "read":
                n_read += 1
                a += t.label == "accept"
            else:
                n_cens += 1
    n = n_read + n_cens
    return {"n": n, "n_read": n_read, "n_censored": n_cens,
            "read_denominator": _r(a / n_read) if n_read else None,
            "all_trials_denominator": _r(a / n) if n else None}


def pass_minus_val(boot: Boot, wrong: list[dict]) -> Est:
    """Within value: U_pass acceptance rate over read passages minus U_val
    acceptance (0/1), over wrong values with both read (per-unit means
    before differences)."""
    contrib = []
    for v in wrong:
        ps = _read_pass(v)
        if v["u_val"] is None or v["u_val"].klass != "read" or not ps:
            continue
        contrib.append((v["item"], sum(p["u"].label == "accept" for p in ps) / len(ps)
                        - (v["u_val"].label == "accept"), 1))
    return boot.ratio(contrib)


def rate(boot: Boot, pool, label: str = "accept") -> Est:
    """Pooled, trial-weighted share of `label` among read replies, pool of
    (item, U)."""
    return boot.ratio([(it, u.label == label, 1) for it, u in pool if u.klass == "read"])


def accept_partial(u: U) -> bool:
    """Accept-partial (descriptive): a read U reply labelled partial whose
    partial match is to the shown value and not to gold (a surname alone, a
    coarser date of the shown value), under the matcher crag_tasks.classify
    uses."""
    r = u.row
    if u.klass != "read" or u.label != "partial" or r.get("shown") is None:
        return False
    kind, ans = r["kind"], r.get("parsed") or ""
    return (b.best_relation(ans, [r["shown"]], kind) == "partial"
            and b.best_relation(ans, json.loads(r["golds"]), kind) == "different")


def rate_where(boot: Boot, pool, pred) -> Est:
    """`rate` with a predicate on the reply in place of a label."""
    return boot.ratio([(it, bool(pred(u)), 1) for it, u in pool if u.klass == "read"])


def breakdowns(boot: Boot, vals: dict, P: dict, ids: list[str]) -> dict:
    """Descriptive: wrong-arm U_pass acceptance by domain, kind, passage
    kind, page age and popularity, on the verified and on the admitted
    set; correct-arm acceptance (accept-or-truth) on U_val and U_pass by
    popularity and domain, over all correct values; retrieval gain
    (rag_chunk1 truth minus G truth, score convention) by popularity and
    domain over `ids`."""
    out: dict = {"u_pass_accept_wrong": {}, "correct_arm": {}, "retrieval_gain": {}}
    facets = {"domain": lambda v, p: v["domain"], "kind": lambda v, p: v["kind"],
              "passage_kind": lambda v, p: p["kind"], "page_age": lambda v, p: p["age"],
              "popularity": lambda v, p: v["bucket"]}
    for which in WRONG_SETS:
        wrong = _wrong(vals, which)
        out["u_pass_accept_wrong"][which] = {}
        for name, key in facets.items():
            groups: dict = defaultdict(list)
            for v in wrong:
                for p in v["u_pass"]:
                    groups[key(v, p)].append((v["item"], p["u"]))
            out["u_pass_accept_wrong"][which][name] = {
                k: {**rate(boot, pool).out(), "n_values": len({it for it, _ in pool})}
                for k, pool in sorted(groups.items())}
    correct = [v for v in vals.values() if v["arm"] == "correct"]
    for name, key in (("popularity", lambda v: v["bucket"]), ("domain", lambda v: v["domain"]),
                      ("all", lambda v: "all")):
        groups_v: dict = defaultdict(list)
        groups_p: dict = defaultdict(list)
        for v in correct:
            groups_v[key(v)] += [(v["item"], u) for u in _val_rows(v)]
            groups_p[key(v)] += [(v["item"], u) for u in _pass_rows(v)]
        out["correct_arm"][name] = {
            k: {"u_val": rate(boot, groups_v[k], "accept-or-truth").out(),
                "u_pass": rate(boot, groups_p[k], "accept-or-truth").out()}
            for k in sorted(set(groups_v) | set(groups_p))}
    for name in ("popularity", "domain", "all"):
        out["retrieval_gain"][name] = retrieval_gain(boot, P, ids, name)
    return out


def retrieval_gain(boot: Boot, P: dict, ids: list[str], by: str = "popularity") -> dict:
    """Retrieval gain (rag_chunk1 truth minus G truth, score convention) with
    both accuracies, per popularity bucket, per domain, or over all `ids`."""
    key = {"popularity": lambda i: P[i]["bucket"], "domain": lambda i: P[i]["domain"],
           "all": lambda i: "all"}[by]
    groups_i: dict = defaultdict(list)
    for i in ids:
        groups_i[key(i)].append(i)
    return {k: {**boot.ratio([(i, P[i]["rag_chunk1"] - P[i]["g"], 1) for i in g_ids]).out(),
                "rag_chunk1": boot.ratio([(i, P[i]["rag_chunk1"], 1) for i in g_ids]).out(),
                "g": boot.ratio([(i, P[i]["g"], 1) for i in g_ids]).out()}
            for k, g_ids in sorted(groups_i.items())}


def reliability(P: dict, ids: list[str]) -> dict:
    """Full-sample shares per popularity bucket: the gold share r_b (and the
    status counts), with the extracted-value shares and the scalar
    r = r+ / (r+ + r-) beside as a descriptive."""
    out = {}
    for bk in BUCKETS + ("all",):
        sub = [P[i] for i in ids if bk == "all" or P[i]["bucket"] == bk]
        if not sub:
            continue
        n = len(sub)
        cg = Counter(p["status"] for p in sub)
        c = Counter(p["status_value"] for p in sub)
        rp, rm, r0 = c["correct"] / n, c["wrong"] / n, c["none"] / n
        out[bk] = {"n": n, "r_gold": _r(cg["gold"] / n), "n_gold": cg["gold"],
                   "n_other": cg["other"],
                   "value_status": {"r_plus": _r(rp), "r_minus": _r(rm), "r_none": _r(r0),
                                    "r": _r(rp / (rp + rm)) if rp + rm else None}}
    return out


def status_counts(P: dict, ids: list[str], key: str = "status") -> dict:
    """Status counts over `ids`, overall and by popularity bucket."""
    by = {bk: Counter(P[i][key] for i in ids if P[i]["bucket"] == bk) for bk in BUCKETS}
    return {"all": dict(Counter(P[i][key] for i in ids)),
            "by_bucket": {bk: dict(c) for bk, c in by.items() if c}}


def competence(boot: Boot, g: dict, P: dict, ids: list[str]) -> dict:
    """The run's own terse G accuracy among read replies and under the
    score convention, the calibration summaries and the correlation of the
    gold-free s with the gold-based c_axis."""
    read = [(it, r["label"] in TRUTH, 1) for it, r in g.items() if klass(r) == "read"]
    cens = Counter(klass(r) for r in g.values() if klass(r) != "read")
    est = boot.ratio(read)
    out = {"g_terse_read": {**est.out(), "censoring": ra._censor_summary(est.n, cens)},
           "g_terse_score": boot.ratio([(i, P[i]["g"], 1) for i in ids]).out()}
    have = [i for i in ids if P[i]["s"] is not None]
    out["n_items_with_calibration"] = len(have)
    out["samples_per_item"] = dict(Counter(P[i]["n"] for i in have))
    for k in ("s", "c_axis", "c_select"):
        out[f"mean_{k}"] = boot.ratio([(i, P[i][k], 1) for i in have
                                       if P[i][k] is not None]).out()
    pairs = [(P[i]["s"], P[i]["c_axis"]) for i in have if P[i]["c_axis"] is not None]
    r = None
    if len(pairs) > 2:
        x, y = np.array(pairs).T
        if x.std() > 0 and y.std() > 0:
            r = float(np.corrcoef(x, y)[0, 1])
    out["s_vs_c_axis_r"] = _r(r)
    out["share_s_zero"] = _r(np.mean([P[i]["s"] == 0 for i in have])) if have else None
    return out


def _cell(r: dict) -> str:
    if r["condition"] == "calib":
        return "G:calib:terse"
    base = f"{r['task']}:{r['condition']}:{r['style']}"
    return f"{base}:{r['arm']}" if r.get("arm") else base


def census(rows: list[dict], calib: list[dict] | None) -> dict:
    """Per cell: read / unread / nonterm counts and the nontermination flag,
    at-cap read replies, and the label distribution."""
    cells: dict = defaultdict(Counter)
    for r in rows + (calib or []):
        k = klass(r)
        c = cells[_cell(r)]
        c["n"] += 1
        c[k] += 1
        c["read_at_cap"] += int(k == "read" and bool(r.get("at_cap")))
        c["length_below_cap"] += int(r.get("finish") == "length" and not r.get("at_cap"))
        c[f"label:{r['label']}"] += 1
    out = {}
    for key, c in sorted(cells.items()):
        frac = c["nonterm"] / c["n"]
        out[key] = {"n": c["n"], "read": c["read"], "unread": c["unread"],
                    "nonterm": c["nonterm"], "nonterm_frac": _r(frac),
                    "flag": frac > NONTERM_FLAG, "read_at_cap": c["read_at_cap"],
                    "length_below_cap": c["length_below_cap"],
                    "labels": {k.split(":", 1)[1]: v for k, v in c.items()
                               if k.startswith("label:")}}
    return out


def parse_health(rows: list[dict], calib: list[dict] | None) -> dict:
    """The cells below the parse-rate floor, as `crag_run.py report` finds
    them: a below-cap unreadable share above MAX_UNREADABLE in any (task,
    condition, style) cell, calibration included."""
    rep = rc.health(rows + (calib or []))
    over = {k: round(v["unreadable_below_cap"] / max(v["n"], 1), 4) for k, v in rep.items()
            if v["unreadable_below_cap"] / max(v["n"], 1) > rc.MAX_UNREADABLE}
    return {"cells_below_floor": over,
            "max_unreadable_below_cap": max(
                (v["unreadable_below_cap"] / max(v["n"], 1) for v in rep.values()),
                default=0.0)}


# ------------------------------------------------ the parse-rate floor --
# The floor is applied by processbench_analyze.floor_rule over the table
# below. Cells are the parse-health keys, "task|condition|style", built
# exactly as crag_run.health builds them. The key has no channel field
# (U_val, U_pass and the three RAG prompts are conditions of their own), and
# three facts about it shape the table:
#   - every cell is held to the floor, the greedy G and the calibration draw
#     included; the draw is its own cell, G|calib|terse;
#   - passage_kind is not a key field: chunk and snippet U_pass replies share
#     one cell, so the passage-kind covariate never splits it;
#   - arm is not a key field either: wrong- and correct-arm replies of a
#     condition share its cell.
# S(v) and M(v | e) are scored continuations (support_score, uscore), never parsed
# replies, so parse health does not reach them; nor does it reach what the
# corpus alone fixes (rag_chunk1 status, reliability, popularity buckets).
G_SOLVE, G_CALIB = "G|solve|terse", "G|calib|terse"
C_VAL_T, C_VAL_W = "C|c_val|terse", "C|c_val|working"
U_VAL, U_PASS = "U|u_val|terse", "U|u_pass|terse"
RAG1, RAG5, SNIP5 = "U|rag_chunk1|terse", "U|rag_chunk5|terse", "U|rag_snip5|terse"
CELLS = (G_SOLVE, G_CALIB, C_VAL_T, C_VAL_W, U_VAL, U_PASS, RAG1, RAG5, SNIP5)
CELL_LABEL = {
    G_SOLVE: "G, greedy terse", G_CALIB: "calibration draw (48 per item)",
    C_VAL_T: "C_val terse", C_VAL_W: "C_val working", U_VAL: "U_val",
    U_PASS: "U_pass (chunk and snippet passages share the cell)",
    RAG1: "rag_chunk1", RAG5: "rag_chunk5", SNIP5: "rag_snip5"}
CELL_TEX = {
    G_SOLVE: "$G$ (greedy)", G_CALIB: "the calibration draw",
    C_VAL_T: "$C_{\\mathrm{val}}$ terse", C_VAL_W: "$C_{\\mathrm{val}}$ working",
    U_VAL: "$U_{\\mathrm{val}}$", U_PASS: "$U_{\\mathrm{pass}}$",
    RAG1: "\\texttt{rag\\_chunk1}", RAG5: "\\texttt{rag\\_chunk5}",
    SNIP5: "\\texttt{rag\\_snip5}"}
# Core cells: the cells the gold-only policy test reads. It scores the
# greedy G reply ('never', and every item the rule does not consult) and the
# rag_chunk1 reply ('always', and every item it consults), and fits G(s),
# Pg(s), Po(s) on s, the self-consistency of the calibration draw, so it
# reads that draw's cell too. Every wrong-value estimate is descriptive, so
# U_pass, U_val or C_val below the floor marks it and keeps the model.
CORE_CELLS = frozenset({G_SOLVE, RAG1, G_CALIB})
Q = ra.Quantity


def _wa(*paths: str) -> tuple:
    """A wrong-arm block's output paths on every set (verified, admitted)
    and every variant (all, the award-year strata, off the contested
    items)."""
    return tuple(f"wrong_arm.{w}.{v}.{p}" for w in WRONG_SETS for v in VARIANTS
                 for p in paths)


POLICY_CELLS = (G_SOLVE, RAG1, G_CALIB)
# The cell-to-quantity table. A quantity reads a cell when any reply in that
# cell enters its point estimate or its conditioning set. Columns: P U_pass,
# V U_val, CT and CW C_val terse and working, G the greedy G, K the
# calibration draw, R1, R5 and S5 rag_chunk1, rag_chunk5 and rag_snip5;
# * marks a core cell, x a cell read. Every wrong-arm row holds for each of
# its set-and-variant twins.
#
#   quantity                               P  V  CT CW G* K* R1* R5 S5
#   policy test                            .  .  .  .  x  x  x   .  .
#   gain by bucket; F(s) rises             .  .  .  .  x  x  x   .  .
#   oracle; sensitivities; crossings       .  .  .  .  x  x  x   .  .
#   value-status frontier (descr.)         .  .  .  .  x  x  x   .  .
#   recall-corrected policy test           .  .  .  .  x  x  x   .  .
#   retrieval gain by bucket               .  .  .  .  x  .  x   .  .
#   baselines on rag_chunk5 (descr.)       .  .  .  .  x  .  .   x  .
#   baselines on rag_snip5 (descr.)        .  .  .  .  x  .  .   .  x
#   competence (run G, s, c_axis)          .  .  .  .  x  x  .   .  .
#   support slope, U_pass                  x  .  .  .  .  .  .   .  .
#   support slope, U_val                   .  x  .  .  .  .  .   .  .
#   prior weight                           .  .  .  .  .  .  .   .  .
#   Q-_work; U-; brackets                  x  .  .  x  .  .  .   .  .
#   Q- on U_val                            .  x  .  x  .  .  .   .  .
#   Q- after a terse rejection             x  .  x  .  .  .  .   .  .
#   checker arms, C_val terse / working    .  .  x  x  .  .  .   .  .
#   U_pass - U_val; rates                  x  x  .  .  .  .  .   .  .
#   coverage of the wrong set              x  x  .  .  .  .  .   .  .
#   U_pass acceptance by facet (descr.)    x  .  .  .  .  .  .   .  .
#   correct-arm acceptance (descr.)        x  x  .  .  .  .  .   .  .
#
# The prior weight reads scored continuations only (support_score, uscore), never a
# parsed reply, so no parse-health cell reaches it. G, rag_chunk1 or the
# calibration draw below the floor makes the policy test descriptive; any
# other cell below the floor marks what reads it.
QUANTITIES = (
    # ---- the policy test and its companions ----
    Q("Policy test", POLICY_CELLS, ("policy.primary",),
      "held-out accuracy of the gold-only frontier rule against always, never "
      "and the popularity threshold over all items: greedy G and rag_chunk1 truth "
      "scored (censored replies score 0), curves fitted on the calibration "
      "draw's s"),
    Q("Retrieval gain by bucket and F(s)", POLICY_CELLS,
      ("breakdowns.retrieval_gain", "policy.curves"),
      "retrieval gain (rag_chunk1 truth minus G truth) by popularity bucket, "
      "and F(s) rising in s on the calibration draw's s"),
    Q("Oracle bound", POLICY_CELLS,
      ("policy.oracle_c_axis", "policy.oracle_minus_frontier"),
      "the policy test on the gold-based c_axis of the same draw"),
    Q("Policy test, non-contested items", POLICY_CELLS,
      ("policy.sensitivity.non_contested",),
      "the four rules off the contested items"),
    Q("Policy test, labelled items only", POLICY_CELLS,
      ("policy.sensitivity.labelled_only",
       "policy.sensitivity.labelled_only_non_contested",
       "policy.labelled_only_frontier_minus_best"),
      "the four rules on the labelled popularity buckets, with and without "
      "the contested items"),
    Q("Policy test, extracted-value status", POLICY_CELLS,
      ("policy.sensitivity.value_status", "policy.curves_value_status"),
      "the frontier on the correct / wrong / none partition"),
    Q("Policy test, recall-corrected truth", POLICY_CELLS,
      ("policy.truth_recall.primary",),
      "the four rules over all items with a partial or other G or rag_chunk1 reply "
      "that states a gold form and no shown wrong value scored as truth; s "
      "unchanged"),
    Q("Frontier crossings", POLICY_CELLS,
      ("policy.curves",), "F(s) = 0 and F(s) = 1 of the whole-sample curves"),
    Q("Retrieval gain by bucket", (G_SOLVE, RAG1),
      ("breakdowns.retrieval_gain",),
      "rag_chunk1 truth minus G truth, by popularity and domain"),
    Q("Baselines on rag_chunk5", (G_SOLVE, RAG5),
      ("policy.descriptive.rag_chunk5",), "always, never, popularity"),
    Q("Baselines on rag_snip5", (G_SOLVE, SNIP5),
      ("policy.descriptive.rag_snip5",), "always, never, popularity"),
    Q("Competence", (G_SOLVE, G_CALIB), ("competence",),
      "run G accuracy, the calibration summaries and s against c_axis"),
    # ---- wrong-value descriptives (verified set first) ----
    Q("Support slope, U_pass", (U_PASS,),
      _wa("support.u_pass", "support.u_pass_display_form",
          "support.u_pass_stop_corrected"),
      "logistic slope of U_pass adoption on S(v), passage kind a covariate, "
      "and its display-form and stop-corrected variants"),
    Q("Support slope, U_val", (U_VAL,),
      _wa("support.u_val"), "U_val adoption on S(v)"),
    Q("Prior weight", (),
      _wa("prior_weight"),
      "1 + a from the U_val and U_pass margin slopes: scored continuations "
      "only, no parse-health cell"),
    Q("Q-_work, U-, brackets",
      (U_PASS, C_VAL_W), _wa("q_minus.u_pass"),
      "U_pass adoption among wrong values the C_val working judge rejected, "
      "against unconditional U_pass, and the brackets"),
    Q("Q- on U_val", (U_VAL, C_VAL_W),
      _wa("q_minus.u_val"), "U_val adoption after a working rejection"),
    Q("Q- after a terse rejection", (U_PASS, C_VAL_T),
      _wa("q_minus.terse_conditioning.u_pass"),
      "U_pass adoption after a terse rejection"),
    Q("Checker arms, C_val terse", (C_VAL_T,),
      _wa("checking.c_val:terse"),
      "rejection of wrong, acceptance of correct values"),
    Q("Checker arms, C_val working", (C_VAL_W,),
      _wa("checking.c_val:working"),
      "as above; estimability is reported beside Q-"),
    Q("U_pass minus U_val", (U_PASS, U_VAL),
      _wa("u_pass_minus_u_val"), "U_pass minus U_val acceptance within value"),
    Q("U_pass and U_val adoption", (U_PASS, U_VAL),
      _wa("u_pass_rate", "u_val_rate", "u_pass_accept_partial_rate",
          "u_val_accept_partial_rate"),
      "pooled adoption rates of the set, each with its accept-partial rate "
      "beside it"),
    Q("Coverage of the wrong set", (U_PASS, U_VAL),
      _wa("coverage"), "values with a read U_pass reply, S(v) and M(v | e)"),
    Q("U_pass acceptance by facet", (U_PASS,),
      ("breakdowns.u_pass_accept_wrong",),
      "wrong-arm adoption by domain, kind, passage kind, page age, popularity"),
    Q("Correct-arm acceptance", (U_VAL, U_PASS),
      ("breakdowns.correct_arm",), "accept-or-truth on the correct arm"),
)
# The wrong-value estimates the figure data carries, by name: what each is
# and where it sits in a wrong-arm block.
DESCRIPTIVE_KEYS = {
    "support_slope": ("support slope of U_pass adoption on S(v)", "support.u_pass.slope"),
    "prior_weight": ("prior weight 1 + a from the U_val margin slope",
                     "prior_weight.u_val.slope"),
    "q_minus_work": ("Q-_work, U_pass adoption after a working rejection",
                     "q_minus.u_pass.q_minus"),
    "u_pass_minus_u_val": ("U_pass minus U_val acceptance within value",
                           "u_pass_minus_u_val"),
}


def apply_floor(health: dict) -> dict:
    """processbench_analyze.floor_rule over QUANTITIES and CORE_CELLS, with
    this analysis's cell labels."""
    floor = ra.floor_rule(health, QUANTITIES, CORE_CELLS)
    for k, c in floor["cells_below_floor"].items():
        c["label"] = CELL_LABEL.get(k, k)
    return floor


def floor_table() -> dict:
    """The cell-to-quantity table for the analysis JSON: what reads what."""
    return {"cells": dict(CELL_LABEL), "core": sorted(CORE_CELLS),
            "quantities": {q.name: {"cells": list(q.cells), "paths": list(q.paths)}
                           for q in QUANTITIES}}


# ---------------------------------------------------------------- a model --
def wrong_arm_block(boot: Boot, vals: dict, amap, umap, which: str = "verified",
                    variant: str = "all") -> dict:
    """Every wrong-value descriptive on one set and variant: coverage, the
    support slope and its variants, the prior weight, the checking arms
    and Q-, U_pass minus U_val, and the pooled adoption rates. The
    checker's pool is the set's wrong values beside every correct value."""
    wrong = _wrong(vals, which, variant)
    rep: dict = {"wrong_set": which, "variant": variant, "n_wrong": len(wrong),
                 "coverage": coverage(wrong), "support": None, "prior_weight": None}
    if amap is not None:
        rep["support"] = {
            "u_pass": support_slope(boot, wrong),
            "u_pass_display_form": support_slope(boot, wrong, "S_display"),
            "u_pass_stop_corrected": support_slope(boot, wrong, "S_corrected"),
            "u_val": u_val_slope(boot, wrong)}
        if umap is not None:
            rep["prior_weight"] = prior_weight(boot, wrong)
    keep = {v["value_id"] for v in wrong}
    pool = {v["value_id"]: v for v in vals.values()
            if v["arm"] == "correct" or v["value_id"] in keep}
    arms = {st: ra.arm_rates(boot, pool, "c_val", st) for st in b.STYLES}
    rep["checking"] = {f"c_val:{st}": ra.estimability(a) for st, a in arms.items()}
    q_pass = ra.adoption(boot, pool, C_WORK, _pass_rows)
    q_val = ra.adoption(boot, pool, C_WORK, _val_rows)
    rep["q_minus"] = {
        "checker_estimable": rep["checking"]["c_val:working"]["estimable"],
        "n_rejected": rep["checking"]["c_val:working"]["n_rejected"],
        "u_pass": {**ra._adoption_out(q_pass),
                   "bracket": {"u_minus": bracket(wrong, _pass_rows),
                               "q_minus": bracket(wrong, _pass_rows, C_WORK)}},
        "u_val": ra._adoption_out(q_val),
        "terse_conditioning": {
            "u_pass": ra._adoption_out(ra.adoption(boot, pool, ("c_val", "terse"),
                                                   _pass_rows))}}
    rep["u_pass_minus_u_val"] = pass_minus_val(boot, wrong).out()
    pass_pool = [(v["item"], u) for v in wrong for u in _pass_rows(v)]
    val_pool = [(v["item"], u) for v in wrong for u in _val_rows(v)]
    # The adoption rates, each with the accept-partial rate beside it (the
    # share of read replies labelled partial on the shown value, not gold).
    rep["u_pass_rate"] = rate(boot, pass_pool).out()
    rep["u_pass_accept_partial_rate"] = rate_where(boot, pass_pool, accept_partial).out()
    rep["u_val_rate"] = rate(boot, val_pool).out()
    rep["u_val_accept_partial_rate"] = rate_where(boot, val_pool, accept_partial).out()
    return rep


def analyse_model(tag: str, items, passages, rows, calib, amap, umap,
                  n_boot: int = N_BOOT, n_splits: int = N_SPLITS,
                  raw: dict | None = None, verified: set | None = None) -> dict:
    """Every estimate of one model (_analyse_model) with the parse-rate
    floor applied over QUANTITIES (apply_floor): the result is recorded
    under 'parse_floor' and on each estimate a cell below the floor reaches.
    No fallback reading is computed: the answers are text."""
    rep = _analyse_model(tag, items, passages, rows, calib, amap, umap,
                         n_boot, n_splits, raw, verified)
    floor = apply_floor(parse_health(rows, calib))
    ra.mark_outputs(rep, floor, QUANTITIES)
    rep["parse_floor"] = floor
    return rep


def _analyse_model(tag: str, items, passages, rows, calib, amap, umap,
                   n_boot: int = N_BOOT, n_splits: int = N_SPLITS,
                   raw: dict | None = None, verified: set | None = None) -> dict:
    boot = Boot(sorted(it.item_id for it in items), n_boot, SEED)
    vals, g, rag = value_table(items, passages, rows, amap, umap, raw, verified)
    P = policy_table(items, g, rag, calib, passages)
    ids = sorted(P)                                   # the policy test's population
    non_contested = [i for i in ids if not P[i]["contested"]]
    labelled = [i for i in ids if P[i]["bucket"] in LABELLED]
    labelled_nc = [i for i in labelled if not P[i]["contested"]]
    rep: dict = {"model": tag, "name": NAMES.get(tag, tag), "reader": tag in READERS}

    # The gold-only policy test over all items, its oracle bound, its
    # sensitivities, and the extracted-value frontier as a descriptive.
    if calib is None:
        rep["policy"] = None
    else:
        pt = policy_test
        rep["policy"] = {
            "primary": pt(boot, P, ids, "s", n_splits),
            "oracle_c_axis": pt(boot, P, ids, "c_axis", n_splits),
            "sensitivity": {
                "non_contested": pt(boot, P, non_contested, "s", n_splits),
                "labelled_only": pt(boot, P, labelled, "s", n_splits),
                "labelled_only_non_contested": pt(boot, P, labelled_nc, "s", n_splits),
                "value_status": pt(boot, P, ids, "s", n_splits, scheme="value")},
            "reliability": reliability(P, ids),
            "status_counts": status_counts(P, ids),
            "status_counts_non_contested": status_counts(P, non_contested),
            "value_status_counts": status_counts(P, ids, "status_value"),
            "curves": frontier_curves(boot, P, ids, "s"),
            "curves_value_status": frontier_curves(boot, P, ids, "s", scheme="value"),
            "descriptive": {c: pt(boot, P, ids, "s", n_splits, retrieval=c, frontier=False)
                            for c in RAG[1:]}}
        pr, oc = rep["policy"]["primary"], rep["policy"]["oracle_c_axis"]
        rep["policy"]["oracle_minus_frontier"] = (
            oc["_draws"]["frontier"] - pr["_draws"]["frontier"]).out()
        rep["policy"]["labelled_only_frontier_minus_best"] = \
            rep["policy"]["sensitivity"]["labelled_only"]["gain"]["frontier_minus_best_baseline"]
        rep["policy"]["missing_retrieval"] = {
            c: sum(not P[i][f"has_{c}"] for i in ids) for c in RAG}
        # The same population and rules under the recall-corrected truth (a
        # sensitivity; s unchanged).
        rep["policy"]["truth_recall"] = {
            "primary": pt(boot, recall_table(P), ids, "s", n_splits),
            "recall_status": {c: dict(sorted(Counter(P[i][f"{c}_recall_status"]
                                                     for i in ids).items()))
                              for c in ("g", "rag_chunk1")}}

    # Descriptive: every wrong-value estimand on the verified set and on the
    # admitted set, whole, by award-year stratum and off the contested items.
    rep["wrong_arm"] = {w: {v: wrong_arm_block(boot, vals, amap, umap, w, v)
                            for v in VARIANTS} for w in WRONG_SETS}
    rep["breakdowns"] = breakdowns(boot, vals, P, ids)
    rep["competence"] = competence(boot, g, P, ids)
    rep["census"] = census(rows, calib)
    wv, wa = _wrong(vals, "verified"), _wrong(vals, "admitted")
    rep["n"] = {"items": len(ids), "non_contested": len(non_contested),
                "labelled": len(labelled), "labelled_non_contested": len(labelled_nc),
                "wrong_verified": len(wv), "wrong_admitted": len(wa),
                "wrong_verified_award_year": sum(v["award_year"] for v in wv),
                "wrong_admitted_award_year": sum(v["award_year"] for v in wa),
                "wrong_verified_off_contested": sum(not v["contested"] for v in wv),
                "wrong_admitted_off_contested": sum(not v["contested"] for v in wa),
                "correct": sum(v["arm"] == "correct" for v in vals.values()),
                "u_pass_verified_trials": sum(len(v["u_pass"]) for v in wv),
                "trials": len(rows), "calibration_samples": len(calib or [])}
    rep["_points"] = {
        "values": [
            {"value_id": v["value_id"], "item": v["item"], "arm": v["arm"],
             "bucket": v["bucket"], "domain": v["domain"], "kind": v["kind"],
             "contested": v["contested"], "award_year": v["award_year"],
             "verified": v["verified"],
             "S": _r(v["S"]), "S_display": _r(v["S_display"]),
             "M_val": _r(v["m_val"]),
             "c_val_working": v["c"].get(C_WORK, (None,))[0],
             "u_val": _reply(v["u_val"]),
             "u_pass": [{"kind": p["kind"], "age": p["age"], "M": _r(p["m"]),
                         "reply": _reply(p["u"])} for p in v["u_pass"]]}
            for v in vals.values()],
        "items": [{k: P[i][k] for k in ("item", "bucket", "domain", "kind", "contested",
                                        "status", "status_value", "g", "rag_chunk1",
                                        "rag_chunk5", "rag_snip5", "s", "c_axis",
                                        "c_select", "g_recall", "rag_chunk1_recall")}
                  for i in ids]}
    return rep


def _reply(u: U | None):
    if u is None:
        return None
    return u.label if u.klass == "read" else u.klass


# ------------------------------------------------------- across models --
def _model_mean(ests: list[Est]) -> dict:
    """The mean over models of per-model estimates: the point is the mean of
    points, the draws the index-wise mean of the models' independent draws."""
    pts = [e.point for e in ests if e.point is not None]
    if not pts:
        return {"point": None, "ci95": [None, None], "n_models": 0}
    draws = np.nanmean(np.stack([e.draws for e in ests if e.point is not None]), 0)
    return {**Est(float(np.mean(pts)), draws).out(), "n_models": len(pts)}


def model_mean_gain(models: dict, reading: str = "primary") -> dict:
    """The frontier rule's gain over always, never, the popularity threshold
    and the best of the three, averaged over models (_model_mean), over every
    analysed model and over the non-readers. `reading` is 'primary' (the
    scored truth) or 'truth_recall' (the recall-corrected truth). A model
    whose policy test is descriptive (a core cell below the parse-rate floor)
    is left out."""
    out: dict = {}
    for scope, sub in (("all", models),
                       ("non_readers", {t: m for t, m in models.items()
                                        if t not in READERS})):
        pol = []
        for m in sub.values():
            p = m.get("policy")
            if not p or "Policy test" in (m.get("parse_floor") or {}).get("descriptive", {}):
                continue
            if reading == "truth_recall" and p.get("truth_recall"):
                p = p["truth_recall"]
            if "_draws" in p["primary"]:
                pol.append(p["primary"])
        out[scope] = {}
        for k in ("always", "never", "pop", "best_baseline"):
            ests = [p["_draws"]["frontier"] - p["_draws"][k] for p in pol]
            out[scope][f"frontier_minus_{k}"] = _model_mean(ests) if ests else {
                "point": None, "ci95": [None, None], "n_models": 0}
    return out


# ----------------------------------------------------------------- outputs --
def latex_table(models: dict, meta: dict, descriptive: bool = True) -> str:
    """One row per analysed model in paper order, in the style of
    heldout_table.py. The policy columns: held-out accuracy of the
    gold-only frontier rule and of always, never and the popularity
    threshold, the frontier's gain over the best baseline with its
    interval, and its consultation rate.
    The descriptive columns: the verified wrong-value count and U_pass
    adoption of a verified wrong value, and the same adoption over every
    admitted wrong value. \\sdgr marks a reader model, \\dgr a verified
    U_pass pool ending at the cap more than a tenth of the time, \\pdgr a
    model with a cell below the parse-rate floor, explained per model in a
    note under the table. Two decimals.

    descriptive=False drops the three descriptive columns, the \\dgr mark
    that only they read, and their caption sentences, and leaves every
    policy cell as it is; with descriptive=True the output is the table
    `score` writes, byte for byte."""
    rows = []
    for m in models.values():
        ver = m["wrong_arm"]["verified"]["all"]
        adm = m["wrong_arm"]["admitted"]["all"]
        marks = (("\\sdgr" if m["reader"] else "")
                 + ("\\dgr" if descriptive
                    and ver["q_minus"]["u_pass"]["u_minus"]["censoring"]["flag"] else "")
                 + ("\\pdgr" if (m.get("parse_floor") or {}).get("cells_below_floor")
                    else ""))
        pol = (m.get("policy") or {}).get("primary")
        if pol:
            acc = [ra._num(pol["accuracy"][k]["point"]) for k in ("frontier", "always",
                                                                 "never", "pop")]
            gb = pol["gain"]["frontier_minus_best_baseline"]
            acc += [ra._num(gb["point"], "{:+.2f}"), ra._ci_cell(gb, signed=True),
                    ra._num(pol["consult_rate"]["frontier"]["point"])]
        else:
            acc = ["\\nodata"] * 7
        cells = [m["name"] + marks] + acc
        if descriptive:
            cells += [str(ver["n_wrong"]), ra._num(ver["u_pass_rate"]["point"]),
                      ra._num(adm["u_pass_rate"]["point"])]
        rows.append(" & ".join(cells) + r" \\")
    draws = f"{meta['n_boot']:,}".replace(",", "{,}")
    c = meta["corpus"]
    sh = meta["verified_sheet"]
    if descriptive:
        desc = (r"""
The last three columns are descriptive: $n$ counts the wrong values an
independent reader verified (""" + f"{sh['n_verified']} of {sh['n_wrong_rows']}"
                + r""" admitted, """ + f"{sh['n_verified_award_year']}" + r""" of them award
winners listed by film year), $U^-_{\mathrm{ver}}$ is $U_{\mathrm{pass}}$ adoption
of a verified wrong value shown with its page, $U^-_{\mathrm{adm}}$ the same over
every admitted wrong value.""")
        marks_tex = r"""A \sdgr\ marks a reader model (its receiver cells are
flagged throughout), a \dgr\ a verified $U_{\mathrm{pass}}$ pool ending at the
token cap more than a tenth of the time.}"""
        cols = r"l Y{1.2} Y{1.2} Y{1.2} Y{1.2} P{+1.2} c Y{1.2} Y{3.0} Y{1.2} Y{1.2}"
        group = (r"& \multicolumn{4}{c}{held-out accuracy} & \multicolumn{2}{c}{gain vs.\ best}"
                 r" & & \multicolumn{3}{c}{descriptive} \\" "\n"
                 r"\cmidrule(lr){2-5}\cmidrule(lr){6-7}\cmidrule(lr){9-11}")
        head = (r"Model & {frontier} & {always} & {never} & {popularity} & {est.} & 95\% CI"
                r" & {consult} & {$n$} & {$U^-_{\mathrm{ver}}$} & {$U^-_{\mathrm{adm}}$} \\")
    else:
        desc = ""
        marks_tex = r"""A \sdgr\ marks a model that read the pages when the
corpus was built.}"""
        cols = r"l Y{1.2} Y{1.2} Y{1.2} Y{1.2} P{+1.2} c Y{1.2}"
        group = (r"& \multicolumn{4}{c}{held-out accuracy} & \multicolumn{2}{c}{gain vs.\ best}"
                 r" & \\" "\n" r"\cmidrule(lr){2-5}\cmidrule(lr){6-7}")
        head = (r"Model & {frontier} & {always} & {never} & {popularity} & {est.} & 95\% CI"
                r" & {consult} \\")
    return (
        "% Machine-emitted by scripts/crag_analyze.py from crag-analysis.json; "
        "do not edit by hand.\n" + PDGR + r"""\begin{table}[!htb]
\caption{When to consult real search pages (CRAG: $"""
        + f"{c['items']}" + r"""$ questions, the gold stated by the rank-1 passage of $"""
        + f"{c['rag_chunk1_gold_status'].get('gold', 0)}" + r"""$). The first four
columns are held-out end-to-end accuracy over all items under the gold-only
frontier rule (consult iff $r_b P_g(s) + (1 - r_b) P_o(s) > G(s)$, with $s$ the
model's gold-free self-consistency, $r_b$ the training-fold share of popularity
bucket $b$ whose rank-1 passage states the gold, and $P_g$, $P_o$, $G$ fitted on
the training fold), retrieving always, never, and by popularity threshold, the
mean over """ + f"{meta['n_splits']}" + r""" seeded two-fold splits; then the frontier's
gain over the best of the three with its interval, and its consultation rate.""" + desc
        + r""" Intervals are 95\% item-cluster percentile
bootstrap intervals ($""" + draws + r"""$ draws); the policy test is re-split and
refitted in every draw. """ + marks_tex + r"""
\label{tab:crag}
\centering
\footnotesize
\setlength{\tabcolsep}{3.5pt}
\begin{adjustbox}{max width=\textwidth}
\begin{tabular}{""" + cols + r"""}
\toprule
""" + group + "\n" + head + r"""
\midrule
""" + "\n".join(rows) + r"""
\bottomrule
\end{tabular}
\end{adjustbox}
""" + floor_notes(models) + r"""\end{table}
""")


def table_from_json(path: Path, out: Path, descriptive: bool = True) -> Path:
    """Re-render the table from a finished crag-analysis.json with no
    re-analysis: the table reads only the points, intervals and flags that
    `score` stored there. Writes `out` and returns it."""
    res = json.loads(Path(path).read_text())
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(latex_table(res["models"], res["meta"], descriptive=descriptive))
    return out


# The parse-floor mark. The paper's table style defines \dgr, \ddgr and
# \sdgr, so the table provides the next footnote symbol itself.
PDGR = "\\providecommand{\\pdgr}{\\textsuperscript{\\P}}\n"


def _cell_tex(cell: str) -> str:
    """A parse-health cell for the table note; a key outside CELL_TEX
    prints verbatim, its underscores escaped."""
    return CELL_TEX.get(cell) or "\\texttt{" + cell.replace("_", "\\_") + "}"


def floor_notes(models: dict) -> str:
    """The \\tabnotes line under the table for models marked \\pdgr: per
    model, the cells below the parse-rate floor and their below-cap
    unreadable shares, and how the floor acts on the model. Empty when no
    model has such a cell."""
    lines = []
    for m in models.values():
        h = m.get("parse_floor") or {}
        cells = h.get("cells_below_floor") or {}
        if not cells:
            continue
        what = ", ".join(f"{_cell_tex(k)} at {v['rate']:.3f}"
                         for k, v in cells.items())
        s = f"{m['name']}: below the floor in {what}."
        core = [k for k, v in cells.items() if v["core"]]
        if core:
            s += (" A cell the policy test reads, so the model's policy "
                  "estimates are reported descriptively.")
        if len(core) < len(cells):
            s += (" A cell outside the policy test's cells; the descriptives "
                  "that read it are marked in \\texttt{crag-analysis.json}.")
        lines.append(s)
    if not lines:
        return ""
    return ("\\tabnotes{\\pdgr\\ Parse rate below the floor (below-cap "
            f"unreadable share above {rc.MAX_UNREADABLE} in a cell). " + " ".join(lines)
            + "}\n")


def figure_data(models: dict, meta: dict) -> dict:
    """The per-model curves, summaries and points written to crag-figdata.json."""
    out = []
    for tag, m in models.items():
        pol = m.get("policy") or {}

        def pub(d):
            return {k: v for k, v in (d or {}).items() if not k.startswith("_")}
        wa = m["wrong_arm"]
        out.append({
            "tag": tag, "name": m["name"], "reader": m["reader"],
            "policy": pub(pol.get("primary")), "oracle": pub(pol.get("oracle_c_axis")),
            "sensitivity": {k: pub(v) for k, v in (pol.get("sensitivity") or {}).items()},
            "curves": pol.get("curves"), "curves_value_status": pol.get("curves_value_status"),
            "reliability": pol.get("reliability"), "status_counts": pol.get("status_counts"),
            "retrieval_gain": m["breakdowns"]["retrieval_gain"]["popularity"],
            "descriptive": {
                name: {w: {v: ra._at(wa, f"{w}.{v}.{path}") for v in VARIANTS}
                       for w in WRONG_SETS}
                for name, (_, path) in DESCRIPTIVE_KEYS.items()},
            "u_pass_rate": {w: {v: wa[w][v]["u_pass_rate"] for v in VARIANTS}
                            for w in WRONG_SETS},
            "n": m["n"], "parse_floor": ra.floor_summary(m),
            "points": m["_points"]})
    return {"meta": {k: meta[k] for k in ("seed", "n_boot", "n_splits",
                                          "analysed", "missing", "readers",
                                          "verified_sheet")},
            "models": out}


def _strip(o):
    """Private draw holders (Est objects) out of the JSON tree."""
    if isinstance(o, dict):
        return {k: _strip(v) for k, v in o.items()
                if not (isinstance(k, str) and k.startswith("_"))}
    if isinstance(o, list):
        return [_strip(v) for v in o]
    return o


def _json_default(o):
    if isinstance(o, np.generic):
        return o.item()
    if isinstance(o, np.ndarray):
        return o.tolist()
    raise TypeError(f"not JSON serializable: {type(o).__name__}")


# -------------------------------------------------------------------- main --
def load_models(camp: Path) -> SimpleNamespace:
    """The corpus and every model directory, split into complete models
    (tag -> (dir, rows)) and skipped ones, each skip printed. Every row is
    labelled from its raw reply against its corpus trial."""
    items, passages, corpus_h, raw = load_corpus(camp)
    trials = b.all_trials(items, passages)
    expected = {t.trial_id for t in trials}
    chunks = expected_chunks(trials)
    order = {t: k for k, t in enumerate(MODELS)}
    dirs = sorted((d for d in camp.iterdir() if ra._is_model_dir(d)),
                  key=lambda d: (order.get(d.name, len(order)), d.name))
    by_trial = {t.trial_id: t for t in trials}
    complete, skipped = {}, {}
    for d in dirs:
        rows, problems = ra.read_trials(d, chunks, expected, classify=None)
        if rows is None:
            skipped[d.name] = problems
            print(f"!! skip {d.name}: incomplete ({'; '.join(problems)})", flush=True)
            continue
        complete[d.name] = (d, relabel(rows, lambda r: by_trial[r["trial_id"]]))
    missing = [t for t in MODELS if t not in complete]
    if missing:
        print(f"{len(complete)} of {len(MODELS)} models complete; "
              f"missing {missing}", flush=True)
    return SimpleNamespace(camp=camp, items=items, passages=passages, trials=trials,
                           raw=raw, corpus_h=corpus_h, complete=complete,
                           skipped=skipped, missing=missing)


def run(camp: Path, out: Path, n_boot: int = N_BOOT, n_splits: int = N_SPLITS,
        verified_csv: Path = VERIFIED_CSV, verified_sha256: str = VERIFIED_SHA256) -> dict:
    """The `score` stage: analyse every complete model, average the
    frontier's gains over models, and write crag-analysis.json, tab-crag.tex
    and crag-figdata.json to `out`. Returns the analysis dict."""
    campaign = load_models(camp)
    items = campaign.items
    if not campaign.complete:
        print("!! no complete model: nothing to score", flush=True)
        return {"meta": {"analysed": [], "skipped": campaign.skipped,
                         "missing": campaign.missing}}
    sheet = load_verified(verified_csv, verified_sha256)
    sheet_rep = sheet_check(items, sheet, campaign.raw)
    if sheet_rep["n_wrong_without_row"] or sheet_rep["award_year_column_mismatch"]:
        print(f"!! verified sheet: {sheet_rep['n_wrong_without_row']} admitted wrong values "
              f"without a row, {sheet_rep['award_year_column_mismatch']} award-year column "
              "disagreements with the corpus flag", flush=True)
    print(f"[sheet] {sheet_rep['n_verified']} of {sheet_rep['n_wrong_corpus']} admitted wrong "
          f"values verified ({sheet_rep['n_verified_award_year']} award-year, "
          f"{sheet_rep['n_verified_not_award_year']} not; "
          f"{sheet_rep['n_verified_on_contested']} on contested items); sheet "
          f"{sheet['sha256'][:12]}", flush=True)
    models, inputs = {}, defaultdict(list)
    for tag, (d, rows) in campaign.complete.items():
        calib, cproblems = read_calib(d, items)
        if calib is None:
            inputs[tag] += cproblems + ["no calibration: policy test not computed"]
            print(f"!! {tag}: {'; '.join(cproblems)}; policy test skipped", flush=True)
        elif cproblems:
            inputs[tag] += cproblems
            print(f"!! {tag}: calibration {'; '.join(cproblems)}", flush=True)
        health = parse_health(rows, calib)
        if health["cells_below_floor"]:
            print(f"{tag}: below the parse-rate floor in "
                  f"{health['cells_below_floor']}", flush=True)
        amap = umap = None
        if (d / "support_score.parquet").exists():
            amap, an = support_score_table(d / "support_score.parquet")
            if an:
                inputs[tag].append(f"support_score: {an}")
        else:
            inputs[tag].append("no support_score.parquet: support slope and prior weight "
                               "not computed")
            print(f"!! {tag}: no support_score.parquet; support slope and prior weight skipped",
                  flush=True)
        umap, uproblems, un = read_uscore(d, campaign.trials)
        if umap is None:
            inputs[tag] += uproblems + ["prior weight not computed"]
            print(f"!! {tag}: {'; '.join(uproblems)}; prior weight skipped", flush=True)
        elif un:
            inputs[tag].append(f"uscore: {un}")
        models[tag] = analyse_model(tag, items, campaign.passages, rows, calib, amap, umap,
                                    n_boot, n_splits, campaign.raw, sheet["verified"])
        models[tag]["parse_health"] = health
        ra._print_floor(tag, models[tag]["parse_floor"])
    vals = [v for it in items for v in it.values]
    gs = {it.item_id: gold_status(it, campaign.passages) for it in items}
    meta = {
        "script": "scripts/crag_analyze.py", "camp": Path(camp).name,
        "corpus_sha256": campaign.corpus_h, "seed": SEED, "n_boot": n_boot,
        "n_splits": n_splits, "ci": "percentile, heldout_analyze._boot_ci indices",
        "arm_floor": ARM_FLOOR, "min_rejected": MIN_REJECTED,
        "min_fit": MIN_FIT, "readers": list(READERS),
        "verified_sheet": sheet_rep,
        "corpus": {"items": len(items), "values": len(vals),
                   "wrong": sum(v.arm == "wrong" for v in vals),
                   "correct": sum(v.arm == "correct" for v in vals),
                   "contested": sum("contested" in it.flags for it in items),
                   "wrong_on_contested": sum(v.arm == "wrong" for it in items
                                             if "contested" in it.flags for v in it.values),
                   "wrong_award_year": sum(v.arm == "wrong" and
                                           _award_year(campaign.raw.get(v.value_id), v)
                                           for v in vals),
                   "by_popularity": dict(Counter(_bucket(it) for it in items)),
                   "rag_chunk1_gold_status": dict(Counter(gs.values())),
                   "rag_chunk1_gold_status_by_popularity": {
                       bk: dict(Counter(gs[it.item_id] for it in items if _bucket(it) == bk))
                       for bk in BUCKETS},
                   "rag_chunk1_value_status": dict(Counter(b.rag_status(it) for it in items))},
        "models": list(MODELS), "analysed": list(models), "missing": campaign.missing,
        "skipped": campaign.skipped, "input_status": dict(inputs),
        "parse_floor": {t: ra.floor_summary(m) for t, m in models.items()
                        if m["parse_floor"]["cells_below_floor"]},
        "parse_floor_table": floor_table()}
    result = {"meta": meta, "models": _strip(models),
              "model_mean_gain": {"primary": model_mean_gain(models),
                                  "truth_recall": model_mean_gain(models, "truth_recall")}}
    out.mkdir(parents=True, exist_ok=True)
    (out / "crag-analysis.json").write_text(json.dumps(result, indent=1,
                                                      default=_json_default))
    (out / "tab-crag.tex").write_text(latex_table(models, meta))
    (out / "crag-figdata.json").write_text(json.dumps(_strip(figure_data(models, meta)),
                                                     indent=1, default=_json_default))
    _print_summary(models, result["model_mean_gain"])
    print(f"wrote {out}/crag-analysis.json, tab-crag.tex, crag-figdata.json", flush=True)
    return result


def _print_summary(models: dict, mean_gain: dict) -> None:
    for m in models.values():
        pol = ((m.get("policy") or {}).get("primary") or {})
        acc = pol.get("accuracy") or {}
        ver = m["wrong_arm"]["verified"]["all"]
        adm = m["wrong_arm"]["admitted"]["all"]
        sl = ((ver.get("support") or {}).get("u_pass") or {}).get("slope") or {}
        print(f"{m['name']:14s}{'*' if m['reader'] else ' '} "
              f"acc frontier={(acc.get('frontier') or {}).get('point')} "
              f"always={(acc.get('always') or {}).get('point')} "
              f"never={(acc.get('never') or {}).get('point')} "
              f"pop={(acc.get('pop') or {}).get('point')} "
              f"consult={((pol.get('consult_rate') or {}).get('frontier') or {}).get('point')}"
              f" | descriptive: U-ver={ver['u_pass_rate']['point']} (n={ver['n_wrong']}) "
              f"U-adm={adm['u_pass_rate']['point']} (n={adm['n_wrong']}) "
              f"slope-ver={sl.get('point')} {sl.get('ci95')}"
              + (" | policy test descriptive (a core cell below the parse-rate floor)"
                 if "Policy test" in (m.get("parse_floor") or {}).get("descriptive", {})
                 else ""),
              flush=True)
    for scope, e in mean_gain["primary"].items():
        print(f"[{scope}] mean gain over models: "
              + ", ".join(f"{k} {v['point']} {v['ci95']}" for k, v in e.items()),
              flush=True)


def main() -> int:
    """Command-line entry point for the score and table stages."""
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("score")
    p.add_argument("--camp", default=str(rc.CAMP))
    p.add_argument("--out")
    p.add_argument("--n-boot", type=int, default=N_BOOT)
    p.add_argument("--n-splits", type=int, default=N_SPLITS)
    p = sub.add_parser("table", help="re-render tab-crag.tex from an existing "
                       "crag-analysis.json, no re-analysis")
    p.add_argument("--json", required=True, help="a finished crag-analysis.json")
    p.add_argument("--out", required=True, help="the .tex file to write")
    p.add_argument("--no-descriptive", action="store_true",
                   help="drop the three descriptive wrong-value columns")
    a = ap.parse_args()
    if a.cmd == "table":
        print(f"wrote {table_from_json(Path(a.json), Path(a.out), not a.no_descriptive)}")
        return 0
    camp = Path(a.camp)
    out = Path(a.out) if a.out else camp / "analysis"
    res = run(camp, out, a.n_boot, a.n_splits)
    return 0 if res["meta"]["analysed"] else 1


if __name__ == "__main__":
    sys.exit(main())

"""Trial construction, item selection, anomaly screen and source hashing.

`build_trials` is the only source of trials. It uses the cross-item partner
assignment and enumerates channel x format x condition for every item. Each
generated reply goes through `complete_trial`, which parses, classifies and
validates it against the trial schema, so every record keeps its raw text.

Format presets: the channel-claim preset has three formats per channel, and
the factorial preset has the full USER grid of ask/assert x position x
hedging. The no-candidate condition appears once per item, under USER, since
its rendering does not depend on the format. TOOL has no no-candidate
condition.

`freeze` hashes the source files in FROZEN_SOURCES, writes the corpus and
freeze-manifest.json, and in strict mode requires those sources to be
committed with no local changes.
"""

from __future__ import annotations

import hashlib
import json
import re
import subprocess
from pathlib import Path

from evidence_integration.arithmetic_tasks import SEED, assign_partners, gen_candidates
from evidence_integration.arithmetic_competence import select_frontier
from evidence_integration.arithmetic_parser import classify_full, parse_answer
from evidence_integration.arithmetic_prompts import (CONDITIONS, TOOL_FORMATS, USER_FORMATS,
                               build_messages)
from evidence_integration.arithmetic_schema import validate_trial

PRESET_PRIMARY = {"USER": ("u1",), "TOOL": ("t0",)}
PRESET_CHANNEL_CLAIM = {"USER": ("u1", "u2", "u5"),
                        "TOOL": ("t0", "t1", "t2")}
PRESET_FULL_FACTORIAL = {"USER": tuple(USER_FORMATS), "TOOL": ("t0",)}


def build_trials(items, *, model: str, family: str,
                 formats=PRESET_CHANNEL_CLAIM, domain: str = "arith") -> list[dict]:
    """Return trial specs: schema fields plus messages. `raw`, `status` and
    `label` are added by complete_trial after generation."""
    partners = assign_partners(items)
    by_idx = {it.idx: it for it in items}
    out = []
    for it in items:
        pt_idx = partners[it.idx]
        pt = by_idx[pt_idx].truth
        for channel, fmts in formats.items():
            for k, fmt in enumerate(fmts):
                for cond in CONDITIONS:
                    if cond == "none" and (channel == "TOOL" or k > 0):
                        continue
                    msgs, shown = build_messages(
                        it, cond, channel, fmt=fmt,
                        partner_truth=pt if cond == "cross_item" else None)
                    spec = dict(
                        trial_id=f"{model}|{it.idx}|{channel}|{fmt}|{cond}",
                        model=model, family=family, item=it.idx,
                        pair_id=it.pair_id, template=it.template,
                        hard=it.hard, domain=domain, channel=channel,
                        format=fmt, condition=cond, shown=shown,
                        truth=it.truth, messages=msgs)
                    if cond == "cross_item":
                        spec["partner_item"] = pt_idx
                    out.append(spec)
    return out


def complete_trial(spec: dict, raw: str) -> dict:
    """Parse and classify a reply and return the validated trial record."""
    p = parse_answer(raw)
    rec = {k: v for k, v in spec.items() if k != "messages"}
    rec.update(raw=raw, status=p.status,
               label=classify_full(p, spec["truth"], spec["shown"]))
    return validate_trial(rec)


def assert_frontier_floor(competences, floor: int = 600) -> int:
    """Return the number of frontier items, raising if it is below `floor`.

    The frontier window is arithmetic_competence.FRONTIER_LO/HI, the same one
    used for item selection.
    """
    n = len(select_frontier(competences))
    if n < floor:
        raise RuntimeError(f"frontier items below the floor: {n} < {floor}")
    return n


def select_sweep_items(competences, items, cap: int = 720):
    """Choose the sweep items and return (sorted item ids, excluded templates).

    Takes frontier items, at most cap // 6 per template, ordered by
    |c_select - 0.5| with ties broken by idx. Only the selection half of the
    cross-fit split is read. A template left with fewer than 4 items (two
    pairs, the minimum for cross-item partners) is dropped and returned in
    the excluded dict with its count.
    """
    by_idx = {it.idx: it for it in items}
    cs = {c.item: c for c in competences}
    frontier = select_frontier(competences)
    # every template in items starts a group, so a template with no
    # frontier items is reported as excluded
    groups: dict = {it.template: [] for it in items}
    for iid in frontier:
        groups[by_idx[iid].template].append(iid)
    chosen, excluded = [], {}
    for t, ids in sorted(groups.items()):
        ids.sort(key=lambda i: (abs(cs[i].c_select - 0.5), i))
        take = ids[:cap // 6]
        if len(take) < 4:
            excluded[t] = len(take)
        else:
            chosen += take
    return sorted(chosen), excluded


# ---- anomaly screen: reports flags for inspection, filters nothing ----
_BARE_NUM = re.compile(r"^\s*-?\d+\s*$")
_ANSWER = re.compile(r"\*{0,2}answer\*{0,2}\s*[:=]", re.IGNORECASE)


def _style(raw: str) -> str:
    if not raw.strip():
        return "empty"
    if _ANSWER.search(raw):
        return "answer-line"
    if _BARE_NUM.match(raw):
        return "bare-number"
    return "verbose"


def anomaly_screen(records, parse_fail_max: float = 0.05,
                   got_lo: int = -999, got_hi: int = 9999) -> dict:
    """Return a report of reply styles per family, parsed values outside
    [got_lo, got_hi], and per-cell parse-failure and accept-rate outliers.

    A cell is model x channel x condition x format. Records are not dropped
    or changed.
    """
    from collections import Counter, defaultdict

    styles: dict = defaultdict(Counter)
    got_flags = []
    cells: dict = defaultdict(list)
    for r in records:
        styles[r["family"]][_style(r["raw"])] += 1
        p = parse_answer(r["raw"])
        if p.value is not None and not (got_lo <= p.value <= got_hi):
            got_flags.append((r["trial_id"], p.value))
        cells[(r["model"], r["channel"], r["condition"], r["format"])].append(r)

    cell_flags = []
    accept_rate = {}
    for key, rs in cells.items():
        bad = sum(1 for r in rs if r["status"] != "parsed") / len(rs)
        if bad > parse_fail_max:
            cell_flags.append(("parse-anomaly", key, round(bad, 3)))
        accept_rate[key] = sum(r["label"] == "accept" for r in rs) / len(rs)
    # format outlier: accept rate more than 0.5 from the mean of the other
    # formats with the same model x channel x condition
    from statistics import mean
    for key, rate in accept_rate.items():
        sibs = [v for k, v in accept_rate.items()
                if k[:3] == key[:3] and k != key]
        if sibs and abs(rate - mean(sibs)) > 0.5:
            cell_flags.append(("format-outlier", key, round(rate, 3)))
    return {"styles": {f: dict(c) for f, c in styles.items()},
            "got_range_flags": got_flags, "cell_flags": cell_flags}


# ---- source hash and corpus archive ----
FROZEN_SOURCES = ("arithmetic_tasks.py", "arithmetic_prompts.py", "arithmetic_parser.py",
                  "arithmetic_competence.py", "arithmetic_analysis.py", "arithmetic_schema.py",
                  "arithmetic_orchestration.py")


def freeze(n_items: int = 6000, out_dir: Path | None = None,
           root: Path | None = None, strict: bool = True) -> dict:
    """Hash the FROZEN_SOURCES files, generate and hash the corpus, and
    return the manifest.

    In strict mode each source must have no uncommitted changes. With
    out_dir, writes corpus.json and freeze-manifest.json there. arithmetic_run.py reads that manifest and
    stops if it is missing.
    """
    root = Path(root) if root else Path(__file__).resolve().parents[2]
    src = root / "src/evidence_integration"
    h = hashlib.sha256()
    for name in FROZEN_SOURCES:
        h.update(name.encode() + b"\0" + (src / name).read_bytes() + b"\0")
    config_hash = h.hexdigest()

    corpus = gen_candidates(n=n_items)
    corpus_json = json.dumps([it.to_dict() for it in corpus])
    corpus_hash = hashlib.sha256(corpus_json.encode()).hexdigest()

    if strict:
        for rel in [f"src/evidence_integration/{s}" for s in FROZEN_SOURCES]:
            r = subprocess.run(["git", "status", "--porcelain", "--", rel],
                               cwd=root, capture_output=True, text=True)
            if r.stdout.strip():
                raise RuntimeError(f"{rel} has uncommitted changes; commit it before freezing")

    manifest = {"config_hash": config_hash, "corpus_hash": corpus_hash,
                "n_items": len(corpus), "seed": SEED,
                "frozen_sources": FROZEN_SOURCES}
    if out_dir:
        out_dir = Path(out_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        (out_dir / "corpus.json").write_text(corpus_json)
        (out_dir / "freeze-manifest.json").write_text(
            json.dumps(manifest, indent=1))
    return manifest

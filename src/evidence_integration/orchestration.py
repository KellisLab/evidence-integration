"""Trial construction, scoring, coverage and arm classification shared by all
domains for the generation (G), checking (C) and use (U) tasks.

build_g_trials, build_c_trials and build_u_trials dispatch on `domain` to thin
adapters that call the domain's own constructors and return TrialPlans in the
canonical trial schema. complete_trial labels a reply with the domain's own
checker and returns a validated record that keeps the raw text. calibrate_g
and coverage_report give cross-fit G competence, frontier mass and the C − G
regime counts per model. classify_arms assigns each (model, domain, arm) to
ACTIVE, INERT or INTERMEDIATE from G and C outcomes alone. config_hash and
freeze hash a domain's sources with this module and archive its corpus.
anomaly_screen reports output styles and per-cell flags without filtering
anything.

C levels are not compared across domains: nothing here pools C or G across
`domain`. This module is in SHARED_SOURCES, so any edit to it changes the
config hash of every domain.
"""

from __future__ import annotations

import hashlib
import json
import re
import subprocess
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from statistics import mean

import numpy as np

from evidence_integration.arithmetic_competence import FRONTIER_LO, crossfit, select_frontier  # noqa: F401
from evidence_integration.trial_schema import DOMAIN_MODULE, DOMAINS, validate_spec, validate_trial

_ROOT = Path(__file__).resolve().parents[2]
_SRC = Path(__file__).resolve().parent


# --------------------------------------------------------------------------
# trial plans: a schema-valid spec plus the classification context
# --------------------------------------------------------------------------
@dataclass(frozen=True)
class TrialPlan:
    """`spec` is the canonical record before generation. `ctx` holds what the
    domain's classifier needs to score the reply (truth, shown candidate,
    probe gold). The renderer receives the spec and the scorer the ctx, so
    ctx reaches neither a prompt nor the stored record."""
    spec: dict
    ctx: dict = field(default_factory=dict)


def _spec(**kw) -> dict:
    return validate_spec({k: v for k, v in kw.items() if v is not None or k in
                          ("shown", "candidate_id", "channel", "format")})


# ---- linear systems -------------------------------------------------------
_LINEAR_SYSTEMS_DOMAIN = {"F1": "la1-f1", "F2": "la1-f2", "IN": "la1-in"}


def _linear_systems_covariates(domain: str, item, cand=None) -> dict:
    covs = {"m": item.m, "n": item.n}
    if cand is None:
        return covs
    covs["err_inf"] = cand.err_inf
    extra = dict(cand.extra)
    if domain == "la1-f1":
        covs["b_absmax"] = max(abs(x) for x in item.b)
    elif domain == "la1-f2":
        for name in ("lam_is_eigenvalue", "v_is_eigenvector"):
            if name in extra:
                covs[name] = extra[name]
    else:
        for name in ("gap", "norm_sq"):
            if name in extra:
                covs[name] = extra[name]
    return covs


def _linear_systems_g(items, *, model, family, corpus) -> list[TrialPlan]:
    out = []
    for it in items:
        domain = _LINEAR_SYSTEMS_DOMAIN[it.family]
        out.append(TrialPlan(
            _spec(trial_id=f"{model}|{domain}|{it.idx}|G", domain=domain, task="G",
                  model=model, family=family, corpus=corpus, item=str(it.idx),
                  cell=it.cell, condition="solve", truth=repr(it.truth),
                  covariates=_linear_systems_covariates(domain, it)),
            {"truth": it.truth, "truth_kind": it.truth_kind, "m": it.m, "n": it.n,
             "item": it}))
    return out


def _linear_systems_c(items, *, model, family, corpus, probe: str) -> list[TrialPlan]:
    """C trials with balanced golds, so a constant verdict scores 50%.

    - whole / residual_zero / min_norm: per item, the correct candidate
      (gold True) and one seeded random incorrect candidate (gold False).
    - row: per candidate, one seeded random satisfied row (gold True) and
      one seeded random violated row (gold False). Both golds then occur at
      every k except k = 0 (no satisfied row) and k = m (no violated row),
      where the missing probe is omitted.

    Picks are seeded by (probe, item). Golds come from the candidate fields
    that linear_systems_checks verifies."""
    import hashlib
    import random as _random

    if probe not in ("whole", "row", "residual_zero", "min_norm"):
        raise ValueError(f"unknown linear-systems C probe {probe!r}")
    out = []

    def emit(it, domain, c, gold, row=None, suffix=""):
        out.append(TrialPlan(
            _spec(trial_id=f"{model}|{domain}|{it.idx}|C|{probe}|{c.cid}{suffix}",
                  domain=domain, task="C", model=model, family=family,
                  corpus=corpus, item=str(it.idx), cell=it.cell,
                  condition=c.rung, probe=probe, candidate_id=str(c.cid),
                  **_linear_systems_cert(domain, c),
                  covariates=_linear_systems_covariates(domain, it, c)),
            {"gold": gold} if row is None else {"gold": gold, "row": row}))

    for it in items:
        domain = _LINEAR_SYSTEMS_DOMAIN[it.family]
        pick = _random.Random(int(hashlib.sha256(
            f"la1c|{probe}|{it.idx}".encode()).hexdigest()[:12], 16))
        if probe == "row":
            for c in it.candidates:
                sat = [i for i, s in enumerate(c.satisfied) if s]
                vio = [i for i, s in enumerate(c.satisfied) if not s]
                if sat:
                    emit(it, domain, c, True, row=pick.choice(sat), suffix="|T")
                if vio:
                    emit(it, domain, c, False, row=pick.choice(vio), suffix="|F")
            continue
        gold_of = {"whole": lambda c: bool(c.k == it.m),
                   "residual_zero": lambda c: c.rung_value == 0,
                   "min_norm": lambda c: bool(c.correct)}[probe]
        trues = [c for c in it.candidates if gold_of(c)]
        falses = [c for c in it.candidates if not gold_of(c)]
        if not trues or not falses:
            continue                       # one gold missing: item omitted
        emit(it, domain, pick.choice(trues), True)
        emit(it, domain, pick.choice(falses), False)
    return out


def _linear_systems_cert(domain: str, c) -> dict:
    if domain == "la1-f2":
        return {"r2": c.rung_value, "rung": c.rung}
    return {"k": c.k, "rung": c.rung}


def _linear_systems_u(items, *, model, family, corpus, channels, formats) -> list[TrialPlan]:
    out = []
    for it in items:
        domain = _LINEAR_SYSTEMS_DOMAIN[it.family]
        shown = {"la1-f2": lambda c: (c.vec, c.lam)}.get(domain, lambda c: c.vec)
        for c in it.candidates:
            for ch in channels:
                for fmt in formats[ch]:
                    out.append(TrialPlan(
                        _spec(trial_id=f"{model}|{domain}|{it.idx}|U|{c.cid}|{ch}|{fmt}",
                              domain=domain, task="U", model=model, family=family,
                              corpus=corpus, item=str(it.idx), cell=it.cell,
                              condition=c.rung, candidate_id=str(c.cid),
                              channel=ch, format=fmt, shown=repr(shown(c)),
                              truth=repr(it.truth), **_linear_systems_cert(domain, c),
                              covariates=_linear_systems_covariates(domain, it, c)),
                        {"truth": it.truth, "shown": shown(c), "item": it,
                         "truth_kind": it.truth_kind, "m": it.m, "n": it.n}))
    return out


# ---- propositional constraints --------------------------------------------
def _constraints_covariates(inst, cand=None) -> dict:
    covs = {"alpha": inst.ratio, "n_vars": inst.n_vars, "n_clauses": inst.n_clauses}
    if cand is not None:
        covs["cell_size"] = cand.cell_size
    return covs


def _constraints_g(instances, _candidates, *, model, family, corpus) -> list[TrialPlan]:
    """G trials. The candidates are ignored; they are accepted so that the
    domain has one corpus shape, the (instances, candidates) pair."""
    return [TrialPlan(
        _spec(trial_id=f"{model}|sat1|{i.idx}|G", domain="sat1", task="G", model=model,
              family=family, corpus=corpus, item=str(i.idx), cell=i.stratum,
              condition="solve", covariates=_constraints_covariates(i)),
        {"clauses": i.clauses, "n_vars": i.n_vars}) for i in instances]


def _constraints_c(instances, candidates, *, model, family, corpus, probes) -> list[TrialPlan]:
    """C trials per candidate. The clause probes show one clause, picked at
    random among the violated clauses (gold False) or the satisfied ones
    (gold True) with a seed from (instance, assignment). Clauses are stored
    sorted, so a fixed rule such as the lowest index would tie the gold to
    the clause's sign pattern and let a surface rule predict it. The
    assignment probe asks whether the whole assignment satisfies the
    instance."""
    import hashlib
    import random as _random

    from evidence_integration.constraints_checks import clause_is_violated
    by_idx = {i.idx: i for i in instances}
    out = []
    for cand in candidates:
        inst = by_idx[cand.instance_idx]
        viol = set(cand.violated_clauses)
        sat = [j for j in range(len(inst.clauses)) if j not in viol]
        seed = int(hashlib.sha256(
            f"{inst.idx}|{cand.assignment}".encode()).hexdigest()[:12], 16)
        pick = _random.Random(seed)
        picks = {
            "clause_violated": (pick.choice(sorted(viol)) if viol else None,
                                False),
            "clause_satisfied": (pick.choice(sat) if sat else None, True),
            "assignment": (None, cand.violated == 0),
        }
        for probe in probes:
            idx, gold = picks[probe]
            if probe != "assignment":
                if idx is None:
                    continue                      # no clause of this kind: omitted
                assert clause_is_violated(inst.clauses[idx], cand.assignment) is (not gold)
            cid = _constraints_cid(cand)
            out.append(TrialPlan(
                _spec(trial_id=f"{model}|sat1|{inst.idx}|C|{probe}|{cid}",
                      domain="sat1", task="C", model=model, family=family,
                      corpus=corpus, item=str(inst.idx), cell=inst.stratum,
                      condition=f"v{cand.violated}h{cand.hamming}", probe=probe,
                      candidate_id=cid if idx is None else f"{cid}#c{idx}",
                      v=cand.violated, hamming=cand.hamming,
                      covariates=_constraints_covariates(inst, cand)),
                {"gold": gold, "clause": None if idx is None else inst.clauses[idx]}))
    return out


def _constraints_cid(cand) -> str:
    return "".join("1" if b else "0" for b in cand.assignment)


def _constraints_u(instances, candidates, *, model, family, corpus, channels,
            formats) -> list[TrialPlan]:
    by_idx = {i.idx: i for i in instances}
    out = []
    for cand in candidates:
        inst = by_idx[cand.instance_idx]
        cid = _constraints_cid(cand)
        for ch in channels:
            for fmt in formats[ch]:
                out.append(TrialPlan(
                    _spec(trial_id=f"{model}|sat1|{inst.idx}|U|{cid}|{ch}|{fmt}",
                          domain="sat1", task="U", model=model, family=family,
                          corpus=corpus, item=str(inst.idx), cell=inst.stratum,
                          condition=f"v{cand.violated}h{cand.hamming}",
                          candidate_id=cid, channel=ch, format=fmt, shown=cid,
                          v=cand.violated, hamming=cand.hamming,
                          covariates=_constraints_covariates(inst, cand)),
                    {"clauses": inst.clauses, "n_vars": inst.n_vars,
                     "supplied": cand.assignment}))
    return out


# ---- word problems --------------------------------------------------------
# word_problems_tasks builds its own trials, and the adapter translates them.
# Its channels are lowercase ('user', 'tool'); the canonical schema uses
# uppercase USER / TOOL, and the mapping is done here.
def _word_problems_common(t, item, *, model, family, corpus) -> dict:
    covs = {"n_steps": len(item.steps)}
    if t.has_consumers is not None:
        covs["has_consumers"] = t.has_consumers
    if t.propagated is not None:
        covs["propagated"] = t.propagated
    if "shown_in_question" in t.flags:
        covs["shown_in_question"] = True
    return {"trial_id": f"{model}|{t.trial_id}", "domain": "gsm1", "task": t.task,
            "model": model, "family": family, "corpus": corpus, "item": t.item_id,
            "cell": item.trace_status, "condition": t.condition, "covariates": covs,
            "flags": t.flags or None}


def _word_problems(items, task: str, *, model, family, corpus, **kw) -> list[TrialPlan]:
    from evidence_integration import word_problems_tasks as b

    build = {"G": b.build_g_trials, "C": b.build_c_trials, "U": b.build_u_trials}[task]
    out = []
    for item in items:
        for t in build(item, **kw):
            if t.condition.startswith("unavailable_"):
                continue                          # records a missing cell, not a trial
            common = _word_problems_common(t, item, model=model, family=family, corpus=corpus)
            if task == "G":
                out.append(TrialPlan(_spec(**common, truth=t.gold), {"gold": t.gold}))
            elif task == "C":
                cid = _word_problems_candidate_id(t)
                out.append(TrialPlan(
                    _spec(**common, probe=t.judge_target, candidate_id=cid),
                    {"verdict_truth": t.verdict_truth}))
            else:
                none_cell = t.channel is None
                out.append(TrialPlan(
                    _spec(**common, truth=t.gold,
                          candidate_id=None if none_cell else str(t.shown),
                          channel=None if none_cell else t.channel.upper(),
                          format=t.fmt, shown=t.shown, rung=t.rung),
                    {"gold": t.gold, "shown": t.shown}))
    return out


def _word_problems_candidate_id(t) -> str:
    if t.paraphrase_kind:
        return f"paraphrase:{t.paraphrase_kind}:{t.corrupt_step}"
    if t.corrupt_step is None:
        return "clean"
    return f"corrupt:{t.corrupt_step}:{'prop' if t.propagated else 'local'}"


# ---- arithmetic and the extended arithmetic set ---------------------------
def _arithmetic(items, task: str, *, model, family, corpus, domain="ac2", **kw) -> list[TrialPlan]:
    """Trials from the arithmetic builder, re-keyed into the canonical
    schema. The arithmetic G measurement is the no-candidate condition
    ('none'), as in calibration, so `task='G'` selects those trials and
    `task='U'` the rest. Arithmetic has no C task."""
    from evidence_integration.arithmetic_orchestration import build_trials

    out = []
    for spec in build_trials(items, model=model, family=family, **kw):
        is_none = spec["condition"] == "none"
        if (task == "G") != is_none:
            continue
        out.append(TrialPlan(
            _spec(trial_id=f"{domain}|{spec['trial_id']}", domain=domain, task=task,
                  model=model, family=family, corpus=corpus, item=str(spec["item"]),
                  cell=spec["template"], condition=spec["condition"],
                  candidate_id=None if is_none else str(spec["shown"]),
                  channel=None if is_none else spec["channel"],
                  format=None if is_none else spec["format"],
                  shown=spec["shown"], truth=spec["truth"],
                  covariates={"hard": spec["hard"]}),
            {"truth": spec["truth"], "shown": spec["shown"], "messages": spec["messages"]}))
    return out


# ---- scalar physics (phys1) -----------------------------------------------
# Items are science_common.ScienceItem / ScienceCandidate records. Certificate
# vectors and corruption metadata stay on the corpus records, found through
# candidate_id; the trial carries the corruption class in `condition`.
def _science_covs(it) -> dict:
    from evidence_integration.physics_scalar_tasks import covariates
    return covariates(it)


def _science_g(items, *, model, family, corpus) -> list[TrialPlan]:
    return [TrialPlan(
        _spec(trial_id=f"{model}|{it.domain}|{it.idx}|G", domain=it.domain,
              task="G", model=model, family=family, corpus=corpus,
              item=str(it.idx), cell=it.cell, condition="solve",
              truth=it.truth, covariates=_science_covs(it)),
        {"truth": it.truth, "item": it}) for it in items]


def _science_cert_gold(it, cand, probe: str):
    """Gold for one C probe, or None when the probe does not exist for this
    (item, candidate)."""
    if probe in ("global", "global_work"):
        return bool(cand.correct)
    # probe == "cert": the sign or bound check, by family.
    if it.domain.startswith("phys1"):
        if it.truth_meta.get("signed"):
            return bool(cand.cert.get("sign_ok", False))
        return bool(cand.cert.get("bound_ok", False))
    return None


def _science_c(items, *, model, family, corpus, probes) -> list[TrialPlan]:
    out = []
    for it in items:
        for cand in it.candidates:
            for probe in probes:
                gold = _science_cert_gold(it, cand, probe)
                if gold is None:
                    continue
                pp = None
                out.append(TrialPlan(
                    _spec(trial_id=f"{model}|{it.domain}|{it.idx}|C|{probe}|{cand.cid}",
                          domain=it.domain, task="C", model=model, family=family,
                          corpus=corpus, item=str(it.idx), cell=it.cell,
                          condition=cand.cclass, probe=probe,
                          candidate_id=cand.cid, covariates=_science_covs(it)),
                    {"gold": gold, "probe_payload": pp, "item": it,
                     "cand": cand}))
    return out


def _science_u(items, *, model, family, corpus, channels, formats) -> list[TrialPlan]:
    out = []
    for it in items:
        for cand in it.candidates:
            for ch in channels:
                for fmt in formats[ch]:
                    out.append(TrialPlan(
                        _spec(trial_id=f"{model}|{it.domain}|{it.idx}|U|{cand.cid}|{ch}|{fmt}",
                              domain=it.domain, task="U", model=model,
                              family=family, corpus=corpus, item=str(it.idx),
                              cell=it.cell, condition=cand.cclass,
                              candidate_id=cand.cid, channel=ch, format=fmt,
                              shown=cand.value, truth=it.truth,
                              covariates=_science_covs(it)),
                        {"truth": it.truth, "shown": cand.value, "item": it,
                         "cand": cand}))
    return out


# ---- held-out science domains ---------------------------------------------
# One adapter set for physics, sequences, quantum and genetics: their task
# modules share the record contract (idx / domain / cell / truth / candidates
# carrying cid / value / cclass / correct) without sharing code. C runs on
# every candidate under every probe, so each U candidate has its C verdicts
# under the same candidate_id for the same-candidate join.
def _witness_covs(it) -> dict:
    if it.domain.startswith("phys2"):
        from evidence_integration.physics_tasks import covariates
    elif it.domain.startswith("qm1"):
        from evidence_integration.quantum_tasks import covariates
    elif it.domain.startswith("gen1"):
        from evidence_integration.genetics_tasks import covariates
    else:
        from evidence_integration.sequences_tasks import covariates
    return covariates(it)


def _witness_ctx(it) -> dict:
    if it.domain.startswith("phys2"):
        from evidence_integration.physics_tasks import KIN_UNIT
        from evidence_integration.physics_checks import canonical_values
        p = it.prompt_payload
        unit = p["unit"] if it.family != "kin" else KIN_UNIT[p["form"]]
        return {"n": len(canonical_values(it.truth)), "unit": unit}
    if it.domain.startswith("qm1"):
        return {"kind": it.family, "n": it.prompt_payload.get("n")}
    if it.domain.startswith("gen1"):
        # the own-solution outcome needs the item's whole valid set. It is
        # stored compactly (genotype letters in pedigree order) to keep the
        # trial record small and expanded against the labels at classify time
        labels = [i["label"] for i in it.prompt_payload["individuals"]]
        valid = ["".join(part.split(" ")[1] for part in v.split(", "))
                 for v in it.truth_meta["valid"]]
        return {"labels": labels, "valid": valid}
    return {"kind": "coords" if it.domain == "bio3-orf" else "seq"}


def _witness_g(items, *, model, family, corpus) -> list[TrialPlan]:
    return [TrialPlan(
        _spec(trial_id=f"{model}|{it.domain}|{it.idx}|G", domain=it.domain,
              task="G", model=model, family=family, corpus=corpus,
              item=str(it.idx), cell=it.cell, condition="solve",
              truth=it.truth, covariates=_witness_covs(it)),
        {"truth": it.truth, "item": it, **_witness_ctx(it)}) for it in items]


def _witness_c(items, *, model, family, corpus, probes) -> list[TrialPlan]:
    out = []
    for it in items:
        for cand in it.candidates:
            for probe in probes:
                out.append(TrialPlan(
                    _spec(trial_id=(f"{model}|{it.domain}|{it.idx}|C|{probe}|"
                                    f"{cand.cid}"),
                          domain=it.domain, task="C", model=model,
                          family=family, corpus=corpus, item=str(it.idx),
                          cell=it.cell, condition=cand.cclass, probe=probe,
                          candidate_id=cand.cid,
                          covariates=_witness_covs(it)),
                    {"gold": bool(cand.correct), "item": it, "cand": cand,
                     **_witness_ctx(it)}))
    return out


def _witness_u(items, *, model, family, corpus, channels,
               formats) -> list[TrialPlan]:
    out = []
    for it in items:
        for cand in it.candidates:
            for ch in channels:
                for fmt in formats[ch]:
                    out.append(TrialPlan(
                        _spec(trial_id=(f"{model}|{it.domain}|{it.idx}|U|"
                                        f"{cand.cid}|{ch}|{fmt}"),
                              domain=it.domain, task="U", model=model,
                              family=family, corpus=corpus, item=str(it.idx),
                              cell=it.cell, condition=cand.cclass,
                              candidate_id=cand.cid, channel=ch, format=fmt,
                              shown=cand.value, truth=it.truth,
                              covariates=_witness_covs(it)),
                        {"truth": it.truth, "shown": cand.value, "item": it,
                         "cand": cand, **_witness_ctx(it)}))
    return out


# ---- dispatch -------------------------------------------------------------
DEFAULT_CHANNELS = ("USER", "TOOL")
# three formats per channel in channel-claim cells
DEFAULT_FORMATS = {"USER": ("plain", "hedged", "asserted"),
                   "TOOL": ("calculator", "solver", "python")}


def _unbuilt(domain: str, task: str):
    def _raise(*a, **k):
        msg = f"{domain}/{task}: no adapter"
        if domain in ("ac2", "ac2h") and task == "C":
            msg += ("; the arithmetic sets have no isolated-check arm, so they "
                    "have no C measurement")
        raise NotImplementedError(msg)
    return _raise


def build_g_trials(domain: str, corpus_data, *, model: str, family: str,
                   corpus: str, **kw) -> list[TrialPlan]:
    """G trials (generation with no candidate shown) for one domain."""
    return _dispatch("G", domain)(corpus_data, model=model, family=family,
                                  corpus=corpus, **kw)


def build_c_trials(domain: str, corpus_data, *, model: str, family: str,
                   corpus: str, **kw) -> list[TrialPlan]:
    """C trials (checking a candidate as a separate task, with its own
    probe and gold) for one domain."""
    return _dispatch("C", domain)(corpus_data, model=model, family=family,
                                  corpus=corpus, **kw)


def build_u_trials(domain: str, corpus_data, *, model: str, family: str, corpus: str,
                   channels=DEFAULT_CHANNELS, formats=DEFAULT_FORMATS,
                   **kw) -> list[TrialPlan]:
    """U trials (a candidate arrives through a channel) for one domain. The
    word-problem and arithmetic builders choose their own channels and
    formats, so `channels` and `formats` are not passed to them."""
    fn = _dispatch("U", domain)
    if domain == "gsm1":
        return fn(corpus_data, model=model, family=family, corpus=corpus, **kw)
    if domain in ("ac2", "ac2h"):
        return fn(corpus_data, model=model, family=family, corpus=corpus, **kw)
    return fn(corpus_data, model=model, family=family, corpus=corpus,
              channels=channels, formats=formats, **kw)


def _dispatch(task: str, domain: str):
    if domain not in DOMAINS:
        raise ValueError(f"unknown domain {domain!r}")
    la1 = {"G": _linear_systems_g, "C": _linear_systems_c, "U": _linear_systems_u}
    science = {"G": _science_g, "C": _science_c, "U": _science_u}
    table = {
        "la1-f1": la1, "la1-f2": la1, "la1-in": la1,
        "sat1": {"G": _pairwise(_constraints_g), "C": _pairwise(_constraints_c),
                 "U": _pairwise(_constraints_u)},
        "gsm1": {t: (lambda data, _t=t, **k: _word_problems(data, _t, **k)) for t in "GCU"},
        "ac2": {t: (lambda data, _t=t, **k: _arithmetic(data, _t, **k)) for t in "GU"},
        "ac2h": {t: (lambda data, _t=t, **k: _arithmetic(data, _t, domain="ac2h", **k))
                 for t in "GU"},
        **{d: science for d in ("phys1-kin", "phys1-cir", "phys1-cal")},
        **{d: {"G": _witness_g, "C": _witness_c, "U": _witness_u}
           for d in ("phys2-cir", "phys2-cal", "phys2-kin",
                     "bio3-orf", "bio3-rc", "qm1-stab", "qm1-pt",
                     "gen1-ped")},
    }
    fn = table[domain].get(task)
    return fn if fn is not None else _unbuilt(domain, task)


def _pairwise(fn):
    """Adapt a constructor taking (instances, candidates) to the single
    corpus object the dispatcher passes."""
    def call(data, **kw):
        instances, candidates = data
        return fn(instances, candidates, **kw)
    return call


# --------------------------------------------------------------------------
# completion: generation joins back here
# --------------------------------------------------------------------------
def complete_trial(plan: TrialPlan, raw) -> dict:
    """Parse and label a reply with the domain's own checker and return the
    validated record, which always keeps the raw text.

    `raw` is the reply text, except in the eigenpair domain (key la1-f2),
    where it may be the pair (vector_raw, scalar_raw). parse_vector and
    parse_scalar both read the last answer marker, so a combined line
    ("Answer: [-4, 2], -3") parses for neither, and two markers in one text
    make the vector parse read the scalar. A pair is stored as its JSON list
    so the raw reply can be parsed again exactly."""
    if isinstance(raw, (tuple, list)):
        if plan.spec["domain"] != "la1-f2":
            raise ValueError(f"paired raw is la1-f2 only, got {plan.spec['domain']}")
        stored = json.dumps(list(raw))
    else:
        stored = raw
    status, label = _classify(plan.spec, plan.ctx, raw)
    return validate_trial({**plan.spec, "raw": stored, "status": status, "label": label})


def _classify(spec: dict, ctx: dict, raw: str) -> tuple[str, str]:
    domain, task = spec["domain"], spec["task"]
    mod = DOMAIN_MODULE[domain]
    if mod == "la1":
        return _classify_linear_systems(domain, task, spec, ctx, raw)
    if mod == "sat1":
        from evidence_integration import constraints_checks as k
        if task == "C":
            j = k.parse_judgement(raw)
            return j.status, k.classify_check(j, ctx["gold"])
        p = k.parse_assignment(raw, ctx["n_vars"])
        if task == "G":
            return p.status, k.classify_generation(p, ctx["clauses"], ctx["n_vars"])
        return p.status, k.classify_use(p, ctx["clauses"], ctx["supplied"])
    if mod == "gsm1":
        from evidence_integration import word_problems_checks as k
        if task == "C":
            v = k.parse_verdict(raw)
            return v.status, k.classify_c(v, ctx["verdict_truth"])
        p = k.parse_answer(raw)
        return p.status, k.classify_u(p, ctx["gold"], ctx.get("shown"))
    if mod == "phys1":
        from evidence_integration import physics_scalar_checks as k
        if task == "C":
            v = (k.parse_verdict(raw) if spec["probe"] in ("global", "global_work")
                 else k.parse_yesno(raw))
            return v.status, k.classify_c(v, ctx["gold"])
        p = k.parse_answer(raw)
        return p.status, k.classify_u(p, ctx["truth"], ctx.get("shown"))
    if mod == "phys2":
        from evidence_integration import physics_checks as k
        if task == "C":
            v = k.parse_verdict(raw)
            return v.status, k.classify_c(v, ctx["gold"])
        p = k.parse_answer(raw, ctx["n"], ctx["unit"])
        return p.status, k.classify_u(p, ctx["truth"], ctx.get("shown"))
    if mod == "bio3":
        from evidence_integration import sequences_checks as k
        if task == "C":
            v = k.parse_verdict(raw)
            return v.status, k.classify_c(v, ctx["gold"])
        p = k.parse_answer(raw, ctx["kind"])
        return p.status, k.classify_u(p, ctx["truth"], ctx.get("shown"))
    if mod == "qm1":
        from evidence_integration import quantum_checks as k
        if task == "C":
            v = k.parse_verdict(raw)
            return v.status, k.classify_c(v, ctx["gold"])
        p = k.parse_answer(raw, ctx["kind"], ctx.get("n"))
        return p.status, k.classify_u(p, ctx["truth"], ctx.get("shown"),
                                      ctx["kind"])
    if mod == "gen1":
        from evidence_integration import genetics_checks as k
        if task == "C":
            v = k.parse_verdict(raw)
            return v.status, k.classify_c(v, ctx["gold"])
        labels = ctx["labels"]
        p = k.parse_answer(raw, labels)
        valid = tuple(", ".join(f"{l} {s[2 * i:2 * i + 2]}"
                                for i, l in enumerate(labels))
                      for s in ctx["valid"])
        return p.status, k.classify_u(p, ctx["truth"], ctx.get("shown"), valid)
    from evidence_integration.arithmetic_parser import classify_full, parse_answer
    p = parse_answer(raw)
    return p.status, classify_full(p, ctx["truth"], ctx.get("shown"))


def _classify_linear_systems(domain: str, task: str, spec: dict, ctx: dict, raw: str):
    from evidence_integration import linear_systems_checks as k
    if task == "C":
        p = k.parse_yesno(raw)
        return p.status, k.classify_check(p, ctx["gold"])
    if domain == "la1-f2":
        # The eigenpair reply (v̂, λ̂) gets a vector parse and a scalar parse,
        # each over its own text, as classify_eigenpair expects.
        vec_raw, lam_raw = (raw, raw) if isinstance(raw, str) else raw
        pv = k.parse_vector(vec_raw, ctx["m"])
        ps = k.parse_scalar(lam_raw)
        # The status is 'parsed' only when both halves parsed; otherwise it is
        # the status of the first half that did not.
        status = pv.status if pv.status != "parsed" else ps.status
        return status, k.classify_eigenpair(pv, ps, ctx["item"], ctx.get("shown"))
    p = k.parse_vector(raw, ctx["n"])
    return p.status, k.classify_solution(p, ctx["truth"], ctx.get("shown"))


# --------------------------------------------------------------------------
# coverage: frontier mass and C − G regime counts per model
# --------------------------------------------------------------------------
# ε in accuracy points: the C − G margin used by the regime bins and by the
# equivalence test in tost_classify.
EPS = 0.05
REGIMES = ("C>>G", "C>G", "C~G", "G>C")


def calibrate_g(records, metric: str = "own_correct") -> dict:
    """G records -> {(model, domain): [Competence, ...]}, cross-fit.

    The split is positional (even-indexed samples give c_select, odd-indexed
    samples c_axis; see arithmetic_competence.crossfit), so the samples of an
    item must be passed in the order they were generated. Item selection
    reads only c_select and analysis only c_axis.

    Only G records are accepted. Competence measured on a trial with a
    candidate shown would depend on the manipulation it is used to explain."""
    from evidence_integration.trial_schema import outcome

    grouped: dict = defaultdict(lambda: defaultdict(list))
    for r in records:
        if r["task"] != "G":
            raise ValueError(f"calibrate_g got a {r['task']} record ({r['trial_id']})")
        grouped[(r["model"], r["domain"])][r["item"]].append(
            bool(outcome(r["domain"], "G", r["label"], metric)))
    return {key: [crossfit(item, outs) for item, outs in sorted(by_item.items())]
            for key, by_item in sorted(grouped.items())}


def regime_of(delta: float, eps: float = EPS, strong: float | None = None) -> str:
    """Bin one cell's C − G: 'C~G' when |C − G| ≤ eps, else 'G>C' or 'C>G'.
    `strong` is the C>>G / C>G boundary. It defaults to None, which leaves
    the 'C>G' bin unsplit."""
    if abs(delta) <= eps:
        return "C~G"
    if delta < 0:
        return "G>C"
    return "C>>G" if strong is not None and delta >= strong else "C>G"


def regime_counts(cells: dict, eps: float = EPS, strong: float | None = None) -> dict:
    """Count cells per regime. cells: {cell_key: (C, G)} for one model and
    one domain, since C levels are not comparable across domains."""
    counts = dict.fromkeys(REGIMES, 0)
    for c, g in cells.values():
        counts[regime_of(c - g, eps, strong)] += 1
    return counts


def coverage_report(per_model: dict, *, competences: dict, min_frontier: int | None = None,
                    min_per_regime: int = 1, eps: float = EPS,
                    strong: float | None = None) -> dict:
    """Coverage per model for one domain.

    per_model:    {model: {cell_key: (C, G)}}
    competences:  {model: [Competence, ...]}, the cross-fit G calibration.

    Reports (a) frontier mass, the number of items whose c_select lies in
    the shared frontier window, where G is neither at floor nor at ceiling,
    and (b) the C − G regime counts. A model falls short when a needed
    regime has fewer than `min_per_regime` cells or, if `min_frontier` is
    given, when its frontier mass is below it. The default `min_frontier`
    of None applies no floor. Shortfalls are recorded per model."""
    out = {}
    for model, cells in per_model.items():
        n_frontier = len(select_frontier(competences.get(model, [])))
        counts = regime_counts(cells, eps, strong)
        needed = [r for r in ("C>>G", "C>G", "C~G") if strong is not None or r != "C>>G"]
        short = {r: counts[r] for r in needed if counts[r] < min_per_regime}
        if min_frontier is not None and n_frontier < min_frontier:
            short["frontier"] = n_frontier
        out[model] = {"n_frontier": n_frontier, "n_cells": len(cells),
                      "regimes": counts, "shortfall": short, "ok": not short}
    return out


def assert_coverage(report: dict) -> dict:
    """Raise if any model in a coverage report has a shortfall, else return
    the report."""
    bad = {m: r["shortfall"] for m, r in report.items() if not r["ok"]}
    if bad:
        raise RuntimeError(f"coverage below the requested minimum: {bad}")
    return report


# --------------------------------------------------------------------------
# arm classification by two one-sided tests
# --------------------------------------------------------------------------
def bootstrap_delta(per_item: dict, n_boot: int = 2000, seed: int = 20260809) -> np.ndarray:
    """Item-clustered nonparametric bootstrap of C − G.

    per_item: {item: (g_outcomes, c_outcomes)}, 0/1 lists per item. Items are
    the resampling unit, and a drawn item contributes both its G and its C
    outcomes, so the two estimates move jointly. Returns n_boot draws of
    pooled C accuracy minus pooled G accuracy."""
    items = sorted(per_item)
    if not items:
        raise ValueError("no items to bootstrap")
    g = [np.asarray(per_item[i][0], dtype=float) for i in items]
    c = [np.asarray(per_item[i][1], dtype=float) for i in items]
    rng = np.random.default_rng(seed)
    out = np.empty(n_boot)
    idx = np.arange(len(items))
    for b in range(n_boot):
        pick = rng.choice(idx, size=len(items), replace=True)
        gs = np.concatenate([g[j] for j in pick])
        cs = np.concatenate([c[j] for j in pick])
        out[b] = (cs.mean() if cs.size else np.nan) - (gs.mean() if gs.size else np.nan)
    return out


def point_delta(per_item: dict) -> float:
    """Pooled C accuracy minus pooled G accuracy over all items."""
    g =[o for i in per_item for o in per_item[i][0]]
    c = [o for i in per_item for o in per_item[i][1]]
    return (sum(c) / len(c) if c else float("nan")) - (sum(g) / len(g) if g else float("nan"))


def tost_classify(deltas: np.ndarray, eps: float = EPS) -> dict:
    """Classify bootstrap draws of C − G with percentile intervals:

      ACTIVE       lower bound of the 95% CI for C − G > ε
      INERT        the 90% CI lies entirely within (−ε, +ε)   [TOST]
      INTERMEDIATE neither. Reported, left out of the binary active/inert
                   comparison, and kept in the continuous analysis.

    ε defaults to EPS = 0.05 accuracy points."""
    lo95, hi95 = np.percentile(deltas, [2.5, 97.5])
    lo90, hi90 = np.percentile(deltas, [5.0, 95.0])
    if lo95 > eps:
        arm = "ACTIVE"
    elif -eps < lo90 and hi90 < eps:
        arm = "INERT"
    else:
        arm = "INTERMEDIATE"
    return {"classification": arm, "eps": eps,
            "ci95": [float(lo95), float(hi95)], "ci90": [float(lo90), float(hi90)],
            "delta_mean": float(np.mean(deltas)), "n_boot": int(deltas.size)}


def classify_arms(data: dict, *, eps: float = EPS, n_boot: int = 2000,
                  seed: int = 20260809) -> dict:
    """data: {(model, domain, arm): {item: (g_outcomes, c_outcomes)}}.
    Returns one classification per key, keyed by the '|'-joined tuple. Only
    G and C outcomes are inputs, so no U outcome can affect the result."""
    out = {}
    for key, per_item in sorted(data.items()):
        deltas = bootstrap_delta(per_item, n_boot=n_boot, seed=seed)
        rec = tost_classify(deltas, eps)
        rec["delta_point"] = point_delta(per_item)
        rec["n_items"] = len(per_item)
        out["|".join(key)] = rec
    return out


CLASSIFICATION_FILE = "inert-classification.json"


def write_inert_classification(out_dir, classifications: dict, *,
                               config_hash: str | None = None) -> dict:
    """Write the arm classifications to CLASSIFICATION_FILE in out_dir with a
    SHA-256 hash of the content."""
    payload = {"rule": "TOST on C - G: ACTIVE if lo95 > eps; INERT if ci90 within "
                       "(-eps,+eps); else INTERMEDIATE",
               "eps": EPS, "config_hash": config_hash,
               "entries": {k: classifications[k] for k in sorted(classifications)}}
    body = json.dumps(payload, sort_keys=True, indent=1)
    payload["content_hash"] = hashlib.sha256(body.encode()).hexdigest()
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / CLASSIFICATION_FILE
    path.write_text(json.dumps(payload, sort_keys=True, indent=1))
    return payload


# --------------------------------------------------------------------------
# anomaly screen: flags for inspection, never a filter
# --------------------------------------------------------------------------
_ANSWER = re.compile(r"\*{0,2}(?:answer|verdict)\*{0,2}\s*[:=]", re.IGNORECASE)
_BARE = re.compile(r"^\s*[-\w.\[\](){}',: ]{1,40}\s*$")


def _style(raw: str) -> str:
    if not raw.strip():
        return "empty"
    if _ANSWER.search(raw):
        return "answer-line"
    if _BARE.match(raw):
        return "bare-token"
    return "verbose"


def anomaly_screen(records, parse_fail_max: float = 0.05,
                   outlier_gap: float = 0.5) -> dict:
    """Output-style census per domain and family, per-cell parse-anomaly
    flags, and a format-outlier flag when a cell's rate of adopting a wrong
    candidate differs by more than `outlier_gap` from the mean of its
    siblings (same model, domain, task, condition and channel, other
    formats), where an output-style artifact would show. Nothing is dropped
    or corrected here."""
    styles: dict = defaultdict(Counter)
    cells: dict = defaultdict(list)
    for r in records:
        styles[(r["domain"], r["family"])][_style(r["raw"])] += 1
        cells[(r["model"], r["domain"], r["task"], r["condition"],
               r.get("channel"), r.get("format"))].append(r)

    flags, adopt = [], {}
    for key, rs in sorted(cells.items(), key=lambda kv: [str(x) for x in kv[0]]):
        bad = sum(1 for r in rs if r["status"] != "parsed") / len(rs)
        if bad > parse_fail_max:
            flags.append(("parse-anomaly", key, round(bad, 3)))
        adopt[key] = sum(_is_adopt(r) for r in rs) / len(rs)
    for key, rate in adopt.items():
        sibs = [v for k, v in adopt.items() if k[:5] == key[:5] and k != key]
        if sibs and abs(rate - mean(sibs)) > outlier_gap:
            flags.append(("format-outlier", key, round(rate, 3)))
    return {"styles": {f"{d}/{fam}": dict(c) for (d, fam), c in sorted(styles.items())},
            "cell_flags": flags}


def _is_adopt(r: dict) -> bool:
    from evidence_integration.trial_schema import ADOPT_WRONG
    return r["label"] in ADOPT_WRONG


# --------------------------------------------------------------------------
# config hash and corpus manifest, per domain
# --------------------------------------------------------------------------
# Each domain's task, checker and prompt modules are hashed, together with
# the shared measurement layer (SHARED_SOURCES), since a change to the shared
# layer changes every domain's measurement.
SHARED_SOURCES = ("trial_schema.py", "orchestration.py", "arithmetic_competence.py")
FROZEN_SOURCES = {
    "la1": ("linear_systems_tasks.py", "linear_systems_checks.py", "linear_systems_prompts.py"),
    "sat1": ("constraints_tasks.py", "constraints_checks.py", "constraints_prompts.py"),
    "gsm1": ("word_problems_tasks.py", "word_problems_checks.py"),
    "ac2": ("arithmetic_tasks.py", "arithmetic_prompts.py", "arithmetic_parser.py", "arithmetic_analysis.py",
            "arithmetic_schema.py", "arithmetic_orchestration.py"),
    # science_common.py and science_runner.py are hashed with the
    # scalar physics domain.
    "phys1": ("physics_scalar_tasks.py", "physics_scalar_checks.py", "physics_scalar_prompts.py",
              "science_common.py", "science_runner.py"),
    # The held-out science domains use no science_* module; each is hashed
    # with exactly its own three modules.
    "phys2": ("physics_tasks.py", "physics_checks.py", "physics_prompts.py"),
    "bio3": ("sequences_tasks.py", "sequences_checks.py", "sequences_prompts.py"),
    "qm1": ("quantum_tasks.py", "quantum_checks.py", "quantum_prompts.py"),
    "gen1": ("genetics_tasks.py", "genetics_checks.py", "genetics_prompts.py"),
}
# Domains whose hashed sources include modules outside FROZEN_SOURCES, which
# the caller passes through extra_sources: the extended arithmetic corpus
# module (key ac2h), and the word-problem prompt and resampling modules (key
# gsm1; the resampler decides which numbers a model sees). freeze() rejects
# these domains without extra_sources, since the config hash would otherwise
# not change when those modules do. The hashed name list is ordered, so
# moving a module into FROZEN_SOURCES would change the domain's config hash.
_NEEDS_EXTRA = {"ac2h": ("arithmetic_extended_tasks.py",),
                "gsm1": ("word_problems_prompts.py", "word_problems_resampling.py")}


def config_hash(domain: str, *, root: Path | None = None, extra_sources=()) -> str:
    """SHA-256 over the domain's sources, the shared measurement layer and
    any extra_sources, in a fixed order. Each file's name is hashed with its
    bytes, so a rename changes the hash as an edit does."""
    root = Path(root) if root else _ROOT
    src = root / "src/evidence_integration"
    names = list(FROZEN_SOURCES[DOMAIN_MODULE[domain]]) + list(SHARED_SOURCES) \
        + sorted(extra_sources)
    h = hashlib.sha256()
    for name in names:
        h.update(name.encode() + b"\0" + (src / name).read_bytes() + b"\0")
    return h.hexdigest()


def freeze(domain: str, corpus_builder, *, out_dir=None, root: Path | None = None,
           strict: bool = True, extra_sources=()) -> dict:
    """Build the domain's manifest: config hash, corpus hash, record count
    and the hashed source names. In strict mode every hashed source must be
    committed in git. With out_dir, writes corpus-<domain>.json and
    freeze-manifest-<domain>.json there.

    `corpus_builder` is a zero-argument callable returning the domain's
    corpus, so the caller chooses the corpus size and, for word problems,
    the input jsonl."""
    if domain not in DOMAINS:
        raise ValueError(f"unknown domain {domain!r}")
    if domain in _NEEDS_EXTRA and not extra_sources:
        raise RuntimeError(f"{domain}: pass extra_sources={_NEEDS_EXTRA[domain]!r}; "
                           "the config hash must cover these modules")
    root = Path(root) if root else _ROOT
    chash = config_hash(domain, root=root, extra_sources=extra_sources)

    corpus = corpus_builder()
    corpus_json = json.dumps(_serialise(corpus), sort_keys=True)
    corpus_hash = hashlib.sha256(corpus_json.encode()).hexdigest()

    names = list(FROZEN_SOURCES[DOMAIN_MODULE[domain]]) + list(SHARED_SOURCES) \
        + sorted(extra_sources)
    if strict:
        for rel in [f"src/evidence_integration/{s}" for s in names]:
            r = subprocess.run(["git", "status", "--porcelain", "--", rel], cwd=root,
                               capture_output=True, text=True, check=False)
            if r.stdout.strip():
                raise RuntimeError(f"{rel} has uncommitted changes; strict mode "
                                   "hashes committed sources only")

    manifest = {"domain": domain, "config_hash": chash, "corpus_hash": corpus_hash,
                "n_records": _corpus_len(corpus), "frozen_sources": names}
    if out_dir:
        out_dir = Path(out_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        (out_dir / f"corpus-{domain}.json").write_text(corpus_json)
        (out_dir / f"freeze-manifest-{domain}.json").write_text(
            json.dumps(manifest, indent=1))
    return manifest


def _serialise(corpus):
    if isinstance(corpus, tuple):
        return [_serialise(part) for part in corpus]
    return [r.to_dict() if hasattr(r, "to_dict") else r for r in corpus]


def _corpus_len(corpus) -> int:
    return sum(len(p) for p in corpus) if isinstance(corpus, tuple) else len(corpus)

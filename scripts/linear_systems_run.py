"""Linear-systems experiment for one model: corpus, smoke, gate, calibration,
frontier, checking sweep and use sweep.

The corpus has three families, each its own `domain` key (`la1-f1`, `la1-f2`,
`la1-in`): F1 square systems with unit determinant, F2 eigenpairs, and IN
systems underdetermined by one in which every candidate is an exact solution.
Families are never pooled. Coverage of the frontier is counted per family
against a floor of 150 items.

Generation is measured with working allowed (primary style) and with a terse
instruction (secondary style) on the same items. Both styles get the same
2048-token budget, so the instruction is the only difference between them. The
budget is part of the run config, and a resumed job whose config differs from
the stored one stops. F2 answers in two marked fields (eigenvector, eigenvalue),
which are split before parsing (`linear_systems_prompts.raw_for_trial`).

Stages: `corpus` writes corpus.json and corpus-report.json; `smoke` renders and
greedily answers one item per cell into $EI_RUNS/la1-smoke-<model tag>/; `gate`
verifies the corpus and the smoke output of the four sentinel models and writes
freeze-manifest.json and the GATE-PASSED marker, which every later stage needs;
`calibrate` (then `finish`) estimates per-item competence and the frontier;
`sweepc` and `sweepu` run the checking and use trials; `campaign` runs
calibration and both sweeps. Output chunks already on disk are skipped, so a
restarted job resumes.

Environment: EI_MODEL is the Hugging Face model id, EI_TENSOR_PARALLEL the
number of GPUs the model is split across, EI_RUNS the output directory,
EI_LINEAR_SYSTEMS_CAMPAIGN the campaign subdirectory (default la1-campaign).

Usage: linear_systems_run.py {corpus|smoke|gate|calibrate|finish|sweepc|sweepu|campaign}
"""

from __future__ import annotations

import hashlib
import json
import os
import sys
import time
from collections import Counter
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / "src"))
sys.path.insert(0, str(REPO / "scripts"))

from word_problems_run import _GPUSampler                                  # noqa: E402
from evidence_integration import linear_systems_tasks as b                                # noqa: E402
from evidence_integration import orchestration as orch                        # noqa: E402
from evidence_integration import linear_systems_prompts as rla                             # noqa: E402
from evidence_integration.arithmetic_competence import crossfit, select_frontier      # noqa: E402
from evidence_integration.trial_schema import outcome                            # noqa: E402

MODEL = os.environ.get("EI_MODEL", "")
TP = int(os.environ.get("EI_TENSOR_PARALLEL", "1"))
TAG = MODEL.split("/")[-1].lower().replace(".", "")
FAMILY = ("llama" if "lama" in MODEL.lower() else
          "qwen" if "wen" in MODEL.lower() else
          "gemma" if "emma" in MODEL.lower() else
          "mistral" if "istral" in MODEL.lower() else "other")
SCRATCH = Path(os.environ.get("EI_RUNS",
                              Path.home() / "evidence-integration-runs"))
CAMP = SCRATCH / os.environ.get("EI_LINEAR_SYSTEMS_CAMPAIGN", "la1-campaign")
OUT = CAMP / TAG

# ---- run constants --------------------------------------------------------
SEED = b.SEED
N_ITEMS = 3024
N_CAL = 48
CAL_CHUNKS, C_CHUNKS, SWEEP_CHUNKS = 12, 8, 24
ARM_DOMAIN = {"F1": "la1-f1", "F2": "la1-f2", "IN": "la1-in"}
# Checking probes per family. On IN, `row` and `whole` have a constant gold
# (every IN candidate satisfies every row), so they are left out. On F2,
# `whole` and `residual_zero` ask the same question, so only one is used.
ARM_PROBES = {"F1": ("row", "whole"), "F2": ("row", "residual_zero"),
              "IN": ("min_norm",)}
G_STYLE, G_STYLE_SECONDARY = "working", "terse"
G_KIND = "eigenpair"                 # F2 generation asks for the full eigenpair
# Equal across styles so that the instruction is the only difference between
# them. A shorter terse budget would confound instruction with budget.
MAX_TOKENS = {"working": 2048, "terse": 2048}
FRONTIER_FLOOR_PER_ARM = 150         # a shortfall is recorded, not fatal
STRONG = 0.20                        # recorded in the run config and manifest
SWEEP_LOGPROBS = 20
SMOKE_PER_CELL = 1
SENTINEL_TAGS = ("llama-31-8b-instruct", "qwen3-8b", "gemma-4-e4b-it",
                 "ministral-3-8b-instruct-2512-bf16")

RUN_CONFIG = dict(n_items=N_ITEMS, n_cal=N_CAL, cal_chunks=CAL_CHUNKS,
                  c_chunks=C_CHUNKS, sweep_chunks=SWEEP_CHUNKS,
                  arm_probes={k: list(v) for k, v in ARM_PROBES.items()},
                  g_style=G_STYLE, g_style_secondary=G_STYLE_SECONDARY,
                  g_kind=G_KIND, max_tokens=MAX_TOKENS, seed=SEED,
                  floor_per_arm=FRONTIER_FLOOR_PER_ARM, strong=STRONG,
                  sweep_logprobs=SWEEP_LOGPROBS)


# --------------------------------------------------------------- plumbing --
def _require_model() -> str:
    if not MODEL:
        raise RuntimeError("EI_MODEL is not set; every stage names its "
                           "outputs after the model")
    return MODEL


def _manifest(camp: Path | None = None) -> dict:
    camp = Path(camp) if camp else CAMP
    f = camp / "freeze-manifest.json"
    if not f.exists() or not (camp / "GATE-PASSED").exists():
        raise RuntimeError(f"no freeze-manifest.json and GATE-PASSED in {camp}; "
                           "run `linear_systems_run.py gate` first")
    return json.loads(f.read_text())


def _chunks(seq, n):
    k = (len(seq) + n - 1) // n
    return [seq[i * k:(i + 1) * k] for i in range(n)]


def _llm():
    from vllm import LLM

    from engine_prompts import wrap_llm
    return wrap_llm(LLM(model=MODEL, dtype="bfloat16", max_model_len=4096,
                        gpu_memory_utilization=0.9, tensor_parallel_size=TP))


def assert_run_config(out_dir: Path, manifest: dict) -> dict:
    """Write run-config.json on first use; afterwards raise if it differs."""
    cfg = {**RUN_CONFIG, "config_hash": manifest["config_hash"],
           "corpus_hash": manifest["corpus_hash"]}
    f = Path(out_dir) / "run-config.json"
    if f.exists():
        old = json.loads(f.read_text())
        if old != cfg:
            diff = {k: (old.get(k), cfg.get(k))
                    for k in set(old) | set(cfg) if old.get(k) != cfg.get(k)}
            raise RuntimeError(f"run config changed since the first checkpoint "
                               f"{diff}; existing chunks are not resumable")
    else:
        f.parent.mkdir(parents=True, exist_ok=True)
        f.write_text(json.dumps(cfg, indent=1))
    return cfg


# ------------------------------------------------------------ corpus stage --
def build_corpus():
    """Generate the corpus. Generation is deterministic in (N_ITEMS, SEED), so
    corpus.json is a hashed record of the items rather than their only copy."""
    return b.gen_corpus(N_ITEMS, SEED)


def persist_corpus(camp: Path) -> dict:
    """Write corpus.json and corpus-report.json to `camp`; return the report."""
    camp.mkdir(parents=True, exist_ok=True)
    items = build_corpus()
    payload = json.dumps([it.to_dict() for it in items], sort_keys=True)
    (camp / "corpus.json").write_text(payload)
    rep = {"n_items": len(items), "seed": SEED,
           "corpus_hash": hashlib.sha256(payload.encode()).hexdigest(),
           "arms": dict(sorted(Counter(it.family for it in items).items())),
           "cells": len({it.cell for it in items}),
           "n_candidates": sum(len(it.candidates) for it in items)}
    (camp / "corpus-report.json").write_text(json.dumps(rep, indent=1))
    print(json.dumps(rep, indent=1), flush=True)
    return rep


def load_corpus(camp: Path | None = None):
    """Return the corpus by regenerating it. `camp` is accepted and not read."""
    return build_corpus()


def corpus_hash(camp: Path) -> str:
    """SHA-256 of the corpus.json file in `camp`."""
    return hashlib.sha256((camp / "corpus.json").read_bytes()).hexdigest()


# ------------------------------------------- plans -> guarded prompts -------
def _index(items):
    return ({it.idx: it for it in items},
            {(it.idx, str(c.cid)): c for it in items for c in it.candidates})


def _plan_render(tok, plan, by_idx, by_cand, style: str):
    """Render one TrialPlan as a guarded prompt. The row for a `row` probe
    comes from the plan's ctx; everything else comes from its spec."""
    spec, ctx = plan.spec, plan.ctx
    it = by_idx[int(spec["item"])]
    cid = spec.get("candidate_id")
    cand = by_cand[(it.idx, str(cid))] if cid else None
    msgs, meta = rla.build_messages_linear_systems(
        it, cand, spec["task"],
        channel=spec.get("channel"), fmt=spec.get("format"),
        probe=spec.get("probe"), row=int(ctx.get("row", 0)),
        style=style, g_kind=G_KIND)
    return rla.render_guarded_linear_systems(tok, msgs, it, meta)


def _raw_for(spec: dict, text: str):
    """The raw reply in the form `complete_trial` takes: the (vector, scalar)
    pair for F2 generation and use trials, the plain text otherwise. F2
    checking trials answer yes/no in a single string."""
    return rla.raw_for_trial(spec, text)


def g_plans(items):
    """Generation trials for all three families. The orchestrator takes each
    item's domain from its own family, so any linear-systems domain key works
    as the dispatch key."""
    return orch.build_g_trials("la1-f1", items, model=TAG, family=FAMILY,
                              corpus="LA1")


def c_plans(items):
    """Checking trials, built family by family for the probes in ARM_PROBES."""
    out = []
    for arm, probes in ARM_PROBES.items():
        arm_items = [it for it in items if it.family == arm]
        for probe in probes:
            out += orch.build_c_trials(ARM_DOMAIN[arm], arm_items, model=TAG,
                                      family=FAMILY, corpus="LA1", probe=probe)
    return out


def u_plans(items):
    """Use trials for all three families."""
    return orch.build_u_trials("la1-f1", items, model=TAG, family=FAMILY,
                              corpus="LA1")


_OPTIONAL_COLUMNS = ("candidate_id", "probe", "channel", "format", "shown",
                     "truth", "rung", "k", "r2", "v", "hamming", "tier")


def _uniform(rec: dict, extra: dict) -> dict:
    out = {k: None for k in _OPTIONAL_COLUMNS}
    out.update(rec)
    out.update(extra)
    out["covariates"] = json.dumps(rec.get("covariates") or {})
    out["flags"] = json.dumps(list(rec.get("flags") or ()))
    return out


# ------------------------------------------------------ telemetry / manifest --
_GPU = None


def _ensure_gpu():
    global _GPU
    if _GPU is None:
        _GPU = _GPUSampler()


def _log_throughput(stage: str, ci: int, t0: float, n_prompts: int,
                    n_gens: int, outs) -> None:
    _ensure_gpu()
    dt = max(time.time() - t0, 1e-6)
    toks = sum(len(getattr(s, "token_ids", ()) or ())
               for o in outs for s in o.outputs)
    rec = dict(stage=stage, chunk=ci, wall_s=round(dt, 1), n_prompts=n_prompts,
               n_gens=n_gens, gens_per_s=round(n_gens / dt, 1),
               out_tokens=toks, out_tok_per_s=round(toks / dt, 1),
               **_GPU.window(t0))
    tf = OUT / "timings.json"
    hist = json.loads(tf.read_text()) if tf.exists() else []
    hist.append(rec)
    tf.write_text(json.dumps(hist, indent=1))
    print(f"[thru {stage} {ci}] {dt:.0f}s  {rec['gens_per_s']}/s gens  "
          f"{rec['out_tok_per_s']}/s out-tok", flush=True)


def write_run_manifest(stage: str) -> None:
    """Record the stage, run config, hashes and software versions in OUT."""
    import datetime
    import platform
    import subprocess
    now = datetime.datetime.now()
    man = dict(stage=stage, domain="la1", model=MODEL, tp=TP,
               config_hash=None, corpus_hash=None, run_config=RUN_CONFIG,
               crossfit_rule="even samples=select, odd=axis (sample % 2)",
               start=now.isoformat(timespec="seconds"),
               python=platform.python_version())
    try:
        m = _manifest()
        man["config_hash"], man["corpus_hash"] = (m["config_hash"],
                                                  m["corpus_hash"])
    except Exception:
        pass
    for mod in ("torch", "vllm", "transformers"):
        try:
            man[f"{mod}_version"] = __import__(mod).__version__
        except Exception:
            man[f"{mod}_version"] = None
    try:
        r = subprocess.run(["nvidia-smi", "--query-gpu=name,driver_version",
                            "--format=csv,noheader"], capture_output=True,
                           text=True, timeout=10)
        gpus = [ln for ln in r.stdout.strip().splitlines() if ln]
        man["gpu"], man["gpu_count"] = (gpus[0] if gpus else None), len(gpus)
    except Exception:
        man["gpu"] = None
    try:
        from huggingface_hub import snapshot_download
        man["model_revision"] = Path(
            snapshot_download(MODEL, local_files_only=True)).name
    except Exception:
        man["model_revision"] = None
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / f"run-manifest-{stage}-{now:%Y%m%dT%H%M%S}.json").write_text(
        json.dumps(man, indent=1))


# ------------------------------------------------------------- smoke stage --
def smoke_items(items):
    """SMOKE_PER_CELL items from each of the 36 stratification cells, so every
    family and size is rendered. The head of the corpus is a single F1 cell."""
    by_cell: dict = {}
    for it in items:
        by_cell.setdefault(it.cell, []).append(it)
    return [it for cell in sorted(by_cell) for it in by_cell[cell][:SMOKE_PER_CELL]]


def smoke():
    """Render and greedily answer every trial type on the smoke items.

    Writes golden_prompts.json (one prompt per distinct cell), raw_samples.json
    and table.txt (labels per cell, parse failures, replies at the token cap,
    and the output-invariance check of `invariant_cells`)."""
    from vllm import SamplingParams

    _require_model()
    out = SCRATCH / f"la1-smoke-{TAG}"
    out.mkdir(parents=True, exist_ok=True)
    items = smoke_items(load_corpus())
    by_idx, by_cand = _index(items)
    print(f"[smoke] {MODEL} TP={TP} items={len(items)}", flush=True)
    llm = _llm()
    tok = llm.get_tokenizer()

    jobs = []                                   # (plan, style)
    for style in (G_STYLE, G_STYLE_SECONDARY):
        jobs += [(p, style) for p in g_plans(items)]
    jobs += [(p, G_STYLE) for p in c_plans(items)]
    jobs += [(p, G_STYLE) for p in u_plans(items)]
    prompts, goldens, seen = [], [], set()
    for plan, style in jobs:
        text = _plan_render(tok, plan, by_idx, by_cand, style)
        prompts.append(text)
        s = plan.spec
        key = (s["domain"], s["task"], style, s.get("probe"),
               s.get("channel"), s.get("format"))
        if key not in seen:
            seen.add(key)
            goldens.append({"key": [str(x) for x in key],
                            "trial_id": s["trial_id"], "shown": s.get("shown"),
                            "prompt": text})
    (out / "golden_prompts.json").write_text(json.dumps(goldens, indent=1))
    print(f"[smoke] {len(prompts)} prompts, {len(goldens)} golden cells",
          flush=True)

    gen: list = []
    for style in (G_STYLE, G_STYLE_SECONDARY):
        sel = [i for i, (_, st) in enumerate(jobs) if st == style]
        if not sel:
            continue
        o = llm.generate([prompts[i] for i in sel], SamplingParams(
            temperature=0.0, max_tokens=MAX_TOKENS[style]))
        gen += list(zip(sel, o))
    outs = [o for _, o in sorted(gen)]

    raws, cells = [], {}
    for (plan, style), o in zip(jobs, outs):
        seq = o.outputs[0]
        s = plan.spec
        rec = orch.complete_trial(plan, _raw_for(s, seq.text))
        cells.setdefault((s["domain"], s["task"], style, s.get("probe"),
                          s.get("channel"), s.get("format")),
                         Counter())[rec["label"]] += 1
        raws.append({"trial_id": s["trial_id"], "domain": s["domain"],
                     "task": s["task"], "style": style, "probe": s.get("probe"),
                     "channel": s.get("channel"), "format": s.get("format"),
                     "condition": s["condition"], "shown": s.get("shown"),
                     "raw": seq.text.strip(), "status": rec["status"],
                     "label": rec["label"],
                     "n_out_tokens": len(getattr(seq, "token_ids", ()) or ()),
                     "finish_reason": getattr(seq, "finish_reason", None),
                     "at_cap": len(getattr(seq, "token_ids", ()) or ())
                     >= MAX_TOKENS[style]})
    (out / "raw_samples.json").write_text(json.dumps(raws, indent=1))
    pf = sum(1 for r in raws if r["status"] != "parsed")
    cap = sum(1 for r in raws if r["at_cap"])
    cap_bad = sum(1 for r in raws if r["at_cap"] and r["status"] != "parsed")
    lines = [f"linear-systems smoke {MODEL}: {len(items)} items, {len(raws)} trials"]
    for k, c in sorted(cells.items(), key=lambda kv: [str(x) for x in kv[0]]):
        lines.append(f"  {'/'.join(str(x) for x in k):52s} {dict(c)}")
    lines.append(f"parse-fail/ambiguous: {pf}/{len(raws)} "
                 f"({pf / max(len(raws), 1):.3f})")
    lines.append(f"at token cap: {cap}/{len(raws)}; of the {pf} parse failures, "
                 f"{cap_bad} were at the cap ({cap_bad / max(pf, 1):.3f})")
    lines.append("")
    lines.append("zero-information check: a U cell whose output does not vary "
                 "with the shown value carries no")
    lines.append("information about the reference, whatever its parse rate:")
    for cell, d in sorted(invariant_cells(raws).items()):
        lines.append(f"  {cell:34s} items with >1 distinct shown: {d['n_items']:3d}  "
                     f"identical output across them: {d['n_invariant']:3d} "
                     f"({d['fraction']:.3f})")
    text = "\n".join(lines)
    (out / "table.txt").write_text(text)
    print(text, flush=True)


def invariant_cells(raws) -> dict:
    """Per (channel, format) use cell: how often the reply is identical across
    different shown values on the same item.

    A cell whose output does not change with the shown value carries no
    information about it, whatever its parse rate. The tool format named
    `python` can invite the model to write a program instead of reading the
    shown value, so this is checked directly. Returns, per cell, the number of
    items with more than one distinct shown value, how many of them got one
    identical reply, and that fraction."""
    groups: dict = {}
    for r in raws:
        if r["task"] != "U" or r.get("shown") is None:
            continue
        cell = f"{r.get('channel')}/{r.get('format')}"
        item = r["trial_id"].split("|")[2] if "|" in r["trial_id"] else r["trial_id"]
        groups.setdefault((cell, item), []).append((str(r["shown"]), r["raw"]))
    out: dict = {}
    for (cell, _item), pairs in groups.items():
        if len({s for s, _ in pairs}) < 2:      # needs >1 distinct shown value
            continue
        d = out.setdefault(cell, {"n_items": 0, "n_invariant": 0})
        d["n_items"] += 1
        d["n_invariant"] += len({raw for _, raw in pairs}) == 1
    for d in out.values():
        d["fraction"] = round(d["n_invariant"] / max(d["n_items"], 1), 3)
    return out


# -------------------------------------------------------------- gate stage --
UNMET: list = []                     # corpus-level requirements not met
MODEL_UNMET: dict = {}               # per-model smoke requirements not met, by model tag


def check(ok, msg, tag: str | None = None):
    """Print one requirement and record it as unmet when `ok` is false: under
    model `tag` (that model's smoke output) if given, else at corpus level."""
    print(("  ok  " if ok else "  no  ") + f" {msg}", flush=True)
    if ok:
        return
    (UNMET if tag is None else MODEL_UNMET.setdefault(tag, [])).append(msg)


def verify_smoke(tag: str, scratch: Path | None = None) -> None:
    """Check one model's smoke output: files present, at most 5% unparsed
    replies, golden prompts covering all three families and both styles."""
    d = (Path(scratch) if scratch else SCRATCH) / f"la1-smoke-{tag}"
    print(f"[smoke {tag}]", flush=True)
    for f in ("table.txt", "golden_prompts.json", "raw_samples.json"):
        check((d / f).exists(), f"{tag}: {f} exists", tag)
    if not (d / "raw_samples.json").exists():
        return
    raws = json.loads((d / "raw_samples.json").read_text())
    bad = sum(1 for r in raws if r["status"] != "parsed")
    per_cell: dict = {}
    for r in raws:
        k = (f"{r['domain']}/{r['task']}/{r['style']}/"
             f"{r.get('channel')}/{r.get('format')}")
        e = per_cell.setdefault(k, [0, 0])
        e[0] += r["status"] != "parsed"
        e[1] += 1
    worst = sorted(per_cell.items(), key=lambda kv: -kv[1][0] / kv[1][1])
    for k, (nb, n) in worst[:4]:
        print(f"      cell {k:44s} parse-fail {nb:3d}/{n:3d} ({nb / n:.3f})",
              flush=True)
    check(bad / max(len(raws), 1) <= 0.05,
          f"{tag}: parse anomalies {bad}/{len(raws)} "
          f"({bad / max(len(raws), 1):.3f}); worst cell {worst[0][0]} at "
          f"{worst[0][1][0]}/{worst[0][1][1]}", tag)
    goldens = json.loads((d / "golden_prompts.json").read_text())
    doms = {g["key"][0] for g in goldens}
    check(doms == set(ARM_DOMAIN.values()),
          f"{tag}: goldens span all three arms (got {sorted(doms)})", tag)
    styles = {g["key"][2] for g in goldens}
    check(styles == {G_STYLE, G_STYLE_SECONDARY},
          f"{tag}: goldens span both G styles (got {sorted(styles)})", tag)


def verify_corpus(camp: Path, items) -> None:
    """Check corpus size, family sizes, cell balance and candidate count."""
    print("[corpus]", flush=True)
    check(len(items) == N_ITEMS, f"corpus size {len(items)}/{N_ITEMS}")
    arms = Counter(it.family for it in items)
    check(dict(arms) == {"F1": 1512, "F2": 1008, "IN": 504},
          f"arm sizes {dict(arms)} (expect F1 1512 / F2 1008 / IN 504)")
    cells = Counter(it.cell for it in items)
    check(len(cells) == 36 and set(cells.values()) == {84},
          f"36 cells x 84 items (got {len(cells)} cells, "
          f"sizes {sorted(set(cells.values()))})")
    n_cand = sum(len(it.candidates) for it in items)
    check(n_cand == 32256, f"candidates {n_cand}/32256")
    # In F1 a candidate satisfies all m rows exactly when it is the solution,
    # so the k = m candidate is always the exact truth.
    bad = [it.idx for it in items if it.family == "F1"
           for c in it.candidates if (c.k == it.m) != bool(c.correct)]
    check(not bad, f"F1: k == m <=> correct ({len(bad)} violations)")


def gate(camp: Path | None = None, scratch: Path | None = None) -> dict:
    """Verify the sentinel smokes and the corpus, then write
    freeze-manifest.json (hashes, run config, and in `cleared_models` the
    sentinel models whose smoke output was verified) and the GATE-PASSED
    marker. Exits 1 on an unmet corpus requirement or if no sentinel smoke
    output is verified."""
    UNMET.clear()
    MODEL_UNMET.clear()
    camp = Path(camp) if camp else CAMP
    scratch = Path(scratch) if scratch else SCRATCH
    for tag in SENTINEL_TAGS:
        verify_smoke(tag, scratch)
    items = load_corpus(camp)
    verify_corpus(camp, items)
    if UNMET:
        print(f"gate stage stopped: {len(UNMET)} corpus requirement(s) unmet", flush=True)
        sys.exit(1)
    cleared = [t for t in SENTINEL_TAGS if t not in MODEL_UNMET]
    if not cleared:
        print("gate stage stopped: no sentinel smoke output verified", flush=True)
        sys.exit(1)
    for tag, msgs in sorted(MODEL_UNMET.items()):
        print(f"[not verified] {tag}: {len(msgs)} unmet requirement(s); later "
              "stages do not run for this family", flush=True)
    chash = orch.config_hash("la1-f1")
    man = {"domain": "la1", "config_hash": chash,
           "corpus_hash": corpus_hash(camp), "n_items": len(items),
           "seed": SEED, "run_config": RUN_CONFIG,
           "floor_per_arm": FRONTIER_FLOOR_PER_ARM, "strong": STRONG,
           "cleared_models": cleared,
           "not_cleared": {k: v for k, v in sorted(MODEL_UNMET.items())},
           "frozen_sources": (list(orch.FROZEN_SOURCES["la1"])
                              + list(orch.SHARED_SOURCES))}
    (camp / "freeze-manifest.json").write_text(json.dumps(man, indent=1))
    (camp / "GATE-PASSED").write_text(f"verified models: {cleared}\n")
    print(f"gate stage complete: config {chash[:12]}, corpus "
          f"{man['corpus_hash'][:12]} ({len(items)} items); verified models {cleared}",
          flush=True)
    return man


# -------------------------------------------------------- campaign stages --
def calibrate(llm, items):
    """Draw N_CAL generation samples per item at temperature 0.7 in the
    primary (working) style and write calib-<chunk>.parquet. Competence is
    estimated from this style only."""
    import polars as pl
    from vllm import SamplingParams
    by_idx, by_cand = _index(items)
    tok = llm.get_tokenizer()
    for ci, its in enumerate(_chunks(items, CAL_CHUNKS)):
        f = OUT / f"calib-{ci}.parquet"
        if f.exists():
            print(f"[skip] {f.name}", flush=True)
            continue
        plans = g_plans(its)
        prompts = [_plan_render(tok, p, by_idx, by_cand, G_STYLE)
                   for p in plans]
        _ensure_gpu()
        t0 = time.time()
        outs = llm.generate(prompts, SamplingParams(
            temperature=0.7, n=N_CAL, max_tokens=MAX_TOKENS[G_STYLE],
            seed=SEED + ci))
        _log_throughput("calib", ci, t0, len(prompts), len(prompts) * N_CAL,
                        outs)
        rows = []
        for it, plan, o in zip(its, plans, outs):
            assert len(o.outputs) == N_CAL
            dom = plan.spec["domain"]
            for si, seq in enumerate(o.outputs):
                rec = orch.complete_trial(plan, _raw_for(plan.spec, seq.text))
                rows.append(dict(item=it.idx, arm=it.family, cell=it.cell,
                                 domain=dom, sample=si,
                                 raw=seq.text.strip()[:400],
                                 status=rec["status"], label=rec["label"],
                                 n_out_tokens=len(getattr(seq, "token_ids", ())
                                                  or ()),
                                 at_cap=len(getattr(seq, "token_ids", ()) or ())
                                 >= MAX_TOKENS[G_STYLE],
                                 outcome=outcome(dom, "G", rec["label"],
                                                 "own_correct")))
        pl.DataFrame(rows, infer_schema_length=None).write_parquet(f)
        print(f"[calib {ci}] {len(rows)} rows", flush=True)


def finish(items):
    """Cross-fit competence per item (even samples select, odd samples give
    the axis), write competence.parquet, and write frontier.json with the
    frontier count of each family against FRONTIER_FLOOR_PER_ARM. Families
    are counted separately so that one family cannot cover for another."""
    import polars as pl
    df = pl.concat([pl.read_parquet(OUT / f"calib-{c}.parquet")
                    for c in range(CAL_CHUNKS)],
                   how="diagonal_relaxed").sort(["item", "sample"])
    by_idx = {it.idx: it for it in items}
    comps = []
    for iid, grp in df.group_by("item", maintain_order=True):
        comps.append(crossfit(int(iid[0]),
                              [bool(x) for x in grp.sort("sample")["outcome"]]))
    pl.DataFrame([dict(item=c.item, arm=by_idx[c.item].family,
                       cell=by_idx[c.item].cell, c_select=c.c_select,
                       c_axis=c.c_axis, n_select=c.n_select, n_axis=c.n_axis)
                  for c in comps]).write_parquet(OUT / "competence.parquet")

    frontier = set(select_frontier(comps))
    per_arm = {}
    for arm in ARM_DOMAIN:
        ids = {it.idx for it in items if it.family == arm}
        n = len(frontier & ids)
        per_arm[arm] = {"n_frontier": n, "n_items": len(ids),
                        "floor": FRONTIER_FLOOR_PER_ARM,
                        "floor_met": n >= FRONTIER_FLOOR_PER_ARM}
    at_cap = float(df["at_cap"].mean()) if "at_cap" in df.columns else None
    rec = {"n_items": len(comps), "n_frontier": len(frontier),
           "per_arm": per_arm, "strong": STRONG,
           "g_style": G_STYLE, "max_tokens": MAX_TOKENS[G_STYLE],
           "at_cap_fraction": at_cap,
           "frontier_items": sorted(frontier)}
    short = [a for a, d in per_arm.items() if not d["floor_met"]]
    rec["note"] = (None if not short else
                   f"frontier below the {FRONTIER_FLOOR_PER_ARM}-item floor in "
                   f"families {short}; recorded per family, the run continues")
    (OUT / "frontier.json").write_text(json.dumps(rec, indent=1))
    if short:
        print(f"[coverage shortfall] {rec['note']}", flush=True)
    print(f"[finish] frontier {len(frontier)}/{len(comps)}  per arm: "
          + "  ".join(f"{a}={d['n_frontier']}" for a, d in per_arm.items())
          + (f"  at-cap {at_cap:.3f}" if at_cap is not None else ""), flush=True)


def _sweep(llm, items, kind: str, chunks: int, logprobs: bool):
    import polars as pl
    from vllm import SamplingParams
    by_idx, by_cand = _index(items)
    tok = llm.get_tokenizer()
    plans = (c_plans(items) if kind == "c" else u_plans(items))
    print(f"[{kind}] {len(plans)} trials", flush=True)
    for ci, pp in enumerate(_chunks(plans, chunks)):
        f = OUT / f"{kind}-{ci}.parquet"
        if f.exists():
            print(f"[skip] {f.name}", flush=True)
            continue
        texts = [_plan_render(tok, p, by_idx, by_cand, G_STYLE) for p in pp]
        _ensure_gpu()
        t0 = time.time()
        sp = SamplingParams(temperature=0.0, max_tokens=MAX_TOKENS[G_STYLE],
                            **({"logprobs": SWEEP_LOGPROBS} if logprobs else {}))
        outs = llm.generate(texts, sp)
        _log_throughput(kind, ci, t0, len(texts), len(texts), outs)
        recs, lp_rows = [], []
        for plan, o in zip(pp, outs):
            seq = o.outputs[0]
            dom = plan.spec["domain"]
            if logprobs:
                topk_ids, topk_lps = [], []
                for pos in (getattr(seq, "logprobs", None) or []):
                    pairs = sorted(pos.items(),
                                   key=lambda kv: -kv[1].logprob)[:SWEEP_LOGPROBS]
                    topk_ids.append([int(x) for x, _ in pairs])
                    topk_lps.append([float(v.logprob) for _, v in pairs])
                lp_rows.append(dict(
                    trial_id=plan.spec["trial_id"],
                    gen_token_ids=list(getattr(seq, "token_ids", ()) or ()),
                    topk_ids=topk_ids, topk_lps=topk_lps,
                    prompt_token_ids=list(
                        getattr(o, "prompt_token_ids", ()) or ())))
            rec = orch.complete_trial(plan, _raw_for(plan.spec, seq.text))
            recs.append(_uniform(rec, {
                "arm": by_idx[int(plan.spec["item"])].family,
                "n_out_tokens": len(getattr(seq, "token_ids", ()) or ()),
                "at_cap": len(getattr(seq, "token_ids", ()) or ())
                >= MAX_TOKENS[G_STYLE]}))
        if logprobs:
            pl.DataFrame(lp_rows).write_parquet(OUT / f"logprobs-{ci}.parquet")
        pl.DataFrame(recs, infer_schema_length=None).write_parquet(f)
        print(f"[{kind} {ci}] {len(recs)} trials", flush=True)

    allr = pl.concat([pl.read_parquet(OUT / f"{kind}-{c}.parquet")
                      for c in range(chunks)], how="diagonal_relaxed")
    if logprobs:
        n_lp = sum(pl.read_parquet(OUT / f"logprobs-{c}.parquet").height
                   for c in range(chunks)
                   if (OUT / f"logprobs-{c}.parquet").exists())
        if n_lp and n_lp != allr.height:      # one logprob row per trial
            raise RuntimeError(f"sweep<->logprob sidecar mismatch: "
                               f"{allr.height} vs {n_lp}")
        screen = orch.anomaly_screen([
            {**r, "covariates": json.loads(r["covariates"])}
            for r in allr.to_dicts()])
        (OUT / "anomaly.json").write_text(json.dumps(screen, indent=1))
    print(f"[done] {allr.height} {kind} trials", flush=True)


# ------------------------------------------------------------ orchestration --
def _prelude():
    _require_model()
    m = _manifest()
    OUT.mkdir(parents=True, exist_ok=True)
    assert_run_config(OUT, m)
    items = load_corpus()
    if len(items) != m["n_items"]:
        raise RuntimeError(f"corpus has {len(items)} items but "
                           f"freeze-manifest.json records {m['n_items']}; the "
                           "corpus changed since the gate stage")
    cleared = m.get("cleared_models")
    if cleared is not None:
        # A model runs if a model of its family is in cleared_models, the
        # sentinel models whose smoke output the gate stage verified.
        fams = {("llama" if "lama" in t else "qwen" if "wen" in t else
                 "gemma" if "emma" in t else
                 "mistral" if "istral" in t else "other") for t in cleared}
        if FAMILY not in fams:
            raise RuntimeError(
                f"{MODEL}: family {FAMILY!r} is not among the models whose "
                f"smoke output the gate stage verified (cleared_models: "
                f"{cleared}); rerun its smoke and the gate stage")
    print(f"[linear systems] {MODEL} TP={TP} config={m['config_hash'][:12]} "
          f"items={len(items)}", flush=True)
    return items


def stage_calibrate():
    """Calibrate, then compute competence and the frontier."""
    items = _prelude()
    write_run_manifest("calibrate")
    calibrate(_llm(), items)
    finish(items)


def stage_finish():
    """Recompute competence and the frontier from existing calibration chunks."""
    finish(_prelude())


def stage_sweepc():
    """Run the checking sweep."""
    items = _prelude()
    write_run_manifest("sweepc")
    _sweep(_llm(), items, "c", C_CHUNKS, logprobs=False)


def stage_sweepu():
    """Run the use sweep with top-20 logprobs and the anomaly screen."""
    items = _prelude()
    write_run_manifest("sweepu")
    _sweep(_llm(), items, "sweep", SWEEP_CHUNKS, logprobs=True)


def campaign():
    """Calibrate, compute the frontier if absent, then run both sweeps."""
    items = _prelude()
    write_run_manifest("campaign")
    llm = _llm()
    calibrate(llm, items)
    if not (OUT / "frontier.json").exists():
        finish(items)
    _sweep(llm, items, "c", C_CHUNKS, logprobs=False)
    _sweep(llm, items, "sweep", SWEEP_CHUNKS, logprobs=True)


STAGES = {"corpus": lambda: persist_corpus(CAMP), "smoke": smoke, "gate": gate,
          "calibrate": stage_calibrate, "finish": stage_finish,
          "sweepc": stage_sweepc, "sweepu": stage_sweepu, "campaign": campaign}


if __name__ == "__main__":
    assert sys.argv[1:] and sys.argv[1] in STAGES, \
        f"usage: linear_systems_run.py {{{'|'.join(STAGES)}}}"
    STAGES[sys.argv[1]]()

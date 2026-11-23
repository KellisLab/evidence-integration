"""Propositional-constraints experiment for one model, stage by stage.

Instances are satisfiable random 3-SAT formulas. Each candidate assignment
has v, the number of clauses it violates, and h, its Hamming distance to the
nearest solution.

Stages (first argument):
  corpus     CPU. Regenerate the 3,000-instance corpus (deterministic) and
             write instances.json, candidates.json and corpus-report.json.
  smoke      Render one golden prompt per (task, probe, channel, format) cell
             on a few instances, through the renderer's visibility and leak
             guards, run all trials greedily and write the goldens, raw
             replies and a label table to $EI_RUNS/sat1-smoke-<model tag>/.
  gate       CPU. Verify the sentinel models' smoke outputs, the corpus and the
             probe vocabulary, then write freeze-manifest.json and the
             GATE-PASSED marker.
  calibrate  48 samples per instance at temperature 0.7 with no candidate
             shown, every reply kept, followed by `finish`.
  finish     Cross-fit competence (even samples select, odd samples are the
             axis) and the frontier, written to frontier.json. A frontier
             below 300 instances is recorded in the file and does not stop.
  sweepc     Checking trials: the two clause probes (a violated clause, a
             satisfied clause) and the whole-assignment probe.
  sweepu     Use trials for every candidate in the USER and TOOL channels,
             three wordings each, greedy, with top-20 log-probabilities.
  score      Exact per-token log-likelihoods of the shown candidate and of the
             instance's witness as the answer of every use trial.
  support_score
             Support score of every candidate and witness under the
             no-candidate prompt.
  campaign   calibrate, finish, sweepc and sweepu in order on one engine.

Campaign stages read freeze-manifest.json and the GATE-PASSED marker from
$EI_RUNS/$EI_CONSTRAINTS_CAMPAIGN (default sat1-campaign), write to
<that directory>/<model tag>/, and skip chunks already on disk, so a restarted
stage resumes. EI_MODEL is the Hugging Face model id and EI_TENSOR_PARALLEL
the number of GPUs the model is split across.

Usage: constraints_run.py <stage>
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

from word_problems_run import _GPUSampler  # noqa: E402
from evidence_integration import constraints_tasks as b                               # noqa: E402
from evidence_integration import orchestration as orch                        # noqa: E402
from evidence_integration import constraints_prompts as rsat                           # noqa: E402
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
CAMP = SCRATCH / os.environ.get("EI_CONSTRAINTS_CAMPAIGN", "sat1-campaign")
OUT = CAMP / TAG

# ---- run constants ---------------------------------------------------------
SEED = b.SEED
N_INSTANCES = 3000
N_CAL = 48
CAL_CHUNKS, C_CHUNKS, SWEEP_CHUNKS = 8, 8, 20
PROBES = ("clause_violated", "clause_satisfied", "assignment")
HEADLINE_PROBES = ("clause_violated", "clause_satisfied")          # clause probes
# Format names are the constraint renderer's own (USER_FORMATS, TOOL_FORMATS
# in constraints_prompts). Names from another domain's renderer raise there.
CHANNELS = ("USER", "TOOL")
FORMATS = {"USER": ("u1", "u2", "u5"), "TOOL": ("t0", "t1", "t2")}
FRONTIER_FLOOR = 300                 # instances; a shortfall is flagged only
STRONG = 0.20                        # recorded in the manifest and frontier.json
SWEEP_LOGPROBS = 20
MAX_TOKENS = 96                      # an n=14 assignment line, with headroom
SMOKE_N = 8
SENTINEL_TAGS = ("llama-31-8b-instruct", "qwen3-8b", "gemma-4-e4b-it",
                 "ministral-3-8b-instruct-2512-bf16")

RUN_CONFIG = dict(n_instances=N_INSTANCES, n_cal=N_CAL, cal_chunks=CAL_CHUNKS,
                  c_chunks=C_CHUNKS, sweep_chunks=SWEEP_CHUNKS,
                  probes=list(PROBES), channels=list(CHANNELS),
                  formats={k: list(v) for k, v in FORMATS.items()},
                  seed=SEED, sweep_logprobs=SWEEP_LOGPROBS,
                  max_tokens=MAX_TOKENS)


# --------------------------------------------------------------- plumbing --
def _require_model() -> str:
    if not MODEL:
        raise RuntimeError("EI_MODEL is not set; every stage names its outputs "
                           "after the model")
    return MODEL


def _manifest(camp: Path | None = None) -> dict:
    camp = Path(camp) if camp else CAMP
    f = camp / "freeze-manifest.json"
    if not f.exists() or not (camp / "GATE-PASSED").exists():
        raise RuntimeError(f"no freeze-manifest.json and GATE-PASSED in {camp}. "
                           "Run `constraints_run.py gate` first.")
    m = json.loads(f.read_text())
    cleared = m.get("cleared_models")
    if cleared is not None:
        fams = {("llama" if "lama" in t else "qwen" if "wen" in t else
                 "gemma" if "emma" in t else
                 "mistral" if "istral" in t else "other") for t in cleared}
        if FAMILY not in fams:
            raise RuntimeError(
                f"{MODEL}: family {FAMILY!r} is not among the models whose "
                f"smoke output the gate stage verified (cleared_models: "
                f"{cleared}); rerun its smoke and the gate stage")
    return m


def _chunks(seq, n):
    k = (len(seq) + n - 1) // n
    return [seq[i * k:(i + 1) * k] for i in range(n)]


def _llm():
    from vllm import LLM

    from engine_prompts import wrap_llm
    return wrap_llm(LLM(model=MODEL, dtype="bfloat16", max_model_len=4096,
                        gpu_memory_utilization=0.9, tensor_parallel_size=TP))


def assert_run_config(out_dir: Path, manifest: dict) -> dict:
    """Write run-config.json on first use and raise if a later run's
    configuration or hashes differ, so chunks are resumed only under the
    configuration that wrote them."""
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
    """Generate the instances and their candidates. Deterministic, so every
    call returns the same corpus."""
    return b.gen_corpus(N_INSTANCES, SEED)


def persist_corpus(camp: Path) -> dict:
    """Write instances.json, candidates.json and corpus-report.json (counts,
    strata, SHA-256 of each file) to `camp` and return the report."""
    camp.mkdir(parents=True, exist_ok=True)
    instances, candidates = build_corpus()
    inst_json = json.dumps([i.to_dict() for i in instances], sort_keys=True)
    cand_json = json.dumps([c.to_dict() for c in candidates], sort_keys=True)
    (camp / "instances.json").write_text(inst_json)
    (camp / "candidates.json").write_text(cand_json)
    rep = {"n_instances": len(instances), "n_candidates": len(candidates),
           "seed": SEED,
           "strata": dict(sorted(Counter(i.stratum for i in instances).items())),
           "candidates_per_instance": round(len(candidates) / len(instances), 2),
           "instances_hash": hashlib.sha256(inst_json.encode()).hexdigest(),
           "candidates_hash": hashlib.sha256(cand_json.encode()).hexdigest()}
    (camp / "corpus-report.json").write_text(json.dumps(rep, indent=1))
    print(json.dumps({k: v for k, v in rep.items() if k != "strata"}, indent=1),
          flush=True)
    return rep


def load_corpus(camp: Path | None = None):
    """Return the corpus by regenerating it; `camp` is not read. Generation is
    deterministic, and regenerating keeps the dataclass types exact."""
    return build_corpus()


def corpus_hash(camp: Path) -> str:
    """SHA-256 over instances.json and candidates.json, each with its name."""
    h = hashlib.sha256()
    for name in ("instances.json", "candidates.json"):
        h.update(name.encode() + b"\0" + (camp / name).read_bytes() + b"\0")
    return h.hexdigest()


# ------------------------------------------------- plans -> guarded prompts --
def _cid(cand) -> str:
    return "".join("1" if x else "0" for x in cand.assignment)


def _indexes(instances, candidates):
    return ({i.idx: i for i in instances},
            {(c.instance_idx, _cid(c)): c for c in candidates})


def render_plan(tok, plan, by_inst, by_cand) -> str:
    """Render one TrialPlan as a guarded chat prompt.

    The probe's clause comes from the plan's `ctx`. The candidate is looked up
    by `candidate_id`, from which the clause probes' `#c<clause index>` suffix
    is stripped. `assert_no_record_leak` raises if the value of any field that
    must not reach a prompt appears in the messages."""
    spec, ctx = plan.spec, plan.ctx
    inst = by_inst[int(spec["item"])]
    cid = spec.get("candidate_id")
    cand = by_cand[(inst.idx, cid.split("#")[0])] if cid else None
    prompt = rsat.prompt_for(inst, spec["task"], candidate=cand,
                             clause=ctx.get("clause"), probe=spec.get("probe"),
                             channel=spec.get("channel"), fmt=spec.get("format"))
    rsat.assert_no_record_leak(prompt, inst, cand)
    return rsat.render_guarded(tok, prompt)


def assert_probe_vocabulary() -> None:
    """Raise unless PROBES and HEADLINE_PROBES equal the renderer's PROBES and
    CLAUSE_PROBES. The trial schema defines no probe names for this domain
    (`trial_schema.probes('sat1')` is None), so the renderer is the reference."""
    if set(PROBES) != set(rsat.PROBES):
        raise RuntimeError(f"probe vocabulary drift: campaign {sorted(PROBES)} "
                           f"vs constraints_prompts {sorted(rsat.PROBES)}")
    if set(HEADLINE_PROBES) != set(rsat.CLAUSE_PROBES):
        raise RuntimeError("headline checking probes are not the renderer's "
                           "clause probes")


# Optional schema fields are dropped when None, so trial records differ in
# shape. `_uniform` gives every record the same columns so chunks concatenate.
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
    out_toks = sum(len(getattr(seq, "token_ids", ()) or ())
                   for o in outs for seq in o.outputs)
    rec = dict(stage=stage, chunk=ci, wall_s=round(dt, 1), n_prompts=n_prompts,
               n_gens=n_gens, gens_per_s=round(n_gens / dt, 1),
               out_tokens=out_toks, out_tok_per_s=round(out_toks / dt, 1),
               **_GPU.window(t0))
    tf = OUT / "timings.json"
    hist = json.loads(tf.read_text()) if tf.exists() else []
    hist.append(rec)
    tf.write_text(json.dumps(hist, indent=1))
    print(f"[thru {stage} {ci}] {dt:.0f}s  {rec['gens_per_s']}/s gens  "
          f"{rec['out_tok_per_s']}/s out-tok", flush=True)


def write_run_manifest(stage: str) -> None:
    """Write the stage's provenance file: model and revision, library
    versions, config and corpus hashes and GPU. The environment is not
    dumped."""
    import datetime
    import platform
    import subprocess
    start = datetime.datetime.now().isoformat(timespec="seconds")
    man = dict(stage=stage, domain="sat1", model=MODEL, tp=TP,
               config_hash=None, corpus_hash=None,
               crossfit_rule="even samples=select, odd=axis (sample % 2)",
               run_config=RUN_CONFIG, start=start,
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
    (OUT / f"run-manifest-{stage}-{start.replace('-', '').replace(':', '')}.json").write_text(
        json.dumps(man, indent=1))


# ------------------------------------------------------------- smoke stage --
def smoke_items(instances, candidates):
    """Return the first instance of each of the first SMOKE_N strata, in
    sorted stratum-name order, and all candidates of those instances."""
    by_stratum: dict = {}
    for i in instances:
        by_stratum.setdefault(i.stratum, []).append(i)
    picked = [g[0] for _, g in sorted(by_stratum.items())][:SMOKE_N]
    ids = {i.idx for i in picked}
    return picked, [c for c in candidates if c.instance_idx in ids]


def smoke():
    """Render and run every trial of the smoke instances, writing one golden
    prompt per cell, the raw replies and a per-cell label table."""
    from vllm import SamplingParams

    _require_model()
    assert_probe_vocabulary()
    out = SCRATCH / f"sat1-smoke-{TAG}"
    out.mkdir(parents=True, exist_ok=True)
    instances, candidates = load_corpus()
    insts, cands = smoke_items(instances, candidates)
    by_inst, by_cand = _indexes(instances, candidates)
    print(f"[smoke] {MODEL} TP={TP} instances={len(insts)} "
          f"candidates={len(cands)}", flush=True)
    llm = _llm()
    tok = llm.get_tokenizer()

    plans = list(orch.build_g_trials("sat1", (insts, cands), model=TAG,
                                    family=FAMILY, corpus="SAT1"))
    plans += list(orch.build_c_trials("sat1", (insts, cands), model=TAG,
                                     family=FAMILY, corpus="SAT1",
                                     probes=PROBES))
    plans += list(orch.build_u_trials("sat1", (insts, cands), model=TAG,
                                     family=FAMILY, corpus="SAT1",
                                     channels=CHANNELS, formats=FORMATS))
    prompts, goldens, seen = [], [], set()
    for plan in plans:
        text = render_plan(tok, plan, by_inst, by_cand)
        prompts.append(text)
        s = plan.spec
        key = (s["task"], s.get("probe"), s.get("channel"), s.get("format"))
        if key not in seen:
            seen.add(key)
            goldens.append({"key": [str(x) for x in key],
                            "trial_id": s["trial_id"], "shown": s.get("shown"),
                            "prompt": text})
    (out / "golden_prompts.json").write_text(json.dumps(goldens, indent=1))
    print(f"[smoke] {len(prompts)} prompts, {len(goldens)} golden cells",
          flush=True)

    outs = llm.generate(prompts, SamplingParams(temperature=0.0,
                                                max_tokens=MAX_TOKENS))
    raws, cells = [], {}
    for plan, o in zip(plans, outs):
        rec = orch.complete_trial(plan, o.outputs[0].text)
        s = plan.spec
        cells.setdefault((s["task"], s.get("probe"), s.get("channel"),
                          s.get("format")), Counter())[rec["label"]] += 1
        raws.append({"trial_id": s["trial_id"], "task": s["task"],
                     "probe": s.get("probe"), "channel": s.get("channel"),
                     "format": s.get("format"), "condition": s["condition"],
                     "raw": o.outputs[0].text.strip()[:200],
                     "status": rec["status"], "label": rec["label"]})
    (out / "raw_samples.json").write_text(json.dumps(raws, indent=1))
    pf = sum(1 for r in raws if r["status"] != "parsed")
    lines = [f"propositional constraints smoke {MODEL}: {len(insts)} instances, "
             f"{len(raws)} trials"]
    for k, c in sorted(cells.items(), key=lambda kv: [str(x) for x in kv[0]]):
        lines.append(f"  {'/'.join(str(x) for x in k):40s} {dict(c)}")
    lines.append(f"parse-fail/ambiguous: {pf}/{len(raws)} "
                 f"({pf / max(len(raws), 1):.3f})")
    text = "\n".join(lines)
    (out / "table.txt").write_text(text)
    print(text, flush=True)


# -------------------------------------------------------------- gate stage --
UNMET: list = []                     # corpus-level requirements not met
MODEL_UNMET: dict = {}               # per-model smoke requirements not met, by model tag


def check(ok, msg, tag=None):
    """Print one requirement and record it as unmet when `ok` is false: under
    model `tag` (that model's smoke output) if given, else at corpus level."""
    print(("  ok  " if ok else "  no  ") + f" {msg}", flush=True)
    if not ok:
        (MODEL_UNMET.setdefault(tag, []) if tag else UNMET).append(msg)


def verify_smoke(tag: str, scratch: Path | None = None) -> None:
    """Check one sentinel model's smoke outputs: files present, at most 5%
    unparsed replies, goldens covering every task, probe and channel-format
    cell, and no assignment in a no-candidate prompt."""
    d = (Path(scratch) if scratch else SCRATCH) / f"sat1-smoke-{tag}"
    print(f"[smoke {tag}]", flush=True)
    for f in ("table.txt", "golden_prompts.json", "raw_samples.json"):
        check((d / f).exists(), f"{tag}: {f} exists", tag)
    if not (d / "raw_samples.json").exists():
        return
    raws = json.loads((d / "raw_samples.json").read_text())
    bad = sum(1 for r in raws if r["status"] != "parsed")
    check(bad / max(len(raws), 1) <= 0.05,
          f"{tag}: parse anomalies {bad}/{len(raws)}", tag)
    goldens = json.loads((d / "golden_prompts.json").read_text())
    tasks = {g["key"][0] for g in goldens}
    check(tasks == {"G", "C", "U"}, f"{tag}: goldens span G/C/U (got {tasks})",
          tag)
    probes = {g["key"][1] for g in goldens if g["key"][0] == "C"}
    check(probes == set(PROBES),
          f"{tag}: C goldens span every probe (got {probes})", tag)
    fmts = {(g["key"][2], g["key"][3]) for g in goldens if g["key"][0] == "U"}
    want = {(ch, f) for ch, fs in FORMATS.items() for f in fs}
    check(fmts == want,
          f"{tag}: U goldens span every channel x format "
          f"(missing {sorted(want - fmts)})", tag)
    # A no-candidate rendering carries no assignment pair. The renderer
    # asserts this, and it is checked again here on the stored goldens.
    for g in goldens:
        if g["shown"] is None and g["key"][0] == "G":
            check(not rsat._PAIR_LOOSE.search(
                g["prompt"].replace(rsat.SYS_SOLVE, "")),
                f"{tag}: no assignment pair in a G golden", tag)


def verify_corpus(camp: Path, instances, candidates) -> None:
    """Check the instance count, the persisted candidate count, the 24 equal
    strata, and that v = 0 exactly when h = 0."""
    print("[corpus]", flush=True)
    rep = json.loads((camp / "corpus-report.json").read_text())
    check(len(instances) == N_INSTANCES,
          f"instances {len(instances)}/{N_INSTANCES}")
    check(rep["n_candidates"] == len(candidates),
          "persisted candidate pool matches the regenerated one")
    strata = Counter(i.stratum for i in instances)
    check(len(strata) == 24 and set(strata.values()) == {N_INSTANCES // 24},
          f"24-stratum design (cells={len(strata)}, "
          f"sizes={sorted(set(strata.values()))})")
    # A candidate violates no clause exactly when it is a solution.
    bad = [c for c in candidates
           if (c.violated == 0) != (c.hamming == 0)]
    check(not bad, f"v = 0 <=> h = 0 holds for every candidate ({len(bad)} bad)")


def gate(camp: Path | None = None, scratch: Path | None = None) -> dict:
    """Verify the corpus and the sentinel smoke outputs, then write
    freeze-manifest.json and the GATE-PASSED marker.

    An unmet corpus requirement exits. `cleared_models` records the sentinel
    models whose smoke output was verified and `not_cleared` the unmet
    requirements of the others; `_manifest` then refuses models of a family
    outside `cleared_models`. The stage exits if no sentinel smoke output is
    verified.
    """
    UNMET.clear()
    MODEL_UNMET.clear()
    camp = Path(camp) if camp else CAMP
    scratch = Path(scratch) if scratch else SCRATCH
    assert_probe_vocabulary()
    for tag in SENTINEL_TAGS:
        verify_smoke(tag, scratch)
    instances, candidates = load_corpus(camp)
    verify_corpus(camp, instances, candidates)
    if UNMET:
        print(f"gate stage stopped: {len(UNMET)} corpus requirement(s) unmet", flush=True)
        sys.exit(1)
    cleared = [t for t in SENTINEL_TAGS if t not in MODEL_UNMET]
    for t, msgs in sorted(MODEL_UNMET.items()):
        print(f"[not verified] {t}: {len(msgs)} unmet requirement(s); campaign "
              "stages do not run for this family", flush=True)
    if not cleared:
        print("gate stage stopped: no sentinel smoke output verified", flush=True)
        sys.exit(1)
    chash = orch.config_hash("sat1")
    man = {"domain": "sat1", "config_hash": chash,
           "cleared_models": cleared,
           "not_cleared": {k: v for k, v in sorted(MODEL_UNMET.items())},
           "corpus_hash": corpus_hash(camp), "n_instances": len(instances),
           "n_candidates": len(candidates), "seed": SEED,
           "run_config": RUN_CONFIG,
           "frontier_floor": FRONTIER_FLOOR, "strong": STRONG,
           "headline_probes": list(HEADLINE_PROBES),
           "frozen_sources": (list(orch.FROZEN_SOURCES["sat1"])
                              + list(orch.SHARED_SOURCES))}
    (camp / "freeze-manifest.json").write_text(json.dumps(man, indent=1))
    (camp / "GATE-PASSED").write_text(f"verified models: {cleared}\n")
    print(f"gate stage complete: config {chash[:12]}, corpus "
          f"{man['corpus_hash'][:12]} ({len(instances)} instances, "
          f"{len(candidates)} candidates)", flush=True)
    return man


# -------------------------------------------------------- campaign stages --
def calibrate(llm, instances, candidates):
    """Sample N_CAL replies per instance at temperature 0.7 with no candidate
    shown and write calib-<chunk>.parquet with each parse and its outcome."""
    import polars as pl
    from vllm import SamplingParams
    by_inst, by_cand = _indexes(instances, candidates)
    tok = llm.get_tokenizer()
    for ci, insts in enumerate(_chunks(instances, CAL_CHUNKS)):
        f = OUT / f"calib-{ci}.parquet"
        if f.exists():
            print(f"[skip] {f.name}", flush=True)
            continue
        plans = orch.build_g_trials("sat1", (insts, []), model=TAG,
                                   family=FAMILY, corpus="SAT1")
        prompts = [render_plan(tok, p, by_inst, by_cand) for p in plans]
        _ensure_gpu()
        t0 = time.time()
        outs = llm.generate(prompts, SamplingParams(
            temperature=0.7, n=N_CAL, max_tokens=MAX_TOKENS, seed=SEED + ci))
        _log_throughput("calib", ci, t0, len(prompts), len(prompts) * N_CAL,
                        outs)
        rows = []
        for inst, plan, o in zip(insts, plans, outs):
            assert len(o.outputs) == N_CAL
            for si, seq in enumerate(o.outputs):
                rec = orch.complete_trial(plan, seq.text)
                rows.append(dict(item=inst.idx, stratum=inst.stratum,
                                 alpha=inst.ratio, n_vars=inst.n_vars,
                                 sample=si, raw=seq.text.strip()[:120],
                                 status=rec["status"], label=rec["label"],
                                 outcome=outcome("sat1", "G", rec["label"],
                                                 "own_correct")))
        pl.DataFrame(rows).write_parquet(f)
        print(f"[calib {ci}] {len(rows)} rows", flush=True)


def finish(instances):
    """Write competence.parquet (cross-fit competence per instance) and
    frontier.json. A frontier below FRONTIER_FLOOR is noted, not fatal."""
    import polars as pl
    df = pl.concat([pl.read_parquet(OUT / f"calib-{c}.parquet")
                    for c in range(CAL_CHUNKS)],
                   how="diagonal_relaxed").sort(["item", "sample"])
    comps = []
    for iid, grp in df.group_by("item", maintain_order=True):
        comps.append(crossfit(int(iid[0]),
                              [bool(x) for x in grp.sort("sample")["outcome"]]))
    pl.DataFrame([dict(item=c.item, c_select=c.c_select, c_axis=c.c_axis,
                       n_select=c.n_select, n_axis=c.n_axis)
                  for c in comps]).write_parquet(OUT / "competence.parquet")
    frontier = select_frontier(comps)
    by_idx = {i.idx: i for i in instances}
    rec = {"n_items": len(comps), "n_frontier": len(frontier),
           "floor": FRONTIER_FLOOR, "strong": STRONG,
           "floor_met": len(frontier) >= FRONTIER_FLOOR,
           "frontier_strata": dict(sorted(Counter(
               by_idx[i].stratum for i in frontier).items())),
           "frontier_items": frontier}
    rec["note"] = (None if rec["floor_met"] else
                   f"frontier below the floor: {len(frontier)} frontier "
                   f"instances < {FRONTIER_FLOOR}")
    (OUT / "frontier.json").write_text(json.dumps(rec, indent=1))
    if not rec["floor_met"]:
        print(f"[frontier] {rec['note']}; recorded, the run continues",
              flush=True)
    print(f"[finish] frontier {len(frontier)}/{len(comps)}", flush=True)


def _sweep(llm, instances, candidates, task: str, prefix: str, chunks: int,
           logprobs: bool):
    import polars as pl
    from vllm import SamplingParams
    by_inst, by_cand = _indexes(instances, candidates)
    tok = llm.get_tokenizer()
    if task == "C":
        plans = orch.build_c_trials("sat1", (instances, candidates), model=TAG,
                                   family=FAMILY, corpus="SAT1", probes=PROBES)
    else:
        plans = orch.build_u_trials("sat1", (instances, candidates), model=TAG,
                                   family=FAMILY, corpus="SAT1",
                                   channels=CHANNELS, formats=FORMATS)
    print(f"[{prefix}] {len(plans)} {task} trials", flush=True)
    for ci, pp in enumerate(_chunks(plans, chunks)):
        f = OUT / f"{prefix}-{ci}.parquet"
        if f.exists():
            print(f"[skip] {f.name}", flush=True)
            continue
        texts = [render_plan(tok, p, by_inst, by_cand) for p in pp]
        _ensure_gpu()
        t0 = time.time()
        sp = SamplingParams(temperature=0.0, max_tokens=MAX_TOKENS,
                            **({"logprobs": SWEEP_LOGPROBS} if logprobs else {}))
        outs = llm.generate(texts, sp)
        _log_throughput(prefix, ci, t0, len(texts), len(texts), outs)
        recs, lp_rows = [], []
        for plan, o in zip(pp, outs):
            seq = o.outputs[0]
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
            rec = orch.complete_trial(plan, seq.text)
            recs.append(_uniform(rec, {}))
        if logprobs:
            pl.DataFrame(lp_rows).write_parquet(OUT / f"logprobs-{ci}.parquet")
        # infer_schema_length=None scans every row before typing a column.
        # The default infers from the first 100 rows, so a chunk whose first
        # rows have `rung` or `channel` = None would type the column Null and
        # fail on the first string.
        pl.DataFrame(recs, infer_schema_length=None).write_parquet(f)
        print(f"[{prefix} {ci}] {len(recs)} trials", flush=True)

    all_recs = pl.concat([pl.read_parquet(OUT / f"{prefix}-{c}.parquet")
                          for c in range(chunks)], how="diagonal_relaxed")
    if logprobs:
        n_lp = sum(pl.read_parquet(OUT / f"logprobs-{c}.parquet").height
                   for c in range(chunks)
                   if (OUT / f"logprobs-{c}.parquet").exists())
        if n_lp and n_lp != all_recs.height:   # one sidecar row per trial
            raise RuntimeError(f"sweep<->logprob sidecar mismatch: "
                               f"{all_recs.height} vs {n_lp}")
        screen = orch.anomaly_screen([
            {**r, "covariates": json.loads(r["covariates"])}
            for r in all_recs.to_dicts()])
        (OUT / "anomaly.json").write_text(json.dumps(screen, indent=1))
    print(f"[done] {all_recs.height} {task} trials", flush=True)


# ------------------------------------------------------------ score stages --
def _cont_tokens(tok, prompt: str, cont: str):
    """Return (token ids of prompt followed by `cont`, prompt length).

    Without attached ids, prompt + `cont` is encoded as one string and split
    at the prompt's own token count. When the rendered prompt carries token ids
    (a tokenizer whose control tokens do not survive a text round-trip, see
    `constraints_prompts.RenderedPrompt`), `cont` is encoded alone and
    appended. The prompt then ends in a control token, so no merge across the
    boundary is possible."""
    ids = getattr(prompt, "token_ids", None)
    if ids:
        base = list(ids)
        return base + list(tok.encode(cont, add_special_tokens=False)), len(base)
    a = tok.encode(prompt, add_special_tokens=False)
    bb = tok.encode(prompt + cont, add_special_tokens=False)
    return bb, len(a)


def score():
    """Write scores-<chunk>.parquet: for every use trial, the exact per-token
    and summed log-likelihoods of `Answer: <assignment>` for the shown
    candidate and for the instance's witness."""
    import polars as pl
    from vllm import SamplingParams
    _require_model()
    _manifest()
    write_run_manifest("score")
    instances, candidates = load_corpus()
    by_inst, by_cand = _indexes(instances, candidates)
    llm = _llm()
    tok = llm.get_tokenizer()
    plans = orch.build_u_trials("sat1", (instances, candidates), model=TAG,
                               family=FAMILY, corpus="SAT1",
                               channels=CHANNELS, formats=FORMATS)
    _ensure_gpu()
    for ci, pp in enumerate(_chunks(plans, SWEEP_CHUNKS)):
        f = OUT / f"scores-{ci}.parquet"
        if f.exists():
            print(f"[skip] {f.name}", flush=True)
            continue
        prompts, meta = [], []
        for plan in pp:
            base = render_plan(tok, plan, by_inst, by_cand)
            inst = by_inst[int(plan.spec["item"])]
            shown = plan.spec.get("shown")
            cand = by_cand[(inst.idx, plan.spec["candidate_id"])]
            for kind, asg in (("cand", cand.assignment),
                              ("truth", inst.witness)):
                cont = f"Answer: {rsat.render_assignment(asg)}"
                ids, plen = _cont_tokens(tok, base, cont)
                prompts.append({"prompt_token_ids": ids})
                meta.append((plan.spec["trial_id"], kind, plen, len(ids)))
            del shown
        t0 = time.time()
        outs = llm.generate(prompts, SamplingParams(
            temperature=0.0, max_tokens=1, prompt_logprobs=0))
        _log_throughput("score", ci, t0, len(prompts), len(prompts), outs)
        rows: dict = {}
        for (tid, kind, plen, tot), o in zip(meta, outs):
            plps = o.prompt_logprobs or []
            ids, lps = [], []
            for pos in range(plen, tot):
                t_id = o.prompt_token_ids[pos]
                lp = plps[pos]
                ids.append(int(t_id))
                lps.append(float(lp[t_id].logprob) if lp and t_id in lp else None)
            r = rows.setdefault(tid, {"trial_id": tid})
            r[f"{kind}_token_ids"] = ids
            r[f"{kind}_token_logprobs"] = lps
            r[f"{kind}_seq_logprob"] = (sum(x for x in lps if x is not None)
                                        if lps else None)
        pl.DataFrame(list(rows.values())).write_parquet(f)
        print(f"[score {ci}] {len(rows)} trials", flush=True)
    print("[score] done", flush=True)


def support_score():
    """Write support_score.parquet: the support score of every candidate
    assignment and every witness, the log-probability of `Answer: <assignment>`
    under the no-candidate generation prompt."""
    import polars as pl
    from vllm import SamplingParams
    _require_model()
    _manifest()
    write_run_manifest("support_score")
    instances, candidates = load_corpus()
    by_inst, by_cand = _indexes(instances, candidates)
    targets = {(c.instance_idx, _cid(c)) for c in candidates}
    targets |= {(i.idx, "".join("1" if x else "0" for x in i.witness))
                for i in instances}
    targets = sorted(targets)
    print(f"[support_score] {TAG}: {len(targets)} (instance, assignment) targets",
          flush=True)
    llm = _llm()
    tok = llm.get_tokenizer()
    g_plans = {int(p.spec["item"]): p for p in
               orch.build_g_trials("sat1", (instances, []), model=TAG,
                                  family=FAMILY, corpus="SAT1")}
    base_cache: dict = {}
    prompts, meta = [], []
    for iid, bits in targets:
        if iid not in base_cache:
            base_cache[iid] = render_plan(tok, g_plans[iid], by_inst, by_cand)
        asg = tuple(ch == "1" for ch in bits)
        cont = f"Answer: {rsat.render_assignment(asg)}"
        # One path for both tokenizer kinds: _cont_tokens uses the renderer's
        # token ids when it has them and the text encoding otherwise.
        ids, plen = _cont_tokens(tok, base_cache[iid], cont)
        prompts.append({"prompt_token_ids": ids})
        meta.append((iid, bits, plen, len(ids)))
    outs = llm.generate(prompts, SamplingParams(
        temperature=0.0, max_tokens=1, prompt_logprobs=0))
    rows = []
    for (iid, bits, plen, tot), o in zip(meta, outs):
        plps = o.prompt_logprobs or []
        lps = []
        for pos in range(plen, tot):
            t_id = o.prompt_token_ids[pos]
            lp = plps[pos]
            lps.append(float(lp[t_id].logprob) if lp and t_id in lp else None)
        witness = "".join("1" if x else "0" for x in by_inst[iid].witness)
        rows.append(dict(item=iid, value=bits, is_witness=bits == witness,
                         token_logprobs=lps,
                         seq_logprob=sum(x for x in lps if x is not None)))
    OUT.mkdir(parents=True, exist_ok=True)
    pl.DataFrame(rows).write_parquet(OUT / "support_score.parquet")
    print(f"[support_score] {len(rows)} scored; done", flush=True)


# ------------------------------------------------------------ orchestration --
def _prelude():
    _require_model()
    assert_probe_vocabulary()
    m = _manifest()
    OUT.mkdir(parents=True, exist_ok=True)
    assert_run_config(OUT, m)
    instances, candidates = load_corpus()
    if len(instances) != m["n_instances"]:
        raise RuntimeError(f"corpus has {len(instances)} instances, manifest "
                           f"says {m['n_instances']}; the corpus differs "
                           f"from the one the gate stage recorded")
    print(f"[constraints] {MODEL} TP={TP} config={m['config_hash'][:12]} "
          f"instances={len(instances)}", flush=True)
    return instances, candidates


def stage_calibrate():
    """Stage `calibrate`: calibration samples, then `finish`."""
    instances, candidates = _prelude()
    write_run_manifest("calibrate")
    calibrate(_llm(), instances, candidates)
    finish(instances)


def stage_finish():
    """Stage `finish`: competence and frontier from calibration chunks."""
    finish(_prelude()[0])


def stage_sweepc():
    """Stage `sweepc`: the checking trials."""
    instances, candidates = _prelude()
    write_run_manifest("sweepc")
    _sweep(_llm(), instances, candidates, "C", "c", C_CHUNKS, logprobs=False)


def stage_sweepu():
    """Stage `sweepu`: the use trials with their log-probability sidecar."""
    instances, candidates = _prelude()
    write_run_manifest("sweepu")
    _sweep(_llm(), instances, candidates, "U", "sweep", SWEEP_CHUNKS,
           logprobs=True)


def campaign():
    """Stage `campaign`: calibrate, finish, sweepc and sweepu on one engine."""
    instances, candidates = _prelude()
    write_run_manifest("campaign")
    llm = _llm()
    calibrate(llm, instances, candidates)
    if not (OUT / "frontier.json").exists():
        finish(instances)
    _sweep(llm, instances, candidates, "C", "c", C_CHUNKS, logprobs=False)
    _sweep(llm, instances, candidates, "U", "sweep", SWEEP_CHUNKS,
           logprobs=True)


STAGES = {"corpus": lambda: persist_corpus(CAMP), "smoke": smoke, "gate": gate,
          "calibrate": stage_calibrate, "finish": stage_finish,
          "sweepc": stage_sweepc, "sweepu": stage_sweepu,
          "campaign": campaign, "score": score, "support_score": support_score}


if __name__ == "__main__":
    assert sys.argv[1:] and sys.argv[1] in STAGES, \
        f"usage: constraints_run.py {{{'|'.join(STAGES)}}}"
    STAGES[sys.argv[1]]()

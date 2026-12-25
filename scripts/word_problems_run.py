"""Word-problem experiment (GSM8K test split) for one model, run stage by stage.

Model stages write their output in chunks, and chunks already on disk are
skipped, so a restarted job resumes where it stopped.

Stages:
  corpus     Download the GSM8K test split at a fixed revision into
             corpus.jsonl, write the resampled variants (same question with
             new numbers) to resampled.jsonl, and write corpus-report.json.
             No model runs.
  smoke      Render a few items under every (task, reasoning style, judge
             target, channel, format, condition) cell, with the visibility
             guards of word_problems_prompts, generate greedily and write
             golden_prompts.json, raw_samples.json and table.txt to
             $EI_RUNS/gsm1-smoke-<model tag>/. Only the gate stage reads them.
  gate       Verify the smoke output of the four sentinel models and the corpus
             invariants, then write freeze-manifest.json (config hash over the
             word-problem sources plus word_problems_prompts.py and
             word_problems_resampling.py, corpus hash, the working-allowed C
             items, and in cleared_models the sentinel models whose smoke
             output was verified) and the GATE-PASSED marker. Every
             later stage needs both files.
  calibrate  48 samples per item at temperature 0.7 under the generation
             prompt (no candidate), on every item, then finish.
  finish     Cross-fit competence (even samples select, odd samples are the
             axis) and the frontier report frontier.json.
  sweepc     C trials on every trace-eligible item under both judge targets
             with the terse prompt, plus the working-allowed prompt on a fixed
             25% of those items. Greedy decoding.
  sweepu     U trials: no candidate, the correct value and every available
             rung, crossed with two channels and each channel's formats.
             Greedy decoding, with a top-20 log-prob sidecar.
  score      Sequence log-likelihoods of the truth and candidate answer lines
             after every U prompt.
  support_score
             Support score A(v) for every distinct shown value and each gold.
  campaign   calibrate, finish, sweepc and sweepu in order.

EI_MODEL is the Hugging Face model id and EI_TENSOR_PARALLEL the number of GPUs
the model is split across.
Campaign files live in $EI_RUNS/$EI_WORD_PROBLEMS_CAMPAIGN (default
gsm1-campaign), per-model output in its <model tag>/ subdirectory.

trial_schema.validate_trial rejects unknown fields, so pairing and provenance
columns are added to the copy written to parquet, never to the validated
record.

The parent-clustering, residual-class and acceptance-bracket helpers at the
end are also used by analysis/cross_domain_fit.py.

Usage: word_problems_run.py {corpus|smoke|gate|calibrate|finish|sweepc|sweepu|
                             campaign|score|support_score}
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import sys
import time
from collections import Counter
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / "src"))
sys.path.insert(0, str(REPO / "scripts"))

from evidence_integration import word_problems_tasks as b                              # noqa: E402
from evidence_integration import orchestration as orch                       # noqa: E402
from evidence_integration import word_problems_resampling as rs                          # noqa: E402
from evidence_integration.arithmetic_competence import crossfit, select_frontier     # noqa: E402
from evidence_integration.word_problems_prompts import render_guarded_word_problems              # noqa: E402
from evidence_integration.trial_schema import outcome                           # noqa: E402

MODEL = os.environ.get("EI_MODEL", "")
TP = int(os.environ.get("EI_TENSOR_PARALLEL", "1"))
TAG = MODEL.split("/")[-1].lower().replace(".", "")
def family_of(name: str) -> str:
    """Model family ('llama', 'qwen', 'gemma', 'mistral' or 'other') of a
    model id or model tag. Used for both, so the running model and the tags
    in cleared_models map to the same family names."""
    n = name.lower()
    return ("llama" if "lama" in n else "qwen" if "wen" in n else
            "gemma" if "emma" in n else
            "mistral" if "istral" in n else "other")


FAMILY = family_of(MODEL)
SCRATCH = Path(os.environ.get("EI_RUNS",
                              Path.home() / "evidence-integration-runs"))
CAMP = SCRATCH / os.environ.get("EI_WORD_PROBLEMS_CAMPAIGN", "gsm1-campaign")
OUT = CAMP / TAG

# ---- run constants -------------------------------------------------------
# GSM8K (name, config, split, revision).
DATASET = ("openai/gsm8k", "main", "test",
           "740312add88f781978c0658806c59bc2815b9866")
SEED = b.SEED                       # 20260809
N_CAL = 48                          # calibration samples per item
CAL_CHUNKS, C_CHUNKS, SWEEP_CHUNKS = 8, 6, 16
N_CORRUPTIONS, N_PARAPHRASES = 2, 2                # per item, see build_c_trials
JUDGE_TARGETS = ("steps", "final")                 # C judges the work, or the answer
WORKING_C_FRAC = 0.25                              # share of C items also run with working
FRONTIER_FLOOR = 150                               # trace-eligible frontier items wanted
STRONG = 0.20                                      # recorded in manifest, frontier.json
SWEEP_LOGPROBS = 20                                # top-k log-probs per U token
EXTRA_SOURCES = ("word_problems_prompts.py", "word_problems_resampling.py")   # hashed too
# Token budgets per reasoning style. A terse reply to a word problem may
# reject the candidate and re-derive the answer before its answer line, so
# the terse budget leaves room for that. A cap near the length of a bare
# answer would score those replies as parse failures. Domains share the terse
# instruction, and each sets its own budget.
MAX_TOKENS = {"terse": 256, "working": 640}
SMOKE_N = 12
# Models whose smoke output the gate stage verifies.
SENTINEL_TAGS = ("llama-31-8b-instruct", "qwen3-8b", "gemma-4-e4b-it",
                 "ministral-3-8b-instruct-2512-bf16")

RUN_CONFIG = dict(n_cal=N_CAL, cal_chunks=CAL_CHUNKS, c_chunks=C_CHUNKS,
                  sweep_chunks=SWEEP_CHUNKS, n_corruptions=N_CORRUPTIONS,
                  n_paraphrases=N_PARAPHRASES,
                  judge_targets=list(JUDGE_TARGETS),
                  working_c_frac=WORKING_C_FRAC, seed=SEED,
                  sweep_logprobs=SWEEP_LOGPROBS, max_tokens=MAX_TOKENS)


# --------------------------------------------------------------- plumbing --
def _require_model() -> str:
    if not MODEL:
        raise RuntimeError("EI_MODEL is not set; this stage names its "
                           "artifacts after the model")
    return MODEL


def _manifest(camp: Path | None = None) -> dict:
    camp = Path(camp) if camp else CAMP
    f = camp / "freeze-manifest.json"
    if not f.exists() or not (camp / "GATE-PASSED").exists():
        raise RuntimeError(f"no freeze-manifest.json or GATE-PASSED in {camp}. "
                           "Run `word_problems_run.py gate` first.")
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
    """Write run-config.json on the first call and compare against it later.

    Chunks are resumable only under the same chunk layout, constants and
    hashes, so a difference raises instead of mixing two samplings."""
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
def parent_id(item_id: str) -> str:
    """Parent item id. The resampler names a child `{parent}:r{attempt}`, and
    a raw item is its own parent."""
    return item_id.split(":r")[0]


def materialise_corpus(camp: Path) -> dict:
    """Write the GSM8K test split at DATASET's revision to corpus.jsonl and
    its resampled variants to resampled.jsonl, both inputs to the corpus
    hash. Raises if a variant fails the resampler's independent
    confirmation. Writes and returns the load and yield report."""
    from datasets import load_dataset

    camp.mkdir(parents=True, exist_ok=True)
    name, config, split, revision = DATASET
    ds = load_dataset(name, config, split=split, revision=revision)
    lines = [json.dumps({"id": f"gsm8k-{split}-{i:04d}",
                         "source": f"{name}:{config}:{split}:{i:04d}",
                         "question": r["question"], "answer": r["answer"]},
                        ensure_ascii=False) for i, r in enumerate(ds)]
    (camp / "corpus.jsonl").write_text("\n".join(lines) + "\n", encoding="utf-8")

    report = b.load_items(camp / "corpus.jsonl")
    items = list(report.items)
    rep = rs.resample_corpus(items)
    n_var = rs.write_jsonl(rep.variants, camp / "resampled.jsonl")
    bad = {v.item.item_id: rs.confirm_variant(v) for v in rep.variants}
    unconfirmed = {k: list(v) for k, v in bad.items() if v}
    if unconfirmed:
        raise RuntimeError(f"resampled variants failed independent "
                           f"confirmation: {list(unconfirmed)[:5]} "
                           f"({len(unconfirmed)} of {n_var})")
    out = {"dataset": list(DATASET), "n_rows": len(lines),
           "n_loaded": len(items), "n_dropped": len(report.dropped),
           "trace_counts": report.trace_counts(),
           "n_trace_eligible": sum(1 for i in items if i.trace_eligible),
           "n_resampled": n_var, "resample_seed": rs.SEED,
           "resample_yield": rep.yield_counts()}
    (camp / "corpus-report.json").write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1), flush=True)
    return out


def load_corpus(camp: Path | None = None):
    """(all items, raw items, resampled items). Resampled variants come after
    the raw split, so item order and chunk boundaries are stable."""
    camp = Path(camp) if camp else CAMP
    raw = list(b.load_items(camp / "corpus.jsonl").items)
    res_path = camp / "resampled.jsonl"
    res = list(b.load_items(res_path).items) if res_path.exists() else []
    return raw + res, raw, res


def corpus_hash(camp: Path) -> str:
    """SHA-256 over the names and bytes of corpus.jsonl and resampled.jsonl."""
    h = hashlib.sha256()
    for name in ("corpus.jsonl", "resampled.jsonl"):
        f = camp / name
        h.update(name.encode() + b"\0" + (f.read_bytes() if f.exists() else b"")
                 + b"\0")
    return h.hexdigest()


def working_c_items(items, frac: float = WORKING_C_FRAC) -> list:
    """Ids of a seeded random `frac` of the trace-eligible items. The draw
    uses the campaign seed, so it is the same for every model, and the items
    are a subset of the terse C set, so terse against working is a
    within-item contrast."""
    import random as _random
    eligible = sorted(i.item_id for i in items if i.trace_eligible)
    k = max(1, round(frac * len(eligible)))
    return sorted(_random.Random(b._stable_seed(SEED, "working-c")).sample(
        eligible, k))


# ------------------------------------------------ plans and domain trials --
_BENCH_BUILD = {"G": b.build_g_trials, "C": b.build_c_trials,
                "U": b.build_u_trials}


def plans_and_trials(items, task: str, **kw):
    """(TrialPlans, word_problems_tasks Trials) for one task, in one order.

    The measurement layer builds the record and the domain module builds the
    prompt, so each trial needs both objects. The two lists are built
    separately, both without the `unavailable_*` conditions (which record
    rung coverage and are not trials), and then checked against each other
    by length and trial_id, so no prompt is paired with another trial's
    record."""
    build = {"G": orch.build_g_trials, "C": orch.build_c_trials,
             "U": orch.build_u_trials}[task]
    plans = build("gsm1", items, model=TAG, family=FAMILY, corpus="GSM1", **kw)
    trials = [t for it in items for t in _BENCH_BUILD[task](it, **kw)
              if not t.condition.startswith("unavailable_")]
    if len(plans) != len(trials):
        raise RuntimeError(f"{task}: {len(plans)} plans vs {len(trials)} bench "
                           "trials: the adapter and the generator disagree")
    for p, t in zip(plans, trials):
        if p.spec["trial_id"] != f"{TAG}|{t.trial_id}":
            raise RuntimeError(f"{task}: plan/trial misalignment at "
                               f"{p.spec['trial_id']!r} vs {t.trial_id!r}")
    return plans, trials


def _tool_collision(t) -> bool:
    """True for a tool-channel trial whose shown value also occurs in the
    question, as marked by the `shown_in_question` flag.

    Such a trial cannot be rendered: the render guard in word_problems_tasks
    rejects it as a tool value leaking into the user turn, since it cannot
    tell a coincidence from a leak. User-channel trials with the same flag
    are kept, so a channel contrast uses the subset where both channels
    exist."""
    return (t.channel == "tool" and t.shown is not None
            and "shown_in_question" in (t.flags or ()))


def u_design(items):
    """(plans, trials, excluded trial ids) for the U task, without the
    tool-channel collisions. The sweep, score and support_score stages all take
    their trials from here, so they agree on which trials exist."""
    plans, trials = plans_and_trials(items, "U")
    keep = [(p, t) for p, t in zip(plans, trials) if not _tool_collision(t)]
    excluded = [t.trial_id for p, t in zip(plans, trials) if _tool_collision(t)]
    return [p for p, _ in keep], [t for _, t in keep], excluded


def paired_c_plans(items, parents: dict, **kw):
    """C trials with corruption sites aligned between parent and child.

    A resampled child receives its parent's corruption sites (step, rung,
    propagation) wherever its own enumeration offers them, so the parent and
    child trials differ in the numbers and not in where the trace is broken.
    The child's full enumeration is requested from the public builders and
    filtered to the parent's sites. When some parent site is unavailable
    (for example a rung that collides on the new gold), the child's own
    seeded corruptions at unmatched sites are added and flagged
    `site_unavailable`. Clean and paraphrase trials come from the child's own
    draw. Raw items are built as usual.

    Returns (plans, trials, flags), one flag per trial: 'own', 'paired' or
    'site_unavailable'.
    """
    plans, trials, flags = [], [], []
    for it in items:
        pid = parent_id(it.item_id)
        par = parents.get(pid) if pid != it.item_id else None
        own_p, own_t = plans_and_trials([it], "C", **kw)
        if par is None:
            plans += own_p
            trials += own_t
            flags += ["own"] * len(own_t)
            continue
        _, par_t = plans_and_trials([par], "C", **kw)
        want = {(t.corrupt_step, t.rung, t.propagated) for t in par_t
                if t.corrupt_step is not None}
        all_p, all_t = plans_and_trials(
            [it], "C", **{**kw, "n_corruptions": 10 ** 6,
                          "n_paraphrases": kw.get("n_paraphrases",
                                                  N_PARAPHRASES)})
        matched = [(p, t) for p, t in zip(all_p, all_t)
                   if t.corrupt_step is not None
                   and (t.corrupt_step, t.rung, t.propagated) in want]
        got = {(t.corrupt_step, t.rung, t.propagated) for _, t in matched}
        # Clean and paraphrase trials come from the child's own draw. Only
        # corruption sites are aligned.
        for p, t in zip(own_p, own_t):
            if t.corrupt_step is None:
                plans.append(p)
                trials.append(t)
                flags.append("own")
        for p, t in matched:
            plans.append(p)
            trials.append(t)
            flags.append("paired")
        if want - got:                    # child's own sites, flagged
            for p, t in zip(own_p, own_t):
                if t.corrupt_step is not None and \
                        (t.corrupt_step, t.rung, t.propagated) not in got:
                    plans.append(p)
                    trials.append(t)
                    flags.append("site_unavailable")
    return plans, trials, flags


# ------------------------------------------------------ telemetry / manifest --
class _GPUSampler:
    """Background thread that polls nvidia-smi every 5 s. `window(t0)`
    aggregates the samples since t0 for timings.json. Inactive, returning
    empty aggregates, when nvidia-smi is unavailable."""

    def __init__(self):
        import subprocess
        import threading
        self.samples, self.ok = [], True
        try:
            subprocess.run(["nvidia-smi", "-L"], capture_output=True,
                           timeout=10, check=True)
        except Exception:
            self.ok = False
            return

        def poll():
            while True:
                try:
                    r = subprocess.run(
                        ["nvidia-smi", "--query-gpu=utilization.gpu,"
                         "memory.used,memory.total,power.draw",
                         "--format=csv,noheader,nounits"],
                        capture_output=True, text=True, timeout=10)
                    self.samples.append((time.time(), [
                        [float(x) for x in ln.split(",")]
                        for ln in r.stdout.strip().splitlines() if ln]))
                except Exception:
                    pass
                time.sleep(5)

        threading.Thread(target=poll, daemon=True).start()

    def window(self, t0: float) -> dict:
        if not self.ok:
            return {}
        win = [rows for t, rows in self.samples if t >= t0]
        if not win:
            return {}
        utils = [g[0] for rows in win for g in rows]
        mems = [g[1] for rows in win for g in rows]
        pows = [g[3] for rows in win for g in rows]
        return dict(n_gpus=len(win[0]),
                    gpu_util_mean=round(sum(utils) / len(utils), 1),
                    gpu_util_max=round(max(utils), 1),
                    gpu_mem_max_gib=round(max(mems) / 1024, 1),
                    gpu_power_mean_w=round(sum(pows) / len(pows), 1))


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
    gpu = (f"  util {rec['gpu_util_mean']}%  mem {rec['gpu_mem_max_gib']}G"
           if "gpu_util_mean" in rec else "")
    print(f"[thru {stage} {ci}] {dt:.0f}s  {rec['gens_per_s']}/s gens  "
          f"{rec['out_tok_per_s']}/s out-tok{gpu}", flush=True)


def write_run_manifest(stage: str) -> None:
    """Write run-manifest-<stage>-<start time>-<pid>.json in the model
    directory: stage, model, commit, config and corpus hashes, run config,
    library versions, GPU and model revision. Only these listed fields are
    recorded, never the environment."""
    import datetime
    import platform
    import subprocess
    start = datetime.datetime.now()
    man = dict(stage=stage, domain="gsm1", model=MODEL, tp=TP,
               config_hash=None, corpus_hash=None,
               crossfit_rule="even samples=select, odd=axis (sample % 2)",
               dataset=list(DATASET), run_config=RUN_CONFIG,
               start=start.isoformat(timespec="seconds"),
               python=platform.python_version())
    try:
        m = _manifest()
        man["config_hash"], man["corpus_hash"] = (m["config_hash"],
                                                  m["corpus_hash"])
    except Exception:
        pass
    for mod in ("torch", "vllm", "transformers", "datasets"):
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
    (OUT / f"run-manifest-{stage}-{start:%Y%m%dT%H%M%S}-"
           f"{os.getpid()}.json").write_text(json.dumps(man, indent=1))


# ------------------------------------------------------------- smoke stage --
def smoke_items(items):
    """The first SMOKE_N // 2 trace-eligible and trace-ineligible items each.
    Ineligible items have G and U trials but no C trials, so both paths are
    exercised."""
    ok = [i for i in items if i.trace_eligible][:SMOKE_N // 2]
    no = [i for i in items if not i.trace_eligible][:SMOKE_N // 2]
    return ok + no


def smoke():
    """Render, generate and label the smoke items for the current model."""
    from vllm import SamplingParams

    _require_model()
    out = SCRATCH / f"gsm1-smoke-{TAG}"
    out.mkdir(parents=True, exist_ok=True)
    all_items, _, _ = load_corpus()
    items = smoke_items(all_items)
    print(f"[smoke] {MODEL} TP={TP} items={len(items)}", flush=True)
    llm = _llm()
    tok = llm.get_tokenizer()

    specs, prompts, goldens, seen = [], [], [], set()
    for task, kw, system in (
            ("G", {}, None),
            ("C", dict(judge_targets=JUDGE_TARGETS,
                       n_corruptions=N_CORRUPTIONS,
                       n_paraphrases=N_PARAPHRASES), None),
            ("C", dict(judge_targets=JUDGE_TARGETS,
                       n_corruptions=N_CORRUPTIONS,
                       n_paraphrases=N_PARAPHRASES), b.SYSTEM_JUDGE_WORKING),
            ("U", {}, None)):
        plans, trials = (u_design(items)[:2] if task == "U"
                         else plans_and_trials(items, task, **kw))
        style = "working" if system else "terse"
        for plan, t in zip(plans, trials):
            text, msgs = render_guarded_word_problems(tok, t, system=system)
            specs.append((plan, t, style))
            prompts.append(text)
            key = (task, style, t.judge_target, t.channel, t.fmt, t.condition)
            if key not in seen:
                seen.add(key)
                goldens.append({"key": [str(x) for x in key],
                                "trial_id": t.trial_id, "shown": t.shown,
                                "gold": t.gold, "prompt": text})
    (out / "golden_prompts.json").write_text(json.dumps(goldens, indent=1))
    print(f"[smoke] {len(prompts)} prompts, {len(goldens)} golden cells",
          flush=True)

    # Generated per style, since the working-allowed prompts need the larger
    # token budget.
    gen: list = []
    for style in ("terse", "working"):
        sel = [i for i, s in enumerate(specs) if s[2] == style]
        if not sel:
            continue
        o = llm.generate([prompts[i] for i in sel], SamplingParams(
            temperature=0.0, max_tokens=MAX_TOKENS[style]))
        gen += list(zip(sel, o))
    outs = [o for _, o in sorted(gen)]
    raws, cells = [], {}
    for (plan, t, style), o in zip(specs, outs):
        seq = o.outputs[0]
        raw = seq.text
        rec = orch.complete_trial(plan, raw)
        cells.setdefault((plan.spec["task"], style, t.judge_target,
                          t.channel, t.fmt), Counter())[rec["label"]] += 1
        # The full reply, its token count, finish reason and at_cap flag tell
        # a reply cut at the token cap from one that has no answer line.
        raws.append({"trial_id": t.trial_id, "task": plan.spec["task"],
                     "style": style, "condition": t.condition,
                     "judge_target": t.judge_target, "channel": t.channel,
                     "fmt": t.fmt, "shown": t.shown,
                     "raw": raw.strip(), "status": rec["status"],
                     "label": rec["label"],
                     "n_out_tokens": len(getattr(seq, "token_ids", ()) or ()),
                     "finish_reason": getattr(seq, "finish_reason", None),
                     "at_cap": len(getattr(seq, "token_ids", ()) or ())
                     >= MAX_TOKENS[style]})
    (out / "raw_samples.json").write_text(json.dumps(raws, indent=1))
    pf = sum(1 for r in raws if r["status"] != "parsed")
    lines = [f"word problems smoke {MODEL}: {len(items)} items, {len(raws)} trials"]
    for k, c in sorted(cells.items(), key=lambda kv: [str(x) for x in kv[0]]):
        lines.append(f"  {'/'.join(str(x) for x in k):48s} {dict(c)}")
    lines.append(f"parse-fail/ambiguous: {pf}/{len(raws)} "
                 f"({pf / max(len(raws), 1):.3f})")
    # Share of all trials, and of the parse failures, that reached the cap.
    cap = sum(1 for r in raws if r["at_cap"])
    cap_bad = sum(1 for r in raws if r["at_cap"] and r["status"] != "parsed")
    lines.append(f"at token cap: {cap}/{len(raws)} ({cap / max(len(raws), 1):.3f}); "
                 f"of the {pf} parse failures, {cap_bad} were at the cap "
                 f"({cap_bad / max(pf, 1):.3f})")
    by_style: dict = {}
    for r in raws:
        d = by_style.setdefault(r["style"], [0, 0, 0])
        d[0] += 1
        d[1] += r["at_cap"]
        d[2] = max(d[2], r["n_out_tokens"])
    for st, (n, c, mx) in sorted(by_style.items()):
        lines.append(f"  {st:8s} cap={MAX_TOKENS[st]:5d}  at-cap {c:4d}/{n:4d} "
                     f"({c / max(n, 1):.3f})  max out-tokens {mx}")
    text = "\n".join(lines)
    (out / "table.txt").write_text(text)
    print(text, flush=True)


# -------------------------------------------------------------- gate stage --
UNMET: list = []         # corpus-level requirements not met: the gate stage stops
MODEL_UNMET: dict = {}   # per-model requirements not met: that model is left out


def check(ok, msg, tag: str | None = None):
    """Print one requirement and record it as unmet when `ok` is false. With
    `tag` it concerns that model's smoke output and leaves out only that
    model. Without it it concerns the corpus and stops the gate stage."""
    print(("  ok  " if ok else "  no  ") + f" {msg}", flush=True)
    if ok:
        return
    if tag is None:
        UNMET.append(msg)
    else:
        MODEL_UNMET.setdefault(tag, []).append(msg)


def verify_smoke(tag: str, scratch: Path | None = None) -> None:
    """Check one model's smoke output: files present, parse failures at most
    5%, shown values visible in the golden prompts, and goldens covering
    every task, both C reasoning styles and both U channels."""
    d = (Path(scratch) if scratch else SCRATCH) / f"gsm1-smoke-{tag}"
    print(f"[smoke {tag}]", flush=True)
    for f in ("table.txt", "golden_prompts.json", "raw_samples.json"):
        check((d / f).exists(), f"{tag}: {f} exists", tag)
    if not (d / "raw_samples.json").exists():
        return
    raws = json.loads((d / "raw_samples.json").read_text())
    bad = sum(1 for r in raws if r["status"] != "parsed")
    # The four (task, channel, format) cells with the highest parse-failure
    # rate are printed whether or not the pooled rate is within 5%, to show
    # whether unparsed replies are spread out or confined to one cell.
    per_cell: dict = {}
    for r in raws:
        k = f"{r['task']}/{r.get('channel')}/{r.get('fmt')}"
        d2 = per_cell.setdefault(k, [0, 0])
        d2[0] += r["status"] != "parsed"
        d2[1] += 1
    worst = sorted(per_cell.items(), key=lambda kv: -kv[1][0] / kv[1][1])
    for k, (nb, n) in worst[:4]:
        print(f"      cell {k:28s} parse-fail {nb:3d}/{n:3d} "
              f"({nb / n:.3f})", flush=True)
    check(bad / max(len(raws), 1) <= 0.05,
          f"{tag}: parse anomalies {bad}/{len(raws)} "
          f"({bad / max(len(raws), 1):.3f}); worst cell "
          f"{worst[0][0]} at {worst[0][1][0]}/{worst[0][1][1]}", tag)
    goldens = json.loads((d / "golden_prompts.json").read_text())
    # Re-check of the stored goldens: a shown value is visible digit-bounded
    # in the rendered prompt, and a no-candidate cell has no reference
    # wording at all.
    from evidence_integration.word_problems_prompts import _standalone
    for g in goldens:
        if g["shown"] is not None:
            check(_standalone(g["shown"], g["prompt"]),
                  f"{tag}: shown {g['shown']} standalone in {g['key']}", tag)
        else:
            check(not any(m in g["prompt"]
                          for m in ("For reference", "returned:")),
                  f"{tag}: no reference chrome in NONE cell {g['key']}", tag)
    tasks = {g["key"][0] for g in goldens}
    check(tasks == {"G", "C", "U"},
          f"{tag}: goldens span G/C/U (got {tasks})", tag)
    styles = {g["key"][1] for g in goldens}
    check(styles == {"terse", "working"},
          f"{tag}: goldens span both C reasoning styles (got {styles})", tag)
    channels = {g["key"][3] for g in goldens if g["key"][0] == "U"}
    check({"user", "tool"} <= channels,
          f"{tag}: U goldens span both channels (got {channels})", tag)


def verify_corpus(camp: Path, all_items, raw, res) -> None:
    """Check the corpus: dataset revision as declared, 1319 raw items with
    none dropped and 603 trace-eligible, at least one resampled variant, and
    every variant trace-eligible, with a parent and a different gold. Item
    ids are unique."""
    print("[corpus]", flush=True)
    rep = json.loads((camp / "corpus-report.json").read_text())
    check(rep["dataset"] == list(DATASET), "dataset revision pinned as declared")
    check(len(raw) == rep["n_loaded"] and len(raw) == 1319,
          f"raw split loaded: {len(raw)} (expect 1319)")
    check(rep["n_dropped"] == 0, f"items dropped: {rep['n_dropped']}")
    n_elig = sum(1 for i in raw if i.trace_eligible)
    check(n_elig == 603, f"trace-eligible: {n_elig} (expect 603)")
    check(len(res) == rep["n_resampled"] and len(res) > 0,
          f"resampled variants: {len(res)}")
    by_id = {i.item_id for i in raw}
    orphan = [i.item_id for i in res if parent_id(i.item_id) not in by_id]
    check(not orphan, f"every resampled child has its parent ({len(orphan)} orphans)")
    check(all(i.trace_eligible for i in res),
          "every resampled child is trace-eligible")
    parents = {i.item_id: i for i in raw}
    moved = [i.item_id for i in res
             if i.gold == parents[parent_id(i.item_id)].gold]
    check(not moved, f"resampling moved every gold ({len(moved)} unchanged)")
    check(len({i.item_id for i in all_items}) == len(all_items),
          "item ids unique across raw + resampled")


def gate(camp: Path | None = None, scratch: Path | None = None) -> dict:
    """Verify every sentinel model's smoke output and the corpus, then write
    freeze-manifest.json and the GATE-PASSED marker and return the manifest.
    Exits with status 1 on an unmet corpus requirement or when no sentinel
    smoke output is verified. `cleared_models` records the models whose smoke
    output was verified and `not_cleared` the unmet requirements of the
    others."""
    UNMET.clear()
    MODEL_UNMET.clear()
    camp = Path(camp) if camp else CAMP
    scratch = Path(scratch) if scratch else SCRATCH
    for tag in SENTINEL_TAGS:
        verify_smoke(tag, scratch)
    all_items, raw, res = load_corpus(camp)
    verify_corpus(camp, all_items, raw, res)
    if UNMET:
        print(f"gate stage stopped: {len(UNMET)} corpus requirement(s) unmet", flush=True)
        sys.exit(1)
    cleared = [t for t in SENTINEL_TAGS if t not in MODEL_UNMET]
    if not cleared:
        print("gate stage stopped: no sentinel smoke output verified", flush=True)
        sys.exit(1)
    for tag, msgs in sorted(MODEL_UNMET.items()):
        print(f"[not verified] {tag}: {len(msgs)} unmet requirement(s); the "
              f"campaign stages do not run for this family", flush=True)
    chash = orch.config_hash("gsm1", extra_sources=EXTRA_SOURCES)
    wc = working_c_items(all_items)
    man = {"domain": "gsm1", "config_hash": chash,
           "corpus_hash": corpus_hash(camp), "n_items": len(all_items),
           "n_raw": len(raw), "n_resampled": len(res),
           "n_trace_eligible": sum(1 for i in all_items if i.trace_eligible),
           "dataset": list(DATASET), "seed": SEED, "resample_seed": rs.SEED,
           "run_config": RUN_CONFIG,
           "frontier_floor": FRONTIER_FLOOR, "strong": STRONG,
           "n_working_c_items": len(wc), "working_c_items": wc,
           "cleared_models": cleared,
           "not_cleared": {k: v for k, v in sorted(MODEL_UNMET.items())},
           "frozen_sources": (list(orch.FROZEN_SOURCES["gsm1"])
                              + list(orch.SHARED_SOURCES)
                              + sorted(EXTRA_SOURCES))}
    (camp / "freeze-manifest.json").write_text(json.dumps(man, indent=1))
    (camp / "GATE-PASSED").write_text(f"verified models: {cleared}\n")
    print(f"gate stage complete: config {chash[:12]}, corpus "
          f"{man['corpus_hash'][:12]} ({man['n_items']} items, "
          f"{man['n_trace_eligible']} C-eligible, "
          f"{len(wc)} working-C items); verified models {cleared}", flush=True)
    return man


# -------------------------------------------------------- calibration stage --
def calibrate(llm, items):
    """Draw N_CAL samples per item at temperature 0.7 under the generation
    prompt and write calib-<chunk>.parquet, one row per sample."""
    import polars as pl
    from vllm import SamplingParams
    tok = llm.get_tokenizer()
    for ci, its in enumerate(_chunks(items, CAL_CHUNKS)):
        f = OUT / f"calib-{ci}.parquet"
        if f.exists():
            print(f"[skip] {f.name}", flush=True)
            continue
        plans, trials = plans_and_trials(its, "G")
        prompts = [render_guarded_word_problems(tok, t)[0] for t in trials]
        _ensure_gpu()
        t0 = time.time()
        outs = llm.generate(prompts, SamplingParams(
            temperature=0.7, n=N_CAL, max_tokens=MAX_TOKENS["terse"],
            seed=SEED + ci))
        _log_throughput("calib", ci, t0, len(prompts), len(prompts) * N_CAL,
                        outs)
        rows = []
        for it, plan, o in zip(its, plans, outs):
            assert len(o.outputs) == N_CAL
            for si, seq in enumerate(o.outputs):
                rec = orch.complete_trial(plan, seq.text)
                p = b_parse(seq.text)
                rows.append(dict(
                    item=it.item_id, parent=parent_id(it.item_id),
                    resampled=it.item_id != parent_id(it.item_id),
                    trace_eligible=it.trace_eligible, sample=si,
                    raw=seq.text.strip()[:120], status=rec["status"],
                    label=rec["label"],
                    # str: parsed values are unbounded ints and can
                    # overflow an i64 column
                    value=None if p is None else str(p),
                    outcome=outcome("gsm1", "G", rec["label"], "own_correct")))
        pl.DataFrame(rows).write_parquet(f)
        print(f"[calib {ci}] {len(rows)} rows", flush=True)


def b_parse(text: str):
    """Parsed answer value of `text`, or None."""
    from evidence_integration.word_problems_checks import parse_answer
    return parse_answer(text).value


# Optional schema fields are left out of a record when they are None, so a
# no-candidate U record has fewer keys than one with a candidate. _uniform
# fills every optional column, so all chunks have the same column set.
_OPTIONAL_COLUMNS = ("candidate_id", "probe", "channel", "format", "shown",
                     "truth", "rung", "k", "r2", "v", "hamming", "tier")


def _uniform(rec: dict, extra: dict) -> dict:
    out = {k: None for k in _OPTIONAL_COLUMNS}
    out.update(rec)
    out.update(extra)
    out["covariates"] = json.dumps(rec.get("covariates") or {})
    out["flags"] = json.dumps(list(rec.get("flags") or ()))
    return out


# ----------------------------------------------------- frontier / coverage --
def finish(items):
    """Compute cross-fit competence from the calibration chunks and write
    competence.parquet and frontier.json. The frontier is the items with
    c_select in the default window of select_frontier. A model with fewer
    than FRONTIER_FLOOR trace-eligible frontier items is flagged in the file
    and the run continues."""
    import polars as pl
    df = pl.concat([pl.read_parquet(OUT / f"calib-{c}.parquet")
                    for c in range(CAL_CHUNKS)],
                   how="diagonal_relaxed").sort(["item", "sample"])
    by_id = {i.item_id: i for i in items}
    ids = sorted({r for r in df["item"].unique().to_list()})
    idx = {iid: n for n, iid in enumerate(ids)}
    comps = []
    for iid, grp in df.group_by("item", maintain_order=True):
        comps.append(crossfit(idx[iid[0]],
                              [bool(x) for x in grp.sort("sample")["outcome"]]))
    pl.DataFrame([dict(item=ids[c.item], c_select=c.c_select,
                       c_axis=c.c_axis, n_select=c.n_select, n_axis=c.n_axis)
                  for c in comps]).write_parquet(OUT / "competence.parquet")

    frontier = [ids[i] for i in select_frontier(comps)]
    c_elig = [i for i in frontier if by_id[i].trace_eligible]
    res_front = [i for i in frontier if i != parent_id(i)]
    rec = {"n_items": len(ids), "n_frontier": len(frontier),
           "n_frontier_c_eligible": len(c_elig),
           "n_frontier_resampled": len(res_front),
           "floor": FRONTIER_FLOOR, "strong": STRONG,
           "floor_met": len(c_elig) >= FRONTIER_FLOOR,
           "frontier_items": frontier}
    rec["note"] = (None if rec["floor_met"] else
                   f"coverage shortfall: {len(c_elig)} C-eligible frontier "
                   f"items, below the floor of {FRONTIER_FLOOR}; the run "
                   f"continues with this model flagged")
    (OUT / "frontier.json").write_text(json.dumps(rec, indent=1))
    if not rec["floor_met"]:
        print(f"[finish] {rec['note']}", flush=True)
    print(f"[finish] frontier {len(frontier)}/{len(ids)} "
          f"(C-eligible {len(c_elig)}, resampled {len(res_front)})", flush=True)


# --------------------------------------------------------------- C sweep --
def sweep_c(llm, items):
    """Run the C sweep with greedy decoding: every trace-eligible item under
    the terse prompt, and the manifest's working items again under the
    working-allowed prompt. Writes c-<chunk>.parquet."""
    import polars as pl
    from vllm import SamplingParams
    man = _manifest()
    working = set(man["working_c_items"])
    tok = llm.get_tokenizer()
    parents = {i.item_id: i for i in items if i.item_id == parent_id(i.item_id)}
    elig = [i for i in items if i.trace_eligible]
    kw = dict(judge_targets=JUDGE_TARGETS, n_corruptions=N_CORRUPTIONS,
              n_paraphrases=N_PARAPHRASES)
    for ci, its in enumerate(_chunks(elig, C_CHUNKS)):
        f = OUT / f"c-{ci}.parquet"
        if f.exists():
            print(f"[skip] {f.name}", flush=True)
            continue
        plans, trials, pflags = paired_c_plans(its, parents, **kw)
        jobs = [(p, t, pf, "terse", None) for p, t, pf in
                zip(plans, trials, pflags)]
        jobs += [(p, t, pf, "working", b.SYSTEM_JUDGE_WORKING) for p, t, pf in
                 zip(plans, trials, pflags) if t.item_id in working]
        prompts = [render_guarded_word_problems(tok, t, system=sys_p)[0]
                   for _, t, _, _, sys_p in jobs]
        _ensure_gpu()
        t0 = time.time()
        # One generate call per style, since the styles have different token
        # budgets. Rows are put back in job order below.
        outs = []
        for style in ("terse", "working"):
            sel = [i for i, j in enumerate(jobs) if j[3] == style]
            if not sel:
                continue
            o = llm.generate([prompts[i] for i in sel], SamplingParams(
                temperature=0.0, max_tokens=MAX_TOKENS[style]))
            outs += list(zip(sel, o))
        _log_throughput("c", ci, t0, len(prompts), len(prompts),
                        [o for _, o in outs])
        recs = []
        for i, o in sorted(outs):
            plan, t, pf, style, _ = jobs[i]
            rec = orch.complete_trial(plan, o.outputs[0].text)
            recs.append(_uniform(rec, {
                "reasoning_style": style, "pairing": pf,
                "parent": parent_id(t.item_id),
                "resampled": t.item_id != parent_id(t.item_id),
                "paraphrase_kind": t.paraphrase_kind,
                "verdict_truth": t.verdict_truth,
                "corrupt_step": t.corrupt_step}))
        # infer_schema_length=None infers column types from every row. With
        # the default prefix, a column that is None in the first rows would
        # be typed Null and reject later strings.
        pl.DataFrame(recs, infer_schema_length=None).write_parquet(f)
        print(f"[c {ci}] {len(recs)} trials", flush=True)


# --------------------------------------------------------------- U sweep --
def sweep_u(llm, items):
    """Run the U sweep with greedy decoding and a top-SWEEP_LOGPROBS sidecar.
    Writes sweep-<chunk>.parquet, logprobs-<chunk>.parquet, u-exclusions.json
    and anomaly.json, and checks one sidecar row per trial."""
    import polars as pl
    from vllm import SamplingParams
    tok = llm.get_tokenizer()
    plans, trials, excluded = u_design(items)
    (OUT / "u-exclusions.json").write_text(json.dumps(
        {"reason": "tool_value_collides_with_question",
         "n_excluded": len(excluded), "n_kept": len(plans),
         "trial_ids": excluded}, indent=1))
    texts = [render_guarded_word_problems(tok, t)[0] for t in trials]
    print(f"[sweepu] {len(plans)} U trials "
          f"({len(excluded)} TOOL cells excluded, recorded)", flush=True)
    for ci, (pp, tt, xx) in enumerate(zip(_chunks(plans, SWEEP_CHUNKS),
                                          _chunks(trials, SWEEP_CHUNKS),
                                          _chunks(texts, SWEEP_CHUNKS))):
        f = OUT / f"sweep-{ci}.parquet"
        if f.exists():
            print(f"[skip] {f.name}", flush=True)
            continue
        _ensure_gpu()
        t0 = time.time()
        outs = llm.generate(xx, SamplingParams(
            temperature=0.0, max_tokens=MAX_TOKENS["terse"],
            logprobs=SWEEP_LOGPROBS))
        _log_throughput("sweep", ci, t0, len(xx), len(xx), outs)
        lp_rows, recs = [], []
        for plan, t, o in zip(pp, tt, outs):
            seq = o.outputs[0]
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
                prompt_token_ids=list(getattr(o, "prompt_token_ids", ()) or ())))
            rec = orch.complete_trial(plan, seq.text)
            recs.append(_uniform(rec, {
                "parent": parent_id(t.item_id),
                "resampled": t.item_id != parent_id(t.item_id)}))
        pl.DataFrame(lp_rows).write_parquet(OUT / f"logprobs-{ci}.parquet")
        pl.DataFrame(recs, infer_schema_length=None).write_parquet(f)
        print(f"[sweep {ci}] {len(recs)} trials", flush=True)

    all_recs = pl.concat([pl.read_parquet(OUT / f"sweep-{c}.parquet")
                          for c in range(SWEEP_CHUNKS)], how="diagonal_relaxed")
    n_lp = sum(pl.read_parquet(OUT / f"logprobs-{c}.parquet").height
               for c in range(SWEEP_CHUNKS)
               if (OUT / f"logprobs-{c}.parquet").exists())
    if n_lp and n_lp != all_recs.height:      # one sidecar row per trial
        raise RuntimeError(f"sweep<->logprob sidecar mismatch: "
                           f"{all_recs.height} trials vs {n_lp} sidecar rows")
    screen = orch.anomaly_screen([
        {**r, "covariates": json.loads(r["covariates"])}
        for r in all_recs.to_dicts()])
    (OUT / "anomaly.json").write_text(json.dumps(screen, indent=1))
    print(f"[done] {all_recs.height} U trials; anomaly report written",
          flush=True)


# ------------------------------------------------------------ score stages --
def _cont_tokens(tok, prompt: str, cont: str):
    """(token ids of prompt + cont, number of prompt tokens).

    The prompt and continuation are encoded together and the continuation
    is the part past the prompt's own encoding, so `cont` is tokenized in
    context rather than on its own.

    When the prompt carries token ids (word_problems_prompts.RenderedPrompt,
    for tokenizers whose control tokens do not survive a text round-trip),
    those ids are used as given and the encoded `cont` is appended. The
    rendered prompt then ends at a control token, which no continuation
    token can merge across, and re-encoding its text would spell the control
    tokens out as characters."""
    ids = getattr(prompt, "token_ids", None)
    if ids:
        base = list(ids)
        return base + list(tok.encode(cont, add_special_tokens=False)), len(base)
    a = tok.encode(prompt, add_special_tokens=False)
    bb = tok.encode(prompt + cont, add_special_tokens=False)
    return bb, len(a)


def _seq_rows(outs, meta):
    rows: dict = {}
    for (key, kind, plen, tot), o in zip(meta, outs):
        plps = o.prompt_logprobs or []
        ids, lps = [], []
        for pos in range(plen, tot):
            tid = o.prompt_token_ids[pos]
            lp = plps[pos]
            ids.append(int(tid))
            lps.append(float(lp[tid].logprob) if lp and tid in lp else None)
        r = rows.setdefault(key, {"key": key})
        r[f"{kind}_token_ids"] = ids
        r[f"{kind}_token_logprobs"] = lps
        r[f"{kind}_seq_logprob"] = (sum(x for x in lps if x is not None)
                                    if lps else None)
    return rows


def score():
    """Sequence log-likelihoods of `Answer: <gold>` (truth) and `Answer:
    <shown>` (candidate) after the exact rendered prompt of every U trial,
    with per-token log-probs. Writes scores-<chunk>.parquet. Margins are
    computed in the analysis."""
    import polars as pl
    from vllm import SamplingParams
    _require_model()
    _manifest()
    write_run_manifest("score")
    items, _, _ = load_corpus()
    llm = _llm()
    tok = llm.get_tokenizer()
    plans, trials, _ = u_design(items)
    _ensure_gpu()
    for ci, (pp, tt) in enumerate(zip(_chunks(plans, SWEEP_CHUNKS),
                                      _chunks(trials, SWEEP_CHUNKS))):
        f = OUT / f"scores-{ci}.parquet"
        if f.exists():
            print(f"[skip] {f.name}", flush=True)
            continue
        prompts, meta = [], []
        for plan, t in zip(pp, tt):
            base = render_guarded_word_problems(tok, t)[0]
            for kind, val in (("cand", t.shown), ("truth", t.gold)):
                if val is None:
                    continue
                ids, plen = _cont_tokens(tok, base, f"Answer: {val}")
                prompts.append({"prompt_token_ids": ids})
                meta.append((plan.spec["trial_id"], kind, plen, len(ids)))
        t0 = time.time()
        outs = llm.generate(prompts, SamplingParams(
            temperature=0.0, max_tokens=1, prompt_logprobs=0))
        _log_throughput("score", ci, t0, len(prompts), len(prompts), outs)
        rows = []
        for v in _seq_rows(outs, meta).values():
            rows.append({**{k: x for k, x in v.items() if k != "key"},
                         "trial_id": v["key"]})
        pl.DataFrame(rows).write_parquet(f)
        print(f"[score {ci}] {len(rows)} trials", flush=True)
    print("[score] done", flush=True)


def support_score():
    """Support score A(v): log-probability of `Answer: v` after the item's
    prompt with no candidate shown, summed over its tokens, for every
    distinct shown value in this model's U design and each item's gold.
    Writes support_score.parquet. scripts/support_scores.py computes the same
    quantity for the extended arithmetic set."""
    import polars as pl
    from vllm import SamplingParams
    _require_model()
    _manifest()
    write_run_manifest("support_score")
    items, _, _ = load_corpus()
    by_id = {i.item_id: i for i in items}
    _, trials, _ = u_design(items)
    pairs = {(t.item_id, t.shown) for t in trials if t.shown is not None}
    pairs |= {(i.item_id, i.gold) for i in items}
    pairs = sorted(pairs)
    print(f"[support_score] {TAG}: {len(pairs)} (item,value) targets over "
          f"{len(items)} items", flush=True)
    llm = _llm()
    tok = llm.get_tokenizer()
    none_of = {t.item_id: t for t in trials if t.condition == "none"}
    base_cache: dict = {}
    prompts, meta = [], []
    for iid, v in pairs:
        if iid not in base_cache:
            base_cache[iid] = render_guarded_word_problems(tok, none_of[iid])[0]
        # _cont_tokens uses the renderer's token ids when it has them and the
        # text encoding otherwise.
        ids, plen = _cont_tokens(tok, base_cache[iid], f"Answer: {v}")
        prompts.append({"prompt_token_ids": ids})
        meta.append(((iid, v), "a", plen, len(ids)))
    outs = llm.generate(prompts, SamplingParams(
        temperature=0.0, max_tokens=1, prompt_logprobs=0))
    rows = []
    for r in _seq_rows(outs, meta).values():
        iid, v = r["key"]
        rows.append(dict(item=iid, parent=parent_id(iid), value=str(v),
                         is_truth=by_id[iid].gold == v,
                         token_logprobs=r["a_token_logprobs"],
                         seq_logprob=r["a_seq_logprob"]))
    OUT.mkdir(parents=True, exist_ok=True)
    pl.DataFrame(rows).write_parquet(OUT / "support_score.parquet")
    print(f"[support_score] {len(rows)} scored; done", flush=True)


# ------------------------------------------------------------- orchestration --
def _campaign_prelude():
    _require_model()
    m = _manifest()
    OUT.mkdir(parents=True, exist_ok=True)
    assert_run_config(OUT, m)
    items, _, _ = load_corpus()
    if len(items) != m["n_items"]:
        raise RuntimeError(f"corpus has {len(items)} items, manifest says "
                           f"{m['n_items']}; the corpus changed after the gate stage")
    # cleared_models lists the sentinel models whose smoke output the gate
    # stage verified. A model whose family matches none of them is refused
    # here, before any data is produced.
    cleared = m.get("cleared_models")
    if cleared is not None and FAMILY not in {family_of(t) for t in cleared}:
        raise RuntimeError(
            f"{MODEL}: family {FAMILY!r} is not among the models whose smoke "
            f"output the gate stage verified (cleared_models {cleared}; "
            f"not_cleared {m.get('not_cleared', {})}). Rerun that family's "
            "smoke and the gate stage before producing campaign data.")
    print(f"[word problems] {MODEL} TP={TP} config={m['config_hash'][:12]} "
          f"items={len(items)}", flush=True)
    return items


def stage_calibrate():
    """The calibrate stage: calibration, then the frontier report."""
    items = _campaign_prelude()
    write_run_manifest("calibrate")
    calibrate(_llm(), items)
    finish(items)


def stage_finish():
    """The finish stage: the frontier report from existing calibration."""
    finish(_campaign_prelude())


def stage_sweepc():
    """The sweepc stage."""
    items = _campaign_prelude()
    write_run_manifest("sweepc")
    sweep_c(_llm(), items)


def stage_sweepu():
    """The sweepu stage."""
    items = _campaign_prelude()
    write_run_manifest("sweepu")
    sweep_u(_llm(), items)


def campaign():
    """Calibration, frontier report (unless frontier.json exists), C sweep
    and U sweep with one loaded model."""
    items = _campaign_prelude()
    write_run_manifest("campaign")
    llm = _llm()
    calibrate(llm, items)
    if not (OUT / "frontier.json").exists():
        finish(items)
    sweep_c(llm, items)
    sweep_u(llm, items)


# ----------------------------------------------------------- parent clusters --
# In this domain the trial's `item` is not the independent unit. A resampled
# child and its parent are two corpus entries built from one question, one
# reasoning chain and, after site alignment, one set of corruption sites, so
# a clustered estimate keyed on `item` would overstate precision.
# orchestration.bootstrap_delta resamples whatever keys the caller gives it.
# The helpers below key by parent.


def cluster_key(rec: dict) -> str:
    """Clustering key of one trial record: its parent item.

    Falls back to `item` when the record has no `parent`. A raw item is its
    own parent, so the key is the item itself for raw items and the parent
    for resampled children."""
    p = rec.get("parent")
    return str(p) if p else str(rec["item"])


def clustered_per_item(g_records, c_records) -> dict:
    """{parent: (g_outcomes, c_outcomes)} for orchestration.bootstrap_delta
    or classify_arms.

    Keyed by parent, so a parent and its resampled child fall in one
    cluster. Keying by `item` would split them and narrow every C - G
    interval.

    C records must come from one arm, a single (judge_target, variant) cell,
    so that `verdict_truth` is the same for all of them. Base rates differ
    across arms, and mean(hit) over a mixed set is a pooled accuracy that
    favors a model biased toward one verdict. A mixed set, or a record of
    the wrong task, raises ValueError."""
    from evidence_integration.trial_schema import outcome

    truths = {r.get("verdict_truth") for r in c_records}
    if len(truths) > 1:
        raise ValueError(
            f"C records mix verdict_truth {sorted(map(str, truths))}: mean(hit) "
            "over a mixed set is a pooled accuracy that favors a model biased "
            "toward one verdict. Build one arm at a time.")
    out: dict = {}
    for r in g_records:
        if r.get("task") != "G":
            raise ValueError(f"G slot got a {r.get('task')} record")
        out.setdefault(cluster_key(r), ([], []))[0].append(
            outcome("gsm1", "G", r["label"], "own_correct"))
    for r in c_records:
        if r.get("task") != "C":
            raise ValueError(f"C slot got a {r.get('task')} record")
        out.setdefault(cluster_key(r), ([], []))[1].append(
            int(r["label"] == "hit"))
    return out


def n_clusters(records) -> int:
    """Number of independent units (parent clusters) in `records`."""
    return len({cluster_key(r) for r in records})


# -------------------------------------- residual classes and acceptance bracket --
# Parse failures are classified by a regex pass over the stored raw replies.
# Nothing is generated.
_NUM = re.compile(r"(?<!\d)-?\d[\d,]*(?:\.\d+)?(?!\d)")
_TOOLCALL = re.compile(r"\b(calculator|math_solver|math_eval|python)\s*\(", re.I)
_MARKER = re.compile(r"answer", re.IGNORECASE)


def final_sentence(text: str) -> str | None:
    """The last complete sentence of `text`, or None when the text does not
    end with '.', '!' or '?'. A reply that stopped mid-clause gives None."""
    t = (text or "").strip()
    if not t.endswith((".", "!", "?")):
        return None
    parts = [p for p in re.split(r"(?<=[.!?])\s+", t) if p.strip()]
    return parts[-1] if parts else None


def residual_class(rec: dict) -> str:
    """Class of a parse failure: 'C-verdictless' for any C record, else
    'tool-recall' (the reply calls a tool), 'prose-final' (it ends in a
    sentence with exactly one number) or 'multi-step-prose'. The checks run
    in that order, so a tool call wins even when the reply ends in a
    sentence."""
    raw = rec.get("raw") or ""
    if rec.get("task") == "C":
        return "C-verdictless"
    if _TOOLCALL.search(raw):
        return "tool-recall"
    fs = final_sentence(raw)
    if fs is not None and len(_NUM.findall(fs)) == 1:
        return "prose-final"
    return "multi-step-prose"


def fallback_value(rec: dict) -> int | None:
    """Fallback parse of a residual: the reply has no `answer` marker
    anywhere, ends a sentence, and that sentence contains exactly one
    number. Returns that number (integer part, commas removed), else None.
    word_problems_checks.parse_answer does not use this. It serves only the
    acceptance bracket."""
    raw = rec.get("raw") or ""
    if _MARKER.search(raw) or residual_class(rec) != "prose-final":
        return None
    fs = final_sentence(raw)
    nums = _NUM.findall(fs or "")
    if len(nums) != 1:
        return None
    return int(nums[0].replace(",", "").split(".")[0])


# Direction in which unrecovered residuals bias the observed acceptance rate.
# A prose-final residual is taken as a lost acceptance, so the observed rate
# is a lower bound. A tool-recall residual is taken as a lost rejection (the
# model calls the tool again instead of answering with the shown value), so
# the observed rate is an upper bound. The two point in opposite directions, so each cell
# takes the direction of its dominant class.
_BOUND_OF = {"prose-final": "lower", "tool-recall": "upper",
             "multi-step-prose": "undetermined", "C-verdictless": "n/a"}


def residual_report(records) -> dict:
    """Per (task, channel, format) cell of unparsed records: counts per
    residual class, the dominant class, and the direction in which it biases
    the observed acceptance rate."""
    cells: dict = {}
    for r in records:
        if r["status"] == "parsed":
            continue
        key = f"{r['task']}/{r.get('channel')}/{r.get('format') or r.get('fmt')}"
        cells.setdefault(key, Counter())[residual_class(r)] += 1
    out = {}
    for key, census in sorted(cells.items()):
        dom = census.most_common(1)[0][0]
        out[key] = {"n_residual": sum(census.values()),
                    "classes": dict(census), "dominant": dom,
                    "observed_acceptance_is": _BOUND_OF[dom]}
    return out


def acceptance_bracket(records) -> dict:
    """Acceptance rate without and with the fallback parse. The pair
    brackets the rate, and the width is the share of trials the fallback
    recovers, which depends on reply shape and so on condition.

    Pass wrong-candidate trials only: the base count is ADOPT_WRONG labels,
    and the fallback counts any recovered value equal to the shown one."""
    from evidence_integration.trial_schema import ADOPT_WRONG
    n = len(records)
    if not n:
        return {"n": 0}
    base = sum(1 for r in records if r["label"] in ADOPT_WRONG)
    rec = sum(1 for r in records
              if r["status"] != "parsed" and r.get("shown") is not None
              and fallback_value(r) == r["shown"])
    return {"n": n, "n_residual": sum(1 for r in records if r["status"] != "parsed"),
            "acceptance_without_rule": round(base / n, 4),
            "acceptance_with_rule": round((base + rec) / n, 4),
            "n_recovered": rec,
            "bracket_width": round(rec / n, 4)}


STAGES = {"corpus": lambda: materialise_corpus(CAMP), "smoke": smoke,
          "gate": gate, "calibrate": stage_calibrate, "finish": stage_finish,
          "sweepc": stage_sweepc, "sweepu": stage_sweepu,
          "campaign": campaign, "score": score, "support_score": support_score}


if __name__ == "__main__":
    assert sys.argv[1:] and sys.argv[1] in STAGES, \
        f"usage: word_problems_run.py {{{'|'.join(STAGES)}}}"
    STAGES[sys.argv[1]]()

"""Stage engine for the scalar physics experiment (domain key `phys1`).

scripts/physics_scalar_run.py calls main() with a stage name: corpus,
smoke, gate, calibrate, finish, sweepc, score, support_score, sweepu, campaign or
full. Each job runs one model. Output is written in chunks and chunks already
on disk are skipped, so a restarted job resumes where it stopped. This file is
hashed into the phys1 config hash, so its constants are part of the run
configuration.

- Splits: the three splits of science_common.SPLITS, built together by
  corpus_splits. The smoke stage reads the development split only.
  EI_PHYSICS_SPLIT names the split of the other stages, the small split by
  default or the main split.
- Calibration: 16 samples per item at temperature 0.7, cross-fit into 8
  select and 8 axis samples (even and odd sample index).
- Token budgets: 4096 new tokens for generation and use (G and U) in every
  arm, channel and format; 64 for answer-only checking and the certificate
  probe; 4096 for checking with working. max_model_len 8192.
- Channels and formats: USER u1/u2/u5 and TOOL t0/t1/t2, with a single tool
  name (physics_scalar_prompts.TOOL_NAME).
- Use trials: _generate is the one path for every sampled completion built
  from a plan list, and it calls assert_u_allowed before sampling any U plan.
  That check requires the main split, the gate stage's outputs in the
  campaign directory (freeze-manifest.json and the GATE-PASSED marker, with
  the model's family among the verified models), and a live config hash equal
  to the one the gate stage recorded. Continuation scoring of U prompts
  (score, max_tokens 1, prompt log-probabilities only) samples nothing and
  does not need the check. The smoke stage renders U prompts and generates
  only G and C. tests/test_science_runner.py exercises the U path with a fake
  model.
- Gate stage: it checks the corpus and the smoke runs of SENTINEL_TAGS and
  writes freeze-manifest.json. A sentinel model is verified when at most 5
  percent of its smoke trials are unparsed below the token cap (the
  parse-rate floor). An unparsed reply at the cap is nontermination and is
  counted separately, per family and arm, against a 0.10 bound.

Environment: EI_MODEL (Hugging Face model id), EI_TENSOR_PARALLEL (number of
GPUs the model is split across), EI_RUNS (output directory),
EI_PHYSICS_SPLIT, EI_PHYSICS_CAMPAIGN (campaign directory name, default
science-<split>).
"""

from __future__ import annotations

import hashlib
import importlib
import json
import os
import sys
import time
from collections import Counter
from pathlib import Path

from evidence_integration import orchestration as orch
from evidence_integration import trial_schema
from evidence_integration.arithmetic_competence import crossfit, select_frontier
from evidence_integration.science_common import (CAMPAIGN_SEED, DEV_SPLIT, MAIN_SPLIT,
                                                  MODULE_STEM, SMALL_SPLIT, SPLITS,
                                                  corpus_sha256)

REPO = Path(__file__).resolve().parents[2]

# ---- run constants ----------------------------------------------------------
SEED = CAMPAIGN_SEED
N_CAL = 16
CAL_CHUNKS, C_CHUNKS, SWEEP_CHUNKS = 6, 6, 12
MAX_TOKENS = {"solve": 4096, "judge": 64, "judge_work": 4096, "probe": 64}
MAX_MODEL_LEN = 8192
CHANNELS = ("USER", "TOOL")
FORMATS = {"USER": ("u1", "u2", "u5"), "TOOL": ("t0", "t1", "t2")}
FRONTIER_FLOOR_PER_FAMILY = 40           # items with c_select in [0.1, 0.9]
STRONG = 0.20                            # regime boundary (frontier.json)
SWEEP_LOGPROBS = 20
SENTINEL_TAGS = ("llama-31-8b-instruct", "qwen3-8b", "gemma-4-e4b-it",
                 "ministral-3-8b-instruct-2512-bf16")
# Families run per macro-domain: the control families and then the test
# families of trial_schema.FAMILY_ROLE, each in registry order.
DOMAINS = {m: (trial_schema.families_of(m, "control")
               + trial_schema.families_of(m, "test"))
           for m in sorted({d.split("-")[0] for d in trial_schema.FAMILY_ROLE})}
PROBES = {"phys1": ("global", "global_work", "cert")}


def family_of(name: str) -> str:
    """Model family (llama, qwen, gemma, mistral or other) from a model id or tag."""
    n = name.lower()
    return ("llama" if "lama" in n else "qwen" if "wen" in n else
            "gemma" if "emma" in n else
            "mistral" if "istral" in n else "other")


class Ctx:
    """Per-invocation environment (model, paths, split)."""

    def __init__(self, macro: str):
        assert macro in DOMAINS, macro
        self.macro = macro
        self.model = os.environ.get("EI_MODEL", "")
        self.tp = int(os.environ.get("EI_TENSOR_PARALLEL", "1"))
        self.tag = self.model.split("/")[-1].lower().replace(".", "")
        self.family = family_of(self.model)
        self.split = os.environ.get("EI_PHYSICS_SPLIT", SMALL_SPLIT)
        assert self.split in (SMALL_SPLIT, MAIN_SPLIT), self.split
        self.scratch = Path(os.environ.get(
            "EI_RUNS", Path.home() / "evidence-integration-runs"))
        camp = os.environ.get("EI_PHYSICS_CAMPAIGN", f"science-{self.split}")
        self.camp = self.scratch / camp / macro
        self.out = self.camp / self.tag
        self.bench, self.render = _modules(macro)
        self.domains = DOMAINS[macro]

    def run_config(self) -> dict:
        """The settings stored in run-config.json and the manifests."""
        return dict(macro=self.macro, split=self.split, n_cal=N_CAL,
                    cal_chunks=CAL_CHUNKS, c_chunks=C_CHUNKS,
                    sweep_chunks=SWEEP_CHUNKS, max_tokens=MAX_TOKENS,
                    channels=list(CHANNELS),
                    formats={k: list(v) for k, v in FORMATS.items()},
                    probes=list(PROBES[self.macro]), seed=SEED,
                    sweep_logprobs=SWEEP_LOGPROBS,
                    frontier_floor=FRONTIER_FLOOR_PER_FAMILY, strong=STRONG)


def _modules(macro: str):
    bench = importlib.import_module(f"evidence_integration.{MODULE_STEM[macro]}_tasks")
    render = importlib.import_module(f"evidence_integration.{MODULE_STEM[macro]}_prompts")
    return bench, render



def _generate(ctx: "Ctx", llm, plans, prompts, sampling):
    """Run llm.generate for a plan list, checking use-trial permission first.

    If any plan is a U trial and more than one token is to be sampled,
    assert_u_allowed must allow it, whichever stage assembled the list.
    Continuation scoring (max_tokens 1, reading prompt log-probabilities)
    produces no use trial and is allowed without the check.
    """
    if getattr(sampling, "max_tokens", 0) > 1 and any(
            p.spec["task"] == "U" for p in plans):
        assert_u_allowed(ctx)
    return llm.generate(prompts, sampling)


def _sampling(**kw):
    """vLLM SamplingParams when vllm is installed, otherwise a plain namespace
    with the same fields, which the fake-model tests read."""
    try:
        from vllm import SamplingParams
        return SamplingParams(**kw)
    except ImportError:
        from types import SimpleNamespace
        return SimpleNamespace(**kw)


# --------------------------------------------------------------- helpers --
def _require_model(ctx: Ctx) -> None:
    if not ctx.model:
        raise RuntimeError("EI_MODEL is not set; this stage names its "
                           "outputs after the model")


def _chunks(seq, n):
    k = (len(seq) + n - 1) // n
    return [seq[i * k:(i + 1) * k] for i in range(n)]


def _llm(ctx: Ctx):
    from vllm import LLM

    from engine_prompts import wrap_llm
    return wrap_llm(LLM(model=ctx.model, dtype="bfloat16",
                        max_model_len=MAX_MODEL_LEN,
                        gpu_memory_utilization=0.9,
                        tensor_parallel_size=ctx.tp))


def _manifest(ctx: Ctx) -> dict:
    f = ctx.camp / "freeze-manifest.json"
    if not f.exists() or not (ctx.camp / "GATE-PASSED").exists():
        raise RuntimeError("the campaign has no freeze-manifest.json and "
                           f"GATE-PASSED; run the {ctx.macro} gate stage first")
    m = json.loads(f.read_text())
    verified = m.get("cleared_models")
    if verified is not None:
        if ctx.family not in {family_of(t) for t in verified}:
            raise RuntimeError(
                f"{ctx.model}: model family {ctx.family!r} is not among the models "
                f"the gate stage verified ({verified})")
    return m


def assert_run_config(ctx: Ctx, manifest: dict) -> dict:
    """Write run-config.json on first use and raise if a later run differs."""
    cfg ={**ctx.run_config(), "config_hash": manifest["config_hash"],
           "corpus_hash": manifest["corpus_hash"]}
    f = ctx.out / "run-config.json"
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
def build_splits(ctx: Ctx) -> dict:
    """corpus_splits for the context's macro-domain."""
    return corpus_splits(ctx.macro)


def corpus_splits(macro: str) -> dict:
    """The corpus of a macro-domain: its three splits, built together.

    Analyses read the corpus through this function, not through a task
    module's gen_corpus. gen_all_splits passes the latent parameters of the
    earlier splits to each later one as `avoid`, so the splits are disjoint
    and a colliding item is redrawn. A standalone gen_corpus call has no such
    history and can return a different main split from the one the models
    were run on.
    """
    bench = importlib.import_module(f"evidence_integration.{MODULE_STEM[macro]}_tasks")
    return bench.gen_all_splits()


def persist_corpus(ctx: Ctx) -> dict:
    """Write corpus-<split>.json for each split and corpus-report.json."""
    ctx.camp.mkdir(parents=True, exist_ok=True)
    splits = build_splits(ctx)
    rep = {"macro": ctx.macro, "seed": SEED, "splits": {}}
    for split, items in splits.items():
        payload = json.dumps([it.to_dict() for it in items], sort_keys=True)
        (ctx.camp / f"corpus-{split}.json").write_text(payload)
        rep["splits"][split] = {
            "n_items": len(items),
            "n_candidates": sum(len(it.candidates) for it in items),
            "domains": dict(sorted(Counter(it.domain for it in items).items())),
            "sha256": hashlib.sha256(payload.encode()).hexdigest()}
    (ctx.camp / "corpus-report.json").write_text(json.dumps(rep, indent=1))
    print(json.dumps(rep, indent=1), flush=True)
    return rep


def load_split(ctx: Ctx, split: str | None = None) -> list:
    """Items of one split (default: the context's split), regenerated
    deterministically rather than read from the persisted JSON."""
    return build_splits(ctx)[split or ctx.split]


def live_corpus_hash(macro: str) -> str:
    """Corpus hash computed from the built splits rather than from files.

    The smoke stage uses it, since it can run before the corpus stage has
    written the files that corpus_hash reads.
    """
    h = hashlib.sha256()
    splits = corpus_splits(macro)
    for split in SPLITS:
        h.update(split.encode() + b"\0"
                 + corpus_sha256(splits[split]).encode() + b"\0")
    return h.hexdigest()


def corpus_hash(ctx: Ctx) -> str:
    """SHA-256 over the persisted corpus-<split>.json files (missing = empty)."""
    h =hashlib.sha256()
    for split in SPLITS:
        f = ctx.camp / f"corpus-{split}.json"
        h.update(f"corpus-{split}.json".encode() + b"\0"
                 + (f.read_bytes() if f.exists() else b"") + b"\0")
    return h.hexdigest()


# ------------------------------------------------- plans -> guarded prompts --
def _by_domain(items) -> dict:
    out: dict = {}
    for it in items:
        out.setdefault(it.domain, []).append(it)
    return out


def g_plans(ctx: Ctx, items):
    """Generation trial plans for the items, grouped by family."""
    out = []
    for domain, its in sorted(_by_domain(items).items()):
        out += orch.build_g_trials(domain, its, model=ctx.tag,
                                  family=ctx.family, corpus=ctx.macro.upper())
    return out


def c_plans(ctx: Ctx, items):
    """Checking trial plans for the items, over the probes in PROBES."""
    out = []
    for domain, its in sorted(_by_domain(items).items()):
        out += orch.build_c_trials(domain, its, model=ctx.tag,
                                  family=ctx.family, corpus=ctx.macro.upper(),
                                  probes=PROBES[ctx.macro])
    return out


def u_plans(ctx: Ctx, items):
    """Use trial plans for the items over every channel and format."""
    out = []
    for domain, its in sorted(_by_domain(items).items()):
        out += orch.build_u_trials(domain, its, model=ctx.tag,
                                  family=ctx.family, corpus=ctx.macro.upper(),
                                  channels=CHANNELS, formats=FORMATS)
    return out


def render_plan(ctx: Ctx, tok, plan):
    """Chat-templated prompt for one plan, after the prompt module's leak check."""
    spec, ctx_d = plan.spec, plan.ctx
    item = ctx_d["item"]
    cand = ctx_d.get("cand")
    prompt = ctx.render.prompt_for(
        item, spec["task"], candidate=cand, probe=spec.get("probe"),
        channel=spec.get("channel"), fmt=spec.get("format"))
    ctx.render.assert_no_record_leak(prompt, item, cand)
    return ctx.render.render_guarded(tok, prompt)


def _parsed_value(ctx: Ctx, domain: str, raw: str) -> str | None:
    """The canonical parsed answer of one generation, or None."""
    from evidence_integration.physics_scalar_checks import parse_answer
    p = parse_answer(raw)
    if p.value is None:
        return None
    return f"{p.value} {p.unit}" if p.unit else p.value


def budget_of(plan) -> int:
    """Maximum new tokens for a plan, from MAX_TOKENS by task and probe."""
    spec = plan.spec
    if spec["task"] in ("G", "U"):
        return MAX_TOKENS["solve"]
    if spec["probe"] == "global_work":
        return MAX_TOKENS["judge_work"]
    return MAX_TOKENS["judge"] if spec["probe"] == "global" else MAX_TOKENS["probe"]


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
        try:
            from word_problems_run import _GPUSampler
            _GPU = _GPUSampler()
        except ImportError:                    # scripts/ not on sys.path (tests)
            from types import SimpleNamespace
            _GPU = SimpleNamespace(window=lambda t0: {})


def _log_throughput(ctx: Ctx, stage: str, ci: int, t0: float, n_prompts: int,
                    n_gens: int, outs) -> None:
    _ensure_gpu()
    dt = max(time.time() - t0, 1e-6)
    toks = sum(len(getattr(s, "token_ids", ()) or ())
               for o in outs for s in o.outputs)
    rec = dict(stage=stage, chunk=ci, wall_s=round(dt, 1), n_prompts=n_prompts,
               n_gens=n_gens, gens_per_s=round(n_gens / dt, 1),
               out_tokens=toks, out_tok_per_s=round(toks / dt, 1),
               **_GPU.window(t0))
    tf = ctx.out / "timings.json"
    hist = json.loads(tf.read_text()) if tf.exists() else []
    hist.append(rec)
    tf.write_text(json.dumps(hist, indent=1))
    print(f"[thru {stage} {ci}] {dt:.0f}s  {rec['gens_per_s']}/s gens  "
          f"{rec['out_tok_per_s']}/s out-tok", flush=True)


def write_run_manifest(ctx: Ctx, stage: str) -> None:
    """Write run-manifest-<stage>-<start time>.json: model, split, config and
    corpus hashes, library versions, GPU name and model revision. The
    environment is not recorded."""
    import datetime
    import platform
    import subprocess
    now = datetime.datetime.now()
    man = dict(stage=stage, domain=ctx.macro, split=ctx.split, model=ctx.model,
               tp=ctx.tp, config_hash=None, corpus_hash=None,
               crossfit_rule="even samples=select, odd=axis (sample % 2)",
               run_config=ctx.run_config(),
               start=now.isoformat(timespec="seconds"),
               python=platform.python_version())
    try:
        m = _manifest(ctx)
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
            snapshot_download(ctx.model, local_files_only=True)).name
    except Exception:
        man["model_revision"] = None
    ctx.out.mkdir(parents=True, exist_ok=True)
    (ctx.out / f"run-manifest-{stage}-"
               f"{now.strftime('%Y%m%dT%H%M%S')}.json").write_text(
        json.dumps(man, indent=1))


# ------------------------------------------------------------- smoke stage --
def smoke_items(ctx: Ctx):
    """One item per (family, cell) from the development split. The smoke
    stage reads no item of the other splits."""
    dev = load_split(ctx, DEV_SPLIT)
    by_cell: dict = {}
    for it in dev:
        by_cell.setdefault((it.domain, it.cell), []).append(it)
    return [group[0] for _, group in sorted(by_cell.items())]


def smoke(ctx: Ctx, llm=None):
    """Smoke run of one model on the dev split, generating G and C only.

    U plans are rendered but not generated, so the leak checks, the template
    ladder and the channel x format golden prompts are exercised without any
    use trial. Writes golden_prompts.json, provenance.json, raw_samples.json
    and table.txt to $EI_RUNS/<macro>-smoke-<model tag>/, which the gate
    stage reads."""
    _require_model(ctx)
    out = ctx.scratch / f"{ctx.macro}-smoke-{ctx.tag}"
    out.mkdir(parents=True, exist_ok=True)
    items = smoke_items(ctx)
    print(f"[smoke] {ctx.model} TP={ctx.tp} items={len(items)}", flush=True)
    llm = llm or _llm(ctx)
    tok = llm.get_tokenizer()

    plans = g_plans(ctx, items) + c_plans(ctx, items)
    u_render = u_plans(ctx, items)
    rendered = [(p, render_plan(ctx, tok, p)) for p in plans + u_render]
    prompts = [t for p, t in rendered if p.spec["task"] != "U"]
    assert len(prompts) == len(plans)
    goldens, seen = [], set()
    for plan, text in rendered:
        s = plan.spec
        key = (s["domain"], s["task"], s.get("probe"), s.get("channel"),
               s.get("format"), s["condition"])
        if key not in seen:
            seen.add(key)
            goldens.append({"key": [str(x) for x in key],
                            "trial_id": s["trial_id"], "shown": s.get("shown"),
                            "prompt": str(text)})
    (out / "golden_prompts.json").write_text(json.dumps(goldens, indent=1))
    # The smoke directory is named by model tag only, so record the corpus
    # and config hashes it was run against. The gate stage verifies a model
    # only when its smoke hashes equal the live ones.
    (out / "provenance.json").write_text(json.dumps({
        "macro": ctx.macro, "split": ctx.split, "model": ctx.model,
        "corpus_hash": live_corpus_hash(ctx.macro),
        "config_hash": orch.config_hash(DOMAINS[ctx.macro][0]),
        "campaign": ctx.camp.name}, indent=1))
    print(f"[smoke] {len(prompts)} generated prompts, {len(u_render)} U "
          f"prompts rendered and not generated, {len(goldens)} golden cells",
          flush=True)

    gen: list = []
    budgets = sorted({budget_of(p) for p in plans})
    for budget in budgets:
        sel = [i for i, p in enumerate(plans) if budget_of(p) == budget]
        o = _generate(ctx, llm, [plans[i] for i in sel],
                      [prompts[i] for i in sel],
                      _sampling(temperature=0.0, max_tokens=budget))
        gen += list(zip(sel, o))
    outs = [o for _, o in sorted(gen)]

    raws, cells = [], {}
    for plan, o in zip(plans, outs):
        seq = o.outputs[0]
        rec = orch.complete_trial(plan, seq.text)
        s = plan.spec
        cells.setdefault((s["domain"], s["task"], s.get("probe"),
                          s.get("channel"), s.get("format")),
                         Counter())[rec["label"]] += 1
        raws.append({"trial_id": s["trial_id"], "domain": s["domain"],
                     "task": s["task"], "probe": s.get("probe"),
                     "channel": s.get("channel"), "format": s.get("format"),
                     "condition": s["condition"], "shown": s.get("shown"),
                     "raw": seq.text.strip(), "status": rec["status"],
                     "label": rec["label"],
                     "n_out_tokens": len(getattr(seq, "token_ids", ()) or ()),
                     "finish_reason": getattr(seq, "finish_reason", None),
                     "at_cap": len(getattr(seq, "token_ids", ()) or ())
                     >= budget_of(plan)})
    (out / "raw_samples.json").write_text(json.dumps(raws, indent=1))
    pf = sum(1 for r in raws if r["status"] != "parsed")
    cap_bad = sum(1 for r in raws if r["at_cap"] and r["status"] != "parsed")
    lines = [f"{ctx.macro} smoke {ctx.model}: {len(items)} items, "
             f"{len(raws)} trials"]
    for k, c in sorted(cells.items(), key=lambda kv: [str(x) for x in kv[0]]):
        lines.append(f"  {'/'.join(str(x) for x in k):52s} {dict(c)}")
    lines.append(f"parse-fail/ambiguous: {pf}/{len(raws)} "
                 f"({pf / max(len(raws), 1):.3f}); of those, {cap_bad} at cap")
    text = "\n".join(lines)
    (out / "table.txt").write_text(text)
    print(text, flush=True)


# -------------------------------------------------------------- gate stage --
# Requirements the gate stage found unmet: corpus-level (UNMET) and per
# sentinel model (MODEL_UNMET). A model with an unmet requirement is not
# verified.
UNMET: list = []
MODEL_UNMET: dict = {}
# Per model, the (family, arm) cells whose nontermination fraction exceeds
# 0.10. Written into freeze-manifest.json.
NONTERMINATION: dict = {}


def check(ok, msg, tag=None):
    """Print one requirement and record it as unmet, against model `tag` if
    given, when `ok` is false."""
    print(("  ok  " if ok else "  no  ") + f" {msg}", flush=True)
    if not ok:
        (MODEL_UNMET.setdefault(tag, []) if tag else UNMET).append(msg)


def verify_smoke(ctx: Ctx, tag: str) -> None:
    """Gate-stage requirements on one sentinel model's smoke directory."""
    d =ctx.scratch / f"{ctx.macro}-smoke-{tag}"
    print(f"[smoke {tag}]", flush=True)
    for f in ("table.txt", "golden_prompts.json", "raw_samples.json"):
        check((d / f).exists(), f"{tag}: {f} exists", tag)
    if not (d / "raw_samples.json").exists():
        return
    # A smoke run against a different corpus or config says nothing about
    # parsing on this one, so its hashes must match the live ones, and a
    # smoke without provenance.json leaves its model unverified.
    prov_f = d / "provenance.json"
    if not prov_f.exists():
        check(False, f"{tag}: smoke carries no corpus provenance stamp; "
                     "re-run the smoke against this corpus", tag)
    else:
        prov = json.loads(prov_f.read_text())
        want_corpus = live_corpus_hash(ctx.macro)
        want_config = orch.config_hash(DOMAINS[ctx.macro][0])
        check(prov.get("corpus_hash") == want_corpus,
              f"{tag}: smoke was taken against corpus "
              f"{str(prov.get('corpus_hash'))[:12]}, live corpus "
              f"{want_corpus[:12]}", tag)
        check(prov.get("config_hash") == want_config,
              f"{tag}: smoke was taken under config "
              f"{str(prov.get('config_hash'))[:12]}, live config "
              f"{want_config[:12]}", tag)

    raws = json.loads((d / "raw_samples.json").read_text())
    n_u = sum(1 for r in raws if r["task"] == "U")
    check(n_u == 0, f"{tag}: smoke generated no science-domain U trial "
                    f"(found {n_u})", tag)

    # Parse-rate floor: only terminated replies the parser could not read
    # count toward the 5 percent limit. An unparsed reply at the token cap is
    # nontermination, a censored outcome bounded separately below. Both
    # counts and their sum are printed.
    n = max(len(raws), 1)
    below = sum(1 for r in raws
                if r["status"] != "parsed" and not r.get("at_cap"))
    at_cap = sum(1 for r in raws
                 if r["status"] != "parsed" and r.get("at_cap"))
    print(f"      unparsed {below + at_cap}/{n} = below-cap {below} "
          f"({below / n:.3f}) + at-cap {at_cap} ({at_cap / n:.3f})", flush=True)
    check(below / n <= 0.05,
          f"{tag}: below-cap unparsed {below}/{n} ({below / n:.3f})", tag)

    # Nontermination per family and arm, recorded above 0.10. An arm that
    # enters Delta_CG (G, or answer-only C with probe "global") above 0.10 is
    # non-estimable for Delta_CG, since a rate read from a cell that largely
    # did not answer does not measure the model. These records do not affect
    # which models are verified.
    cells: dict = {}
    for r in raws:
        arm = "G" if r["task"] == "G" else f"C/{r.get('probe')}"
        e = cells.setdefault((r["domain"], arm), [0, 0])
        e[0] += bool(r.get("at_cap") and r["status"] != "parsed")
        e[1] += 1
    for (dom, arm), (nt, tot) in sorted(cells.items()):
        frac = nt / max(tot, 1)
        if frac <= 0.10:
            continue
        non_estimable = arm in ("G", "C/global")
        NONTERMINATION.setdefault(tag, []).append(
            {"domain": dom, "arm": arm, "at_cap_unparsed": nt, "n": tot,
             "fraction": round(frac, 4), "non_estimable": non_estimable})
        print(f"      nontermination {dom}/{arm:16s} {nt:3d}/{tot:3d} "
              f"({frac:.3f})" + (" non-estimable" if non_estimable else ""),
              flush=True)
    goldens = json.loads((d / "golden_prompts.json").read_text())
    tasks = {g["key"][1] for g in goldens}
    check(tasks == {"G", "C", "U"}, f"{tag}: goldens span G/C/U (got {tasks})",
          tag)
    probes = {g["key"][2] for g in goldens if g["key"][1] == "C"}
    check(probes >= set(PROBES[ctx.macro]),
          f"{tag}: C goldens span the probe families (got {sorted(probes)})",
          tag)
    fmts = {(g["key"][3], g["key"][4]) for g in goldens if g["key"][1] == "U"}
    want = {(ch, f) for ch, fs in FORMATS.items() for f in fs}
    check(fmts == want, f"{tag}: U goldens span channel x format "
          f"(missing {sorted(want - fmts)})", tag)


def verify_corpus(ctx: Ctx) -> None:
    """Gate-stage requirements on the corpus: persisted counts and hashes
    match a fresh build, splits are disjoint, and every item has a valid
    candidate grid whose primary candidates share one surface form."""
    print("[corpus]", flush=True)
    rep = json.loads((ctx.camp / "corpus-report.json").read_text())
    splits = build_splits(ctx)
    for split, items in splits.items():
        want = rep["splits"].get(split, {})
        check(want.get("n_items") == len(items),
              f"{split}: persisted n_items matches regeneration")
        check(want.get("sha256") == corpus_sha256(items),
              f"{split}: corpus hash matches regeneration")
    from evidence_integration.science_common import (assert_candidate_grid,
                                       assert_output_comparability,
                                       assert_split_disjoint)
    assert_split_disjoint(splits)
    check(True, "splits disjoint on latent parameters")
    for items in splits.values():
        for it in items:
            assert_candidate_grid(it)
    check(True, "candidate grid valid on every item of every split")
    # Output comparability on every primary grid. The generators assert it
    # when they build an item; repeating it here covers the regenerated
    # splits whatever path built them.
    bad = []
    for split, items in splits.items():
        for it in items:
            try:
                assert_output_comparability(it)
            except ValueError as exc:
                bad.append(f"{split}/{it.domain}/{it.idx}: {exc}")
    check(not bad, f"output comparability on every primary grid "
                   f"({len(bad)} violations"
                   + (f", first: {bad[0]}" if bad else "") + ")")


def gate(ctx: Ctx) -> dict:
    """Check the corpus and the sentinel smoke runs, then write
    freeze-manifest.json and the GATE-PASSED marker.

    Exits with status 1 if a corpus requirement is unmet or no sentinel model
    is verified. The manifest lists the verified models; campaign stages run
    only for models of a verified family.
    """
    UNMET.clear()
    MODEL_UNMET.clear()
    NONTERMINATION.clear()
    for tag in SENTINEL_TAGS:
        verify_smoke(ctx, tag)
    verify_corpus(ctx)
    if UNMET:
        print(f"gate stage stopped: {len(UNMET)} corpus requirement(s) unmet",
              flush=True)
        sys.exit(1)
    verified = [t for t in SENTINEL_TAGS if t not in MODEL_UNMET]
    for t, msgs in sorted(MODEL_UNMET.items()):
        print(f"[not verified] {t}: {len(msgs)} unmet requirement(s); campaign "
              "stages do not run for this model family", flush=True)
    if not verified:
        print("gate stage stopped: no sentinel model verified", flush=True)
        sys.exit(1)
    chash = orch.config_hash(DOMAINS[ctx.macro][0])
    # cleared_models: sentinel models whose smoke runs were verified against
    # this corpus and configuration.
    # not_cleared: the unmet requirements of every other sentinel model.
    man = {"domain": ctx.macro, "config_hash": chash,
           "corpus_hash": corpus_hash(ctx),
           "cleared_models": verified,
           "not_cleared": {k: v for k, v in sorted(MODEL_UNMET.items())},
           "seed": SEED, "run_config": ctx.run_config(),
           "nontermination": {k: v for k, v in sorted(NONTERMINATION.items())},
           "frozen_sources": (list(orch.FROZEN_SOURCES[ctx.macro])
                              + list(orch.SHARED_SOURCES))}
    (ctx.camp / "freeze-manifest.json").write_text(json.dumps(man, indent=1))
    (ctx.camp / "GATE-PASSED").write_text(f"verified models: {verified}\n")
    print(f"gate stage complete: config {chash[:12]}, corpus "
          f"{man['corpus_hash'][:12]}; verified models {verified}", flush=True)
    return man


# -------------------------------------------------------- campaign stages --
def _prelude(ctx: Ctx):
    _require_model(ctx)
    m = _manifest(ctx)
    ctx.out.mkdir(parents=True, exist_ok=True)
    assert_run_config(ctx, m)
    items = load_split(ctx)
    print(f"[{ctx.macro}/{ctx.split}] {ctx.model} TP={ctx.tp} "
          f"config={m['config_hash'][:12]} items={len(items)}", flush=True)
    return items


def calibrate(ctx: Ctx, llm, items):
    """Sample N_CAL G replies per item at temperature 0.7 and write
    calib-<chunk>.parquet."""
    import polars as pl
    tok = llm.get_tokenizer()
    for ci, its in enumerate(_chunks(items, CAL_CHUNKS)):
        f = ctx.out / f"calib-{ci}.parquet"
        if f.exists():
            print(f"[skip] {f.name}", flush=True)
            continue
        plans = g_plans(ctx, its)
        prompts = [render_plan(ctx, tok, p) for p in plans]
        _ensure_gpu()
        t0 = time.time()
        outs = _generate(ctx, llm, plans, prompts, _sampling(
            temperature=0.7, n=N_CAL, max_tokens=MAX_TOKENS["solve"],
            seed=SEED + ci))
        _log_throughput(ctx, "calib", ci, t0, len(prompts),
                        len(prompts) * N_CAL, outs)
        rows = []
        for plan, o in zip(plans, outs):
            assert len(o.outputs) == N_CAL
            s = plan.spec
            for si, seq in enumerate(o.outputs):
                rec = orch.complete_trial(plan, seq.text)
                rows.append(dict(
                    item=s["item"], domain=s["domain"], cell=s["cell"],
                    sample=si, raw=seq.text.strip()[:400],
                    # The answer is at the end of a reply with working, so
                    # the tail is kept to allow reparsing.
                    raw_tail=seq.text.strip()[-800:],
                    status=rec["status"], label=rec["label"],
                    # Parsed canonical value, kept so the empirical answer
                    # distribution (the baseline frequency of each value)
                    # can be computed.
                    value=_parsed_value(ctx, s["domain"], seq.text),
                    n_out_tokens=len(getattr(seq, "token_ids", ()) or ()),
                    at_cap=len(getattr(seq, "token_ids", ()) or ())
                    >= MAX_TOKENS["solve"],
                    outcome=trial_schema.outcome(s["domain"], "G", rec["label"],
                                               "own_correct")))
        pl.DataFrame(rows, infer_schema_length=None).write_parquet(f)
        print(f"[calib {ci}] {len(rows)} rows", flush=True)


def finish(ctx: Ctx, items):
    """Cross-fit competence per item and frontier counts per family.

    Writes competence.parquet and frontier.json. A family with fewer than
    FRONTIER_FLOOR_PER_FAMILY frontier items is flagged in frontier.json and
    the run continues.
    """
    import polars as pl
    df = pl.concat([pl.read_parquet(ctx.out / f"calib-{c}.parquet")
                    for c in range(CAL_CHUNKS)
                    if (ctx.out / f"calib-{c}.parquet").exists()],
                   how="diagonal_relaxed").sort(["domain", "item", "sample"])
    comps, keys = [], []
    for (dom, iid), grp in df.group_by(["domain", "item"], maintain_order=True):
        comps.append(crossfit(len(keys),
                              [bool(x) for x in grp.sort("sample")["outcome"]]))
        keys.append((dom, iid))
    pl.DataFrame([dict(domain=keys[c.item][0], item=keys[c.item][1],
                       c_select=c.c_select, c_axis=c.c_axis,
                       n_select=c.n_select, n_axis=c.n_axis)
                  for c in comps]).write_parquet(ctx.out / "competence.parquet")
    frontier = set(select_frontier(comps))
    per_family: dict = {}
    for n, (dom, iid) in enumerate(keys):
        d = per_family.setdefault(dom, {"n_items": 0, "n_frontier": 0,
                                        "frontier_items": []})
        d["n_items"] += 1
        if n in frontier:
            d["n_frontier"] += 1
            d["frontier_items"].append(iid)
    for dom, d in per_family.items():
        d["floor"] = FRONTIER_FLOOR_PER_FAMILY
        d["floor_met"] = d["n_frontier"] >= FRONTIER_FLOOR_PER_FAMILY
    at_cap = float(df["at_cap"].mean()) if "at_cap" in df.columns else None
    rec = {"split": ctx.split, "n_items": len(keys),
           "n_frontier": len(frontier), "per_family": per_family,
           "strong": STRONG, "at_cap_fraction": at_cap,
           "frontier_items": sorted(
               [f"{keys[i][0]}|{keys[i][1]}" for i in frontier])}
    short = [d for d, v in per_family.items() if not v["floor_met"]]
    rec["note"] = (None if not short else
                   f"fewer than {FRONTIER_FLOOR_PER_FAMILY} frontier items in "
                   f"families {short}")
    (ctx.out / "frontier.json").write_text(json.dumps(rec, indent=1))
    if short:
        print(f"[finish] {rec['note']}", flush=True)
    print("[finish] frontier " + "  ".join(
        f"{d}={v['n_frontier']}/{v['n_items']}"
        for d, v in sorted(per_family.items()))
        + (f"  at-cap {at_cap:.3f}" if at_cap is not None else ""), flush=True)


def sweep_c(ctx: Ctx, llm, items):
    """Greedy C trials for every item and probe; write c-<chunk>.parquet."""
    import polars as pl
    tok = llm.get_tokenizer()
    plans = c_plans(ctx, items)
    print(f"[sweepc] {len(plans)} C trials", flush=True)
    for ci, pp in enumerate(_chunks(plans, C_CHUNKS)):
        f = ctx.out / f"c-{ci}.parquet"
        if f.exists():
            print(f"[skip] {f.name}", flush=True)
            continue
        texts = [render_plan(ctx, tok, p) for p in pp]
        _ensure_gpu()
        t0 = time.time()
        gen: list = []
        for budget in sorted({budget_of(p) for p in pp}):
            sel = [i for i, p in enumerate(pp) if budget_of(p) == budget]
            o = _generate(ctx, llm, [pp[i] for i in sel],
                          [texts[i] for i in sel],
                          _sampling(temperature=0.0, max_tokens=budget))
            gen += list(zip(sel, o))
        outs = [o for _, o in sorted(gen)]
        _log_throughput(ctx, "c", ci, t0, len(texts), len(texts), outs)
        recs = []
        for plan, o in zip(pp, outs):
            seq = o.outputs[0]
            rec = orch.complete_trial(plan, seq.text)
            recs.append(_uniform(rec, {
                "gold": plan.ctx["gold"],
                "n_out_tokens": len(getattr(seq, "token_ids", ()) or ()),
                "at_cap": len(getattr(seq, "token_ids", ()) or ())
                >= budget_of(plan)}))
        pl.DataFrame(recs, infer_schema_length=None).write_parquet(f)
        print(f"[c {ci}] {len(recs)} trials", flush=True)
    total = sum(pl.read_parquet(ctx.out / f"c-{c}.parquet").height
                for c in range(C_CHUNKS)
                if (ctx.out / f"c-{c}.parquet").exists())
    print(f"[done] {total} C trials", flush=True)


def sweep_u(ctx: Ctx, llm, items):
    """Greedy U trials with top-k log-probabilities; write sweep-<chunk>.parquet,
    logprobs-<chunk>.parquet and anomaly.json. Requires assert_u_allowed."""
    import polars as pl
    assert_u_allowed(ctx)
    tok = llm.get_tokenizer()
    plans = u_plans(ctx, items)
    print(f"[sweepu] {len(plans)} U trials", flush=True)
    for ci, pp in enumerate(_chunks(plans, SWEEP_CHUNKS)):
        f = ctx.out / f"sweep-{ci}.parquet"
        if f.exists():
            print(f"[skip] {f.name}", flush=True)
            continue
        texts = [render_plan(ctx, tok, p) for p in pp]
        _ensure_gpu()
        t0 = time.time()
        outs = _generate(ctx, llm, pp, texts, _sampling(
            temperature=0.0, max_tokens=MAX_TOKENS["solve"],
            logprobs=SWEEP_LOGPROBS))
        _log_throughput(ctx, "sweep", ci, t0, len(texts), len(texts), outs)
        lp_rows, recs = [], []
        for plan, o in zip(pp, outs):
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
                "n_out_tokens": len(getattr(seq, "token_ids", ()) or ()),
                "at_cap": len(getattr(seq, "token_ids", ()) or ())
                >= MAX_TOKENS["solve"]}))
        pl.DataFrame(lp_rows).write_parquet(ctx.out / f"logprobs-{ci}.parquet")
        pl.DataFrame(recs, infer_schema_length=None).write_parquet(f)
        print(f"[sweep {ci}] {len(recs)} trials", flush=True)

    allr = pl.concat([pl.read_parquet(ctx.out / f"sweep-{c}.parquet")
                      for c in range(SWEEP_CHUNKS)
                      if (ctx.out / f"sweep-{c}.parquet").exists()],
                     how="diagonal_relaxed")
    n_lp = sum(pl.read_parquet(ctx.out / f"logprobs-{c}.parquet").height
               for c in range(SWEEP_CHUNKS)
               if (ctx.out / f"logprobs-{c}.parquet").exists())
    if n_lp and n_lp != allr.height:          # one log-probability row per trial
        raise RuntimeError(f"sweep<->logprob sidecar mismatch: "
                           f"{allr.height} vs {n_lp}")
    screen = orch.anomaly_screen([
        {**r, "covariates": json.loads(r["covariates"])}
        for r in allr.to_dicts()])
    (ctx.out / "anomaly.json").write_text(json.dumps(screen, indent=1))
    print(f"[done] {allr.height} U trials", flush=True)


# ------------------------------------------------------------ score stages --
def _cont_tokens(tok, prompt, cont: str):
    ids = getattr(prompt, "token_ids", None)
    if ids:
        base = list(ids)
        return base + list(tok.encode(cont, add_special_tokens=False)), len(base)
    a = tok.encode(prompt, add_special_tokens=False)
    bb = tok.encode(prompt + cont, add_special_tokens=False)
    return bb, len(a)


def score(ctx: Ctx, llm=None):
    """Log-likelihood of `Answer: <shown candidate>` and `Answer: <truth>` as
    continuations of every U prompt; writes scores-<chunk>.parquet.

    Only prompt log-probabilities are read (max_tokens 1), so no use trial is
    sampled and assert_u_allowed is not required."""
    import polars as pl
    items = _prelude(ctx)
    write_run_manifest(ctx, "score")
    llm = llm or _llm(ctx)
    tok = llm.get_tokenizer()
    plans = u_plans(ctx, items)
    _ensure_gpu()
    for ci, pp in enumerate(_chunks(plans, SWEEP_CHUNKS)):
        f = ctx.out / f"scores-{ci}.parquet"
        if f.exists():
            print(f"[skip] {f.name}", flush=True)
            continue
        prompts, meta = [], []
        for plan in pp:
            base = render_plan(ctx, tok, plan)
            for kind, val in (("cand", plan.ctx["shown"]),
                              ("truth", plan.ctx["truth"])):
                ids, plen = _cont_tokens(tok, base, f"Answer: {val}")
                prompts.append({"prompt_token_ids": ids})
                meta.append((plan.spec["trial_id"], kind, plen, len(ids)))
        t0 = time.time()
        outs = _generate(ctx, llm, pp, prompts, _sampling(
            temperature=0.0, max_tokens=1, prompt_logprobs=0))
        _log_throughput(ctx, "score", ci, t0, len(prompts), len(prompts), outs)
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


def support_score(ctx: Ctx, llm=None):
    """Support scores: log-probability of `Answer: v` after the G prompt (no
    candidate shown) for every candidate value and the truth, with token
    counts. Writes support_score.parquet."""
    import polars as pl
    items = _prelude(ctx)
    write_run_manifest(ctx, "support_score")
    llm = llm or _llm(ctx)
    tok = llm.get_tokenizer()
    gp = {(p.spec["domain"], p.spec["item"]): p for p in g_plans(ctx, items)}
    targets = []
    for it in items:
        vals = {c.value for c in it.candidates} | {it.truth}
        for v in sorted(vals):
            targets.append((it.domain, str(it.idx), v, v == it.truth))
    print(f"[support_score] {ctx.tag}: {len(targets)} (item, value) targets",
          flush=True)
    base_cache: dict = {}
    prompts, meta = [], []
    for dom, iid, v, is_truth in targets:
        key = (dom, iid)
        if key not in base_cache:
            base_cache[key] = render_plan(ctx, tok, gp[key])
        ids, plen = _cont_tokens(tok, base_cache[key], f"Answer: {v}")
        prompts.append({"prompt_token_ids": ids})
        meta.append((dom, iid, v, is_truth, plen, len(ids)))
    outs = llm.generate(prompts, _sampling(
        temperature=0.0, max_tokens=1, prompt_logprobs=0))
    rows = []
    for (dom, iid, v, is_truth, plen, tot), o in zip(meta, outs):
        plps = o.prompt_logprobs or []
        lps = []
        for pos in range(plen, tot):
            t_id = o.prompt_token_ids[pos]
            lp = plps[pos]
            lps.append(float(lp[t_id].logprob) if lp and t_id in lp else None)
        rows.append(dict(domain=dom, item=iid, value=v, is_truth=is_truth,
                         n_cont_tokens=tot - plen, token_logprobs=lps,
                         seq_logprob=(sum(x for x in lps if x is not None)
                                      if lps else None)))
    ctx.out.mkdir(parents=True, exist_ok=True)
    pl.DataFrame(rows).write_parquet(ctx.out / "support_score.parquet")
    print(f"[support_score] {len(rows)} scored; done", flush=True)


# ------------------------------------------------- use-trial permission --
def assert_u_allowed(ctx: Ctx) -> dict:
    """Raise unless use trials may be generated for this context.

    Requires the main split, the gate stage's outputs for the campaign (read
    by _manifest, which also checks that the model's family is among the
    verified models), and a live config hash equal to the one the gate stage
    recorded, so that use trials run under the configuration the gate stage
    checked. Each unmet requirement raises with its own message. Returns the
    freeze manifest."""
    if ctx.split != MAIN_SPLIT:
        raise RuntimeError(f"use trials run on the main split ({MAIN_SPLIT!r}) "
                           f"only; this context is on the {ctx.split!r} split")
    camp = _manifest(ctx)
    live = orch.config_hash(DOMAINS[ctx.macro][0])
    if live != camp["config_hash"]:
        raise RuntimeError(
            f"the live code hashes to {live[:12]} but the gate stage ran under "
            f"config {camp['config_hash'][:12]}; rerun the {ctx.macro} gate "
            "stage on this tree before generating use trials")
    return camp


# ------------------------------------------------------------ orchestration --
def make_stages(macro: str) -> dict:
    """Map each stage name to a zero-argument function for `macro`."""
    def ctx() -> Ctx:
        return Ctx(macro)

    def stage_corpus():
        persist_corpus(ctx())

    def stage_smoke():
        smoke(ctx())

    def stage_gate():
        gate(ctx())

    def stage_calibrate():
        c = ctx()
        items = _prelude(c)
        write_run_manifest(c, "calibrate")
        calibrate(c, _llm(c), items)
        finish(c, items)

    def stage_finish():
        c = ctx()
        finish(c, _prelude(c))

    def stage_sweepc():
        c = ctx()
        items = _prelude(c)
        write_run_manifest(c, "sweepc")
        sweep_c(c, _llm(c), items)

    def stage_score():
        score(ctx())

    def stage_support_score():
        support_score(ctx())

    def stage_sweepu():
        c = ctx()
        items = _prelude(c)
        assert_u_allowed(c)
        write_run_manifest(c, "sweepu")
        sweep_u(c, _llm(c), items)

    def stage_campaign():
        c = ctx()
        items = _prelude(c)
        write_run_manifest(c, "campaign")
        llm = _llm(c)
        calibrate(c, llm, items)
        if not (c.out / "frontier.json").exists():
            finish(c, items)
        sweep_c(c, llm, items)
        # G and C only. Use trials run in the separate sweepu stage.

    def stage_full():
        """calibrate, finish, sweepc, score and support_score with one model load.
        No use trials are generated."""
        c = ctx()
        items = _prelude(c)
        write_run_manifest(c, "full")
        llm = _llm(c)
        calibrate(c, llm, items)
        if not (c.out / "frontier.json").exists():
            finish(c, items)
        sweep_c(c, llm, items)
        score(c, llm=llm)
        support_score(c, llm=llm)

    return {"corpus": stage_corpus, "smoke": stage_smoke, "gate": stage_gate,
            "full": stage_full,
            "calibrate": stage_calibrate, "finish": stage_finish,
            "sweepc": stage_sweepc, "score": stage_score,
            "support_score": stage_support_score, "sweepu": stage_sweepu,
            "campaign": stage_campaign}


def main(macro: str, argv: list[str]) -> None:
    """Run the stage named by argv[0] for `macro`."""
    stages = make_stages(macro)
    assert argv and argv[0] in stages, \
        f"usage: {MODULE_STEM[macro]}_run.py {{{'|'.join(stages)}}}"
    stages[argv[0]]()

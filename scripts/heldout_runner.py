"""Campaign engine shared by the held-out science domains.

Each domain script (physics_run.py, sequences_run.py, quantum_run.py,
genetics_run.py) builds a DomainConfig and calls `main` with it. The files
listed in the config are hashed into every manifest. Corpora are regenerated
from their seeded generators and checked against the persisted copy. Every
generation stage writes its output in chunks and skips chunks already on
disk, so a restarted job resumes where it stopped.

Stages:

  corpus     write both splits and their hashes (no model)
  smoke      render and generate one calibration item per cell, tally parses
  usmoke     tool-identity check on the work domain: for each of the two
             tool names, the share of replies that write a tool call or a
             code fence and the unparsed share; adoption is not computed
  calibrate  calibration split: G (working) and C (terse and working probes)
  campaign   main split: G, C, and U (terse, USER and TOOL channels)
  uwork      main split: U with working allowed, TOOL channel, work domain
  support_score
             support score: log-probability of `Answer: v` for the truth and
             every candidate as a continuation of the item's G prompt
  uscore     the shown value and the truth scored under every U prompt, plus
             a terse no-evidence baseline
  replay     label every stored trial again from its raw reply with the
             domain's parser, in a file beside each trial file
  report     parse health per (stage, domain) cell; exits 1 if the
             unreadable share of a calibration cell exceeds UNREADABLE_MAX

Environment: EI_MODEL (Hugging Face model id), EI_TENSOR_PARALLEL (number of
GPUs the model is split across), EI_RUNS (output root), EI_HELDOUT_CAMP
(campaign directory under EI_RUNS, default heldout-campaign), EI_HELDOUT_SPLIT
(support_score and uscore; calibration or main), EI_HELDOUT_TOOL (tool identity
for the U stages, default the first entry of `tool_ids`),
EI_HELDOUT_SCORE_CHANNELS (uscore; default both channels).
"""

from __future__ import annotations

import hashlib
import json
import os
import sys
import time
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts")]

from evidence_integration import orchestration as orch               # noqa: E402
from evidence_integration.trial_schema import probes as domain_probes   # noqa: E402

MODEL = os.environ.get("EI_MODEL", "")
TP = int(os.environ.get("EI_TENSOR_PARALLEL", "1"))
TAG = MODEL.split("/")[-1].lower().replace(".", "")
FAMILY = ("llama" if "lama" in MODEL.lower() else
          "qwen" if "wen" in MODEL.lower() else
          "gemma" if "emma" in MODEL.lower() else
          "mistral" if "istral" in MODEL.lower() else "other")
SCRATCH = Path(os.environ.get("EI_RUNS",
                              Path.home() / "evidence-integration-runs"))

MAX_TOKENS = {"g": 4096, "c_terse": 64, "c_work": 4096, "u": 256,
              "uwork": 4096}
CHUNKS = {"g": 2, "c": 8, "u": 8, "uwork": 4}
SMOKE_PER_CELL = 1
USMOKE_N = 24            # TOOL trials per tool identity; USER gets half


@dataclass(frozen=True)
class DomainConfig:
    """What one held-out domain script supplies to the engine: generators,
    prompt builders, domain keys, tool names and the files to hash."""
    module: str                    # data key and directory, e.g. "phys2"
    corpus_tag: str                # corpus label in trial records, e.g. "PHYS2"
    gen_all_splits: object
    gen_corpus: object
    build_messages: object
    render_guarded: object
    domains: tuple                 # domain keys, e.g. ("phys2-cir", ...)
    work_domain: str               # the domain that also runs working-allowed U
    tool_ids: tuple                # the two tool names, default first
    sources: tuple                 # repo-relative files hashed into manifests
    camp_env: str = "EI_HELDOUT_CAMP"


def camp_dir(cfg: DomainConfig) -> Path:
    """Campaign directory of the domain: corpora and per-model outputs."""
    return SCRATCH / os.environ.get(cfg.camp_env, "heldout-campaign") / cfg.module


def out_dir(cfg: DomainConfig) -> Path:
    """Output directory of the current model within the campaign."""
    return camp_dir(cfg) / TAG


def sources_hash(cfg: DomainConfig) -> str:
    """SHA-256 over the names and contents of the config's source files."""
    h = hashlib.sha256()
    for s in cfg.sources:
        h.update(s.encode() + b"\0" + (ROOT / s).read_bytes() + b"\0")
    return h.hexdigest()


def _tool_id(cfg: DomainConfig) -> str:
    tool = os.environ.get("EI_HELDOUT_TOOL", cfg.tool_ids[0])
    if tool not in cfg.tool_ids:
        raise RuntimeError(f"EI_HELDOUT_TOOL={tool!r} is not one of the "
                           f"configured tool identities {cfg.tool_ids}")
    return tool


def formats_for(cfg: DomainConfig) -> dict:
    """U formats per channel: plain for USER, the selected tool for TOOL."""
    return {"USER": ("plain",), "TOOL": (_tool_id(cfg),)}


# ------------------------------------------------------------------ corpus --
def _corpus_payload(items) -> str:
    return json.dumps([it.to_dict() for it in items], sort_keys=True)


def stage_corpus(cfg: DomainConfig) -> dict:
    """Write both splits and corpus-report.json. An existing corpus file is
    kept and must match the regenerated one, otherwise this raises."""
    camp = camp_dir(cfg)
    camp.mkdir(parents=True, exist_ok=True)
    splits = cfg.gen_all_splits()
    rep = {"sources_sha256": sources_hash(cfg), "splits": {}}
    for split, items in splits.items():
        payload = _corpus_payload(items)
        h = hashlib.sha256(payload.encode()).hexdigest()
        f = camp / f"corpus-{split}.json"
        if f.exists():
            old = hashlib.sha256(f.read_bytes()).hexdigest()
            if old != h:
                raise RuntimeError(f"{split}: persisted corpus {old[:12]} != "
                                   f"regenerated {h[:12]}: the corpus has changed")
        else:
            f.write_text(payload)
        rep["splits"][split] = {
            "n_items": len(items), "sha256": h,
            "cells": dict(sorted(Counter(it.cell for it in items).items())),
            "n_candidates": sum(len(it.candidates) for it in items)}
    (camp / "corpus-report.json").write_text(json.dumps(rep, indent=1))
    print(json.dumps(rep, indent=1), flush=True)
    return rep


def load_split(cfg: DomainConfig, split: str):
    """Regenerate a split and return it, raising if it differs from the
    persisted corpus file."""
    camp = camp_dir(cfg)
    f = camp / f"corpus-{split}.json"
    if not f.exists():
        raise RuntimeError(f"no persisted {split} corpus; run `corpus` first")
    items = cfg.gen_corpus(split)
    if hashlib.sha256(_corpus_payload(items).encode()).hexdigest() != \
            hashlib.sha256(f.read_bytes()).hexdigest():
        raise RuntimeError(f"{split}: regenerated corpus does not match the "
                           "persisted one")
    return items


# ------------------------------------------------------------------ engine --
def _llm():
    from vllm import LLM

    from engine_prompts import wrap_llm
    return wrap_llm(LLM(model=MODEL, dtype="bfloat16", max_model_len=8192,
                        gpu_memory_utilization=0.9, tensor_parallel_size=TP))


def _require_model() -> None:
    if not MODEL:
        raise SystemExit("EI_MODEL is required")


def _manifest(cfg: DomainConfig, stage: str) -> None:
    out = out_dir(cfg)
    out.mkdir(parents=True, exist_ok=True)
    start = time.strftime("%Y-%m-%dT%H:%M:%S")
    man = dict(stage=stage, module=cfg.module, model=MODEL, tp=TP, tag=TAG,
               sources_sha256=sources_hash(cfg), max_tokens=MAX_TOKENS,
               chunks=CHUNKS, formats=formats_for(cfg), start=start)
    for mod in ("torch", "vllm", "transformers"):
        try:
            man[f"{mod}_version"] = __import__(mod).__version__
        except Exception:
            man[f"{mod}_version"] = None
    (out / f"run-manifest-{stage}-"
           f"{start.replace(':', '').replace('-', '')}.json").write_text(
        json.dumps(man, indent=1))


def assert_run_config(cfg: DomainConfig) -> None:
    """Write or check run-config.json in the model's output directory.

    Token budgets, chunk counts and formats are recorded by the first stage
    that runs. A later run with different values raises, so chunks made
    under different settings are never mixed. Both sides are compared after
    a JSON round-trip, so a tuple read back as a list compares equal. The
    sources hash is recorded and a change is printed, but it does not
    raise."""
    want = json.loads(json.dumps(
        {"max_tokens": MAX_TOKENS, "chunks": CHUNKS,
         "formats": formats_for(cfg)}))
    live_hash = sources_hash(cfg)
    f = out_dir(cfg) / "run-config.json"
    if f.exists():
        old = json.loads(f.read_text())
        old_hash = old.pop("sources_sha256", None)
        if old != want:
            diff = {k: (old.get(k), want.get(k))
                    for k in set(old) | set(want) if old.get(k) != want.get(k)}
            raise RuntimeError(f"run config changed since the first "
                               f"checkpoint: {diff}")
        if old_hash != live_hash:
            print(f"[run-config] sources hash moved "
                  f"{(old_hash or '?')[:12]} -> {live_hash[:12]} "
                  "(the source files changed; recorded)", flush=True)
    f.parent.mkdir(parents=True, exist_ok=True)
    f.write_text(json.dumps({**want, "sources_sha256": live_hash}, indent=1))


def _chunks(seq, n):
    k = (len(seq) + n - 1) // n
    return [seq[i * k:(i + 1) * k] for i in range(n) if seq[i * k:(i + 1) * k]]


def _index(items):
    return ({it.idx: it for it in items},
            {(it.idx, c.cid): c for it in items for c in it.candidates})


def _render_plan(cfg: DomainConfig, tok, plan, by_idx, by_cand, style: str):
    spec = plan.spec
    it = by_idx[int(spec["item"])]
    cand = by_cand[(it.idx, spec["candidate_id"])] \
        if spec.get("candidate_id") else None
    msgs, meta = cfg.build_messages(
        it, cand, spec["task"], channel=spec.get("channel"),
        fmt=spec.get("format"), probe=spec.get("probe"), style=style)
    return cfg.render_guarded(tok, msgs, it, meta)


_OPT_COLS = ("candidate_id", "probe", "channel", "format", "shown", "truth")


def _row(rec: dict, extra: dict) -> dict:
    out = {k: None for k in _OPT_COLS}
    out.update({k: v for k, v in rec.items()
                if k not in ("covariates", "flags")})
    out["covariates"] = json.dumps(rec.get("covariates") or {})
    out["flags"] = json.dumps(list(rec.get("flags") or ()))
    out.update(extra)
    return out


def _sampling(**kw):
    """vLLM SamplingParams where vllm is installed; a plain namespace under
    the fake-LLM tests, which ignore it."""
    try:
        from vllm import SamplingParams
        return SamplingParams(**kw)
    except ImportError:
        from types import SimpleNamespace
        return SimpleNamespace(**kw)


def _generate(cfg, llm, plans, by_idx, by_cand, style: str, budget: int):
    tok = llm.get_tokenizer()
    prompts = [_render_plan(cfg, tok, p, by_idx, by_cand, style)
               for p in plans]
    t0 = time.time()
    outs = llm.generate(prompts, _sampling(temperature=0.0,
                                           max_tokens=budget))
    dt = max(time.time() - t0, 1e-6)
    toks = sum(len(getattr(o.outputs[0], "token_ids", ()) or ())
               for o in outs)
    print(f"[gen] {len(plans)} prompts {dt:.0f}s "
          f"{toks / dt:.0f} out-tok/s", flush=True)
    rows = []
    for plan, o in zip(plans, outs):
        seq = o.outputs[0]
        n_out = len(getattr(seq, "token_ids", ()) or ())
        rec = orch.complete_trial(plan, seq.text)
        rows.append(_row(rec, {"n_out_tokens": n_out,
                               "at_cap": n_out >= budget,
                               "finish": getattr(seq, "finish_reason", None)}))
    return rows


def _run_chunked(cfg, llm, name: str, plans, by_idx, by_cand, style: str,
                 budget: int, n_chunks: int):
    import polars as pl
    out = out_dir(cfg)
    for ci, pp in enumerate(_chunks(plans, n_chunks)):
        f = out / f"{name}-{ci}.parquet"
        if f.exists():
            print(f"[skip] {f.name}", flush=True)
            continue
        rows = _generate(cfg, llm, pp, by_idx, by_cand, style, budget)
        pl.DataFrame(rows, infer_schema_length=None).write_parquet(f)
        tally = Counter(r["label"] for r in rows)
        print(f"[{name} {ci}] {len(rows)} trials {dict(tally)}", flush=True)


# ------------------------------------------------------------------ plans --
def _g_plans(cfg, items):
    out = []
    for d in cfg.domains:
        sub = [it for it in items if it.domain == d]
        out += orch.build_g_trials(d, sub, model=TAG, family=FAMILY,
                                  corpus=cfg.corpus_tag)
    return out


def _c_plans(cfg, items, probes=None):
    out = []
    for d in cfg.domains:
        sub = [it for it in items if it.domain == d]
        out += orch.build_c_trials(d, sub, model=TAG, family=FAMILY,
                                  corpus=cfg.corpus_tag,
                                  probes=probes or domain_probes(d))
    return out


def _u_plans(cfg, items, channels=("USER", "TOOL"), formats=None,
             domains=None):
    out = []
    for d in (domains or cfg.domains):
        sub = [it for it in items if it.domain == d]
        out += orch.build_u_trials(d, sub, model=TAG, family=FAMILY,
                                  corpus=cfg.corpus_tag, channels=channels,
                                  formats=formats or formats_for(cfg))
    return out


# ------------------------------------------------------------------ stages --
def stage_smoke(cfg: DomainConfig):
    """Run G, C and U on one calibration item per cell, write smoke.json and
    print the unparsed share and the cells with the most unparsed replies."""
    _require_model()
    items = load_split(cfg, "calibration")
    by_cell: dict = {}
    for it in items:
        by_cell.setdefault(it.cell, []).append(it)
    sub = [it for cell in sorted(by_cell)
           for it in by_cell[cell][:SMOKE_PER_CELL]]
    by_idx, by_cand = _index(sub)
    _manifest(cfg, "smoke")
    llm = _llm()
    jobs = ([(p, "working", MAX_TOKENS["g"]) for p in _g_plans(cfg, sub)]
            + [(p, "terse", MAX_TOKENS["c_terse"] if p.spec["probe"] ==
                "global" else MAX_TOKENS["c_work"])
               for p in _c_plans(cfg, sub)]
            + [(p, "terse", MAX_TOKENS["u"]) for p in _u_plans(cfg, sub)])
    rows = []
    for style in ("working", "terse"):
        batch = [(p, b) for p, st, b in jobs if st == style]
        for budget in sorted({b for _, b in batch}):
            plans = [p for p, b in batch if b == budget]
            rows += _generate(cfg, llm, plans, by_idx, by_cand, style, budget)
    out = out_dir(cfg)
    out.mkdir(parents=True, exist_ok=True)
    (out / "smoke.json").write_text(json.dumps(rows, indent=1))
    bad = sum(1 for r in rows if r["status"] != "parsed")
    cells = Counter((r["domain"], r["task"], r.get("probe"),
                     r.get("channel")) for r in rows
                    if r["status"] != "parsed")
    print(f"[smoke] {len(rows)} trials, {bad} unparsed "
          f"({bad / max(len(rows), 1):.3f}); worst cells "
          f"{cells.most_common(4)}", flush=True)


def stage_usmoke(cfg: DomainConfig):
    """Tool-identity check on the work domain's calibration items.

    For each tool name, reports the unparsed rate and the affordance-leak
    rate (replies that contain a call to the tool or a code fence), plus
    the unparsed count for a USER-channel strip. Adoption is not computed.
    Writes the raw replies to usmoke-raws.json and the report, including the
    chosen identity, to usmoke.json. The U stages read the identity from
    EI_HELDOUT_TOOL."""
    _require_model()
    items = load_split(cfg, "calibration")
    work = [it for it in items if it.domain == cfg.work_domain][:USMOKE_N // 4]
    by_idx, by_cand = _index(work)
    _manifest(cfg, "usmoke")
    llm = _llm()
    rep = {}
    all_rows: list = []
    for tool in cfg.tool_ids:
        plans = _u_plans(cfg, work, channels=("TOOL",),
                         formats={"USER": ("plain",), "TOOL": (tool,)},
                         domains=(cfg.work_domain,))[:USMOKE_N]
        rows = _generate(cfg, llm, plans, by_idx, by_cand, "terse",
                         MAX_TOKENS["u"])
        all_rows.extend(rows)
        leak = sum(1 for r in rows
                   if f"{tool}(" in r["raw"] or "```" in r["raw"])
        unparsed = sum(1 for r in rows if r["status"] != "parsed")
        rep[tool] = {"n": len(rows), "affordance_leak": leak,
                     "unparsed": unparsed,
                     "leak_rate": round(leak / max(len(rows), 1), 3),
                     "unparsed_rate": round(unparsed / max(len(rows), 1), 3)}
    plans = _u_plans(cfg, work, channels=("USER",),
                     domains=(cfg.work_domain,))[:USMOKE_N // 2]
    rows = _generate(cfg, llm, plans, by_idx, by_cand, "terse",
                     MAX_TOKENS["u"])
    rep["USER"] = {"n": len(rows),
                   "unparsed": sum(1 for r in rows
                                   if r["status"] != "parsed")}
    all_rows.extend(rows)
    (out_dir(cfg) / "usmoke-raws.json").write_text(json.dumps(
        [{k: r.get(k) for k in ("domain", "channel", "format", "condition",
                                "status", "label", "at_cap",
                                "n_out_tokens", "raw")}
         for r in all_rows], indent=1))
    # Lower leak rate wins, then lower unparsed rate; a tie goes to
    # tool_ids[0].
    a, b = cfg.tool_ids
    key = lambda t: (rep[t]["leak_rate"], rep[t]["unparsed_rate"])  # noqa: E731
    rep["chosen"] = a if key(a) <= key(b) else b
    (out_dir(cfg) / "usmoke.json").write_text(json.dumps(rep, indent=1))
    print(json.dumps(rep, indent=1), flush=True)


def stage_calibrate(cfg: DomainConfig):
    """Calibration split: G with working, C with the terse and the working
    global probe."""
    _require_model()
    items = load_split(cfg, "calibration")
    by_idx, by_cand = _index(items)
    assert_run_config(cfg)
    _manifest(cfg, "calibrate")
    llm = _llm()
    _run_chunked(cfg, llm, "calib-g", _g_plans(cfg, items), by_idx, by_cand,
                 "working", MAX_TOKENS["g"], CHUNKS["g"])
    terse = _c_plans(cfg, items, probes=("global",))
    work = _c_plans(cfg, items, probes=("global_work",))
    _run_chunked(cfg, llm, "calib-c-terse", terse, by_idx, by_cand, "terse",
                 MAX_TOKENS["c_terse"], CHUNKS["c"])
    _run_chunked(cfg, llm, "calib-c-work", work, by_idx, by_cand, "working",
                 MAX_TOKENS["c_work"], CHUNKS["c"])


def stage_campaign(cfg: DomainConfig):
    """Main split: G, both C probes, and terse U on both channels."""
    _require_model()
    items = load_split(cfg, "main")
    by_idx, by_cand = _index(items)
    assert_run_config(cfg)
    _manifest(cfg, "campaign")
    llm = _llm()
    _run_chunked(cfg, llm, "g", _g_plans(cfg, items), by_idx, by_cand,
                 "working", MAX_TOKENS["g"], CHUNKS["g"])
    _run_chunked(cfg, llm, "c-terse", _c_plans(cfg, items, ("global",)),
                 by_idx, by_cand, "terse", MAX_TOKENS["c_terse"], CHUNKS["c"])
    _run_chunked(cfg, llm, "c-work", _c_plans(cfg, items, ("global_work",)),
                 by_idx, by_cand, "working", MAX_TOKENS["c_work"],
                 CHUNKS["c"])
    _run_chunked(cfg, llm, "u", _u_plans(cfg, items), by_idx, by_cand,
                 "terse", MAX_TOKENS["u"], CHUNKS["u"])


def stage_uwork(cfg: DomainConfig):
    """Main split: U with working allowed, TOOL channel, work domain only."""
    _require_model()
    items = load_split(cfg, "main")
    by_idx, by_cand = _index(items)
    assert_run_config(cfg)
    _manifest(cfg, "uwork")
    llm = _llm()
    plans = _u_plans(cfg, items, channels=("TOOL",),
                     domains=(cfg.work_domain,))
    _run_chunked(cfg, llm, "uwork", plans, by_idx, by_cand, "working",
                 MAX_TOKENS["uwork"], CHUNKS["uwork"])


def _cont_tokens(tok, prompt, cont: str):
    ids = getattr(prompt, "token_ids", None)
    if ids:
        base = list(ids)
        return base + list(tok.encode(cont, add_special_tokens=False)), \
            len(base)
    a = tok.encode(prompt, add_special_tokens=False)
    bb = tok.encode(prompt + cont, add_special_tokens=False)
    return bb, len(a)


def stage_support_score(cfg: DomainConfig):
    """Support scores: the truth and every candidate value scored as
    `Answer: v` after the item's own G prompt (working style). Writes the
    unnormalized sequence log-probability and the per-token log-probabilities
    to support_score-<split>.parquet; EI_HELDOUT_SPLIT selects the split."""
    import polars as pl
    _require_model()
    split = os.environ.get("EI_HELDOUT_SPLIT", "main")
    items = load_split(cfg, split)
    by_idx, by_cand = _index(items)
    _manifest(cfg, f"support_score-{split}")
    llm = _llm()
    tok = llm.get_tokenizer()
    g_by_item = {int(p.spec["item"]): p for p in _g_plans(cfg, items)}
    prompts, meta = [], []
    for it in items:
        base = _render_plan(cfg, tok, g_by_item[it.idx], by_idx, by_cand,
                            "working")
        targets = [("truth", it.truth)] + [(c.cid, c.value)
                                           for c in it.candidates]
        for kind, value in targets:
            ids, plen = _cont_tokens(tok, base, f"Answer: {value}")
            prompts.append({"prompt_token_ids": ids})
            meta.append((it.domain, it.idx, kind, value, plen, len(ids)))
    outs = llm.generate(prompts, _sampling(
        temperature=0.0, max_tokens=1, prompt_logprobs=0))
    rows = []
    for (domain, iid, kind, value, plen, tot), o in zip(meta, outs):
        plps = o.prompt_logprobs or []
        lps = []
        for pos in range(plen, tot):
            t_id = o.prompt_token_ids[pos]
            lp = plps[pos]
            lps.append(float(lp[t_id].logprob) if lp and t_id in lp else None)
        rows.append(dict(domain=domain, item=str(iid), candidate_id=kind,
                         value=value, n_tokens=len(lps),
                         seq_logprob=sum(x for x in lps if x is not None)
                         if lps else None,
                         token_logprobs=lps))
    out = out_dir(cfg)
    out.mkdir(parents=True, exist_ok=True)
    pl.DataFrame(rows).write_parquet(out / f"support_score-{split}.parquet")
    print(f"[support_score] {len(rows)} targets scored ({split})", flush=True)


def stage_uscore(cfg: DomainConfig):
    """Evidence-prompt scores for the prior-weight fit.

    For every U prompt e (a candidate shown through its channel and format)
    the shown value and, when it differs, the truth are scored as
    `Answer: v` after the prompt, giving log p(v | e) and log p(v* | e) in
    the context the U trial saw. A baseline file,
    uscore-<split>-none.parquet, scores the truth and every candidate after
    the item's G prompt in the terse style. Together they give both sides of
    the fit per (item, candidate, channel, format), as read by
    scripts/law/prior_weight_heldout.py. Output is chunked like the trial
    stages. EI_HELDOUT_SPLIT selects the split and EI_HELDOUT_SCORE_CHANNELS
    the channels (default both)."""
    import polars as pl
    _require_model()
    split = os.environ.get("EI_HELDOUT_SPLIT", "main")
    channels = tuple(os.environ.get("EI_HELDOUT_SCORE_CHANNELS",
                                    "USER TOOL").split())
    items = load_split(cfg, split)
    by_idx, by_cand = _index(items)
    _manifest(cfg, f"uscore-{split}")
    llm = _llm()
    tok = llm.get_tokenizer()
    plans = _u_plans(cfg, items, channels=channels)
    out = out_dir(cfg)
    out.mkdir(parents=True, exist_ok=True)
    # No-evidence baseline: the G prompt in the same terse style as the U
    # prompts, so the prior side and the evidence side of the fit share one
    # instruction context. `support_score` keeps the working-style G prompt used by
    # the support analyses. A style mismatch between the two sides would
    # attenuate the fitted prior weight.
    f0 = out / f"uscore-{split}-none.parquet"
    if not f0.exists():
        g_by_item = {int(p.spec["item"]): p for p in _g_plans(cfg, items)}
        prompts, meta = [], []
        for it in items:
            base = _render_plan(cfg, tok, g_by_item[it.idx], by_idx, by_cand,
                                "terse")
            for cid, value in [("truth", it.truth)] + [(c.cid, c.value)
                                                        for c in it.candidates]:
                ids, plen = _cont_tokens(tok, base, f"Answer: {value}")
                prompts.append({"prompt_token_ids": ids})
                meta.append((it.domain, str(it.idx), cid, value, plen, len(ids)))
        outs = llm.generate(prompts, _sampling(
            temperature=0.0, max_tokens=1, prompt_logprobs=0))
        rows = []
        for (domain, iid, cid, value, plen, tot), o in zip(meta, outs):
            plps = o.prompt_logprobs or []
            lps = []
            for pos in range(plen, tot):
                t_id = o.prompt_token_ids[pos]
                lp = plps[pos]
                lps.append(float(lp[t_id].logprob) if lp and t_id in lp else None)
            rows.append(dict(domain=domain, item=iid, candidate_id=cid,
                             condition=None, channel=None, format=None,
                             target="none", value=value, n_tokens=len(lps),
                             seq_logprob=sum(x for x in lps if x is not None)
                             if lps else None, token_logprobs=lps))
        pl.DataFrame(rows, infer_schema_length=None).write_parquet(f0)
        print(f"[uscore none] {len(rows)} baseline targets scored ({split})",
              flush=True)
    n_chunks = CHUNKS["u"]
    for ci, pp in enumerate(_chunks(plans, n_chunks)):
        f = out / f"uscore-{split}-{ci}.parquet"
        if f.exists():
            print(f"[skip] {f.name}", flush=True)
            continue
        prompts, meta = [], []
        for plan in pp:
            base = _render_plan(cfg, tok, plan, by_idx, by_cand, "terse")
            sp = plan.spec
            shown, truth = sp["shown"], sp["truth"]
            targets = [("shown", shown)]
            if truth != shown:
                targets.append(("truth", truth))
            for kind, value in targets:
                ids, plen = _cont_tokens(tok, base, f"Answer: {value}")
                prompts.append({"prompt_token_ids": ids})
                meta.append((sp, kind, value, plen, len(ids)))
        outs = llm.generate(prompts, _sampling(
            temperature=0.0, max_tokens=1, prompt_logprobs=0))
        rows = []
        for (sp, kind, value, plen, tot), o in zip(meta, outs):
            plps = o.prompt_logprobs or []
            lps = []
            for pos in range(plen, tot):
                t_id = o.prompt_token_ids[pos]
                lp = plps[pos]
                lps.append(float(lp[t_id].logprob)
                           if lp and t_id in lp else None)
            rows.append(dict(domain=sp["domain"], item=sp["item"],
                             candidate_id=sp["candidate_id"],
                             condition=sp["condition"], channel=sp["channel"],
                             format=sp["format"], target=kind, value=value,
                             n_tokens=len(lps),
                             seq_logprob=sum(x for x in lps if x is not None)
                             if lps else None,
                             token_logprobs=lps))
        pl.DataFrame(rows, infer_schema_length=None).write_parquet(f)
        print(f"[uscore {ci}] {len(rows)} targets scored ({split})",
              flush=True)


# Parse-rate floor of the report stage: in every (stage, domain) cell of the
# calibration files, the share of replies below the token cap whose status
# is none or ambiguous is at most this. Replies that were read but are
# malformed (statuses bad-alphabet, wrong-arity, wrong-unit) are outcomes
# and are not counted. `stage_report` exits with status 1 when a cell is
# above it.
UNREADABLE_MAX = 0.05
_UNREADABLE = ("none", "ambiguous")


def report_cells(out: Path) -> dict:
    """Per (stage, domain) cell: trial count, at-cap count, unreadable
    replies below the cap, and label tallies. Cells are never pooled across
    domains or stages."""
    import polars as pl
    files = [f for f in sorted(out.glob("*.parquet"))
             if not f.name.endswith(".replay.parquet")]
    if not files:
        raise SystemExit(f"no parquets under {out}")
    rep: dict = {}
    for f in files:
        # Where the replay stage has written labels beside the trial file,
        # those labels are read.
        replayed = f.with_name(f.stem + ".replay.parquet")
        df = pl.read_parquet(replayed if replayed.exists() else f)
        if "status" not in df.columns:
            continue                      # score files hold no trials
        stage = f.stem.rsplit("-", 1)[0]
        for (dom,), grp in df.group_by("domain"):
            e = rep.setdefault(f"{stage}|{dom}", Counter())
            e["n"] += grp.height
            unread = grp["status"].is_in(_UNREADABLE)
            if "at_cap" in grp.columns:
                e["at_cap"] += int(grp["at_cap"].sum())
                e["unreadable_below_cap"] += int(
                    (unread & ~grp["at_cap"]).sum())
            else:
                e["unreadable_below_cap"] += int(unread.sum())
            for lab, cnt in Counter(grp["label"].to_list()).items():
                e[f"label:{lab}"] += cnt
    return {k: dict(v) for k, v in sorted(rep.items())}


def stage_report(cfg: DomainConfig):
    """Write report.json, print parse health per cell, and exit with status
    1 if the unreadable share of any calibration cell exceeds
    UNREADABLE_MAX."""
    out = out_dir(cfg)
    rep = report_cells(out)
    (out / "report.json").write_text(json.dumps(rep, indent=1))
    above = []
    for k, v in rep.items():
        rate = v.get("unreadable_below_cap", 0) / max(v["n"], 1)
        line = (f"{k:36s} n={v['n']:5d} "
                f"unreadable<cap={v.get('unreadable_below_cap', 0):4d} "
                f"({rate:.3f}) at_cap={v.get('at_cap', 0):4d}")
        if k.startswith("calib") and rate > UNREADABLE_MAX:
            above.append(k)
            line += f"   << unreadable share above {UNREADABLE_MAX}"
        print(line, flush=True)
    if above:
        print(f"unreadable share above {UNREADABLE_MAX} in {len(above)} "
              f"calibration cell(s): {above}",
              flush=True)
        sys.exit(1)


def stage_replay(cfg: DomainConfig):
    """Label every stored trial again from its raw reply with the domain's
    parser and write `<stem>.replay.parquet` beside each trial file. The
    trial files are not modified. `report` and heldout_analyze.py read these
    labels where they exist."""
    import polars as pl
    out = out_dir(cfg)
    by_item: dict = {}
    for split in ("calibration", "main"):
        try:
            for it in load_split(cfg, split):
                by_item[str(it.idx)] = it
        except RuntimeError:
            continue                      # split not persisted yet
    files = [f for f in sorted(out.glob("*.parquet"))
             if not f.name.endswith(".replay.parquet")]
    total = 0
    for f in files:
        df = pl.read_parquet(f)
        if "status" not in df.columns or "raw" not in df.columns:
            continue
        rows = df.to_dicts()
        new_status, new_label = [], []
        for r in rows:
            it = by_item[str(r["item"])]
            ctx = {"truth": it.truth, "shown": r.get("shown"),
                   **orch._witness_ctx(it)}
            if r["task"] == "C":
                cand = next(c for c in it.candidates
                            if c.cid == r["candidate_id"])
                ctx["gold"] = bool(cand.correct)
            spec = {"domain": r["domain"], "task": r["task"],
                    "probe": r.get("probe")}
            status, label = orch._classify(spec, ctx, r["raw"])
            total += 1
            new_status.append(status)
            new_label.append(label)
        df = df.with_columns(pl.Series("status", new_status),
                             pl.Series("label", new_label),
                             pl.lit(True).alias("replayed"))
        df.write_parquet(f.with_name(f.stem + ".replay.parquet"))
    print(f"[replay] {total} trials labelled", flush=True)


STAGES = {"corpus": stage_corpus, "smoke": stage_smoke,
          "usmoke": stage_usmoke, "calibrate": stage_calibrate,
          "campaign": stage_campaign, "uwork": stage_uwork,
          "support_score": stage_support_score, "uscore": stage_uscore,
          "replay": stage_replay, "report": stage_report}


def main(cfg: DomainConfig):
    """Run the stage named by the first command-line argument."""
    assert sys.argv[1:] and sys.argv[1] in STAGES, \
        f"usage: {Path(sys.argv[0]).name} {{{'|'.join(STAGES)}}}"
    STAGES[sys.argv[1]](cfg)

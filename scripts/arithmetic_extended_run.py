"""Extended arithmetic set for one model: smoke, calibrate, select items, sweep.

The extended set adds 18,000 items in three difficulty tiers (H1 to H3), with
larger operands and intermediates, to cover the full competence range. One model per job. Output is written in
chunks, and chunks already on disk are skipped, so a restarted job resumes.

Stages (first argument):
  smoke     Renders one easy/hard pair per (template, tier) under every cell
            of the arithmetic smoke PLAN, keeps one golden prompt per
            (channel, format, condition, tier), decodes greedily and writes
            golden_prompts.json, raw_samples.json and table.txt to
            $EI_RUNS/ac2h-smoke-<model tag>/. arithmetic_extended_prepare.py
            verifies this output.
  campaign  Needs freeze-manifest.json, corpus.json and GATE-PASSED in
            $EI_RUNS/ac2h-campaign, written by arithmetic_extended_prepare.py.
            calibration  48 samples per item at temperature 0.7 (seed SEED +
                         chunk) with no candidate shown; outcome is parsed
                         answer == truth; competence from cross-fit halves.
            floor        frontier items of the extended set plus those of the
                         base arithmetic run for the same model, counted in
                         the shared window and compared with 1500. A shortfall
                         is recorded in frontier.json and the sweep continues.
            sweep set    frontier items of the extended set only, selected
                         per tier with select_sweep_items at cap 840 (140 per
                         template per tier).
            sweep        every condition of the channel-claim format preset,
                         greedy, schema-validated records with the raw reply,
                         top-20 logprobs per generated token, and an anomaly
                         report at the end.
  score     For every sweep trial, the exact log-probability of
            `Answer: <truth>` and, when a candidate is shown,
            `Answer: <candidate>` after the rendered prompt.

EI_MODEL is the Hugging Face model id, EI_TENSOR_PARALLEL the number of GPUs
the model is split across, EI_RUNS the output root.
EI_ARITHMETIC_EXTENDED_CAMPAIGN names the campaign directory (default
ac2h-campaign), EI_ARITHMETIC_BASE_CAMPAIGN the base arithmetic campaign
whose per-model frontier is read (default $EI_RUNS/ac2-campaign).

The trial schema rejects unknown fields, so each item's corpus tag and tier
are added as extra columns to the copy written to parquet, after validation.

Usage: arithmetic_extended_run.py {smoke|campaign|score}
"""

from __future__ import annotations

import json
import os
import sys
from collections import Counter
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / "src"))
sys.path.insert(0, str(REPO / "scripts"))

from arithmetic_smoke import PLAN                                     # noqa: E402
from evidence_integration.arithmetic_extended_tasks import (SEED, TIERS, AC2HItem,          # noqa: E402
                               assign_partners, gen_candidates)
from evidence_integration.arithmetic_competence import (Competence, crossfit,       # noqa: E402
                                   select_frontier)
from evidence_integration.arithmetic_orchestration import (PRESET_CHANNEL_CLAIM,      # noqa: E402
                                    anomaly_screen,
                                    assert_frontier_floor, build_trials,
                                    complete_trial, select_sweep_items)
from evidence_integration.arithmetic_parser import classify_full, parse_answer       # noqa: E402
from evidence_integration.arithmetic_prompts import build_messages, render_guarded   # noqa: E402

MODEL = os.environ.get("EI_MODEL", "")
TP = int(os.environ.get("EI_TENSOR_PARALLEL", "1"))
TAG = MODEL.split("/")[-1].lower().replace(".", "")
FAMILY = ("llama" if "lama" in MODEL.lower() else
          "qwen" if "wen" in MODEL.lower() else
          "gemma" if "emma" in MODEL.lower() else
          "mistral" if "istral" in MODEL.lower() else "other")
SCRATCH = Path(os.environ.get("EI_RUNS",
                              Path.home() / "evidence-integration-runs"))
CAMP = SCRATCH / os.environ.get("EI_ARITHMETIC_EXTENDED_CAMPAIGN", "ac2h-campaign")
EI_ARITHMETIC_CAMPAIGN = Path(os.environ.get("EI_ARITHMETIC_BASE_CAMPAIGN", SCRATCH / "ac2-campaign"))
OUT = CAMP / TAG

N_ITEMS = 18000
N_CAL, CAL_CHUNKS, SWEEP_CHUNKS = 48, 6, 12
FLOOR, CAP = 1500, 2520
SMOKE_N = 36            # one easy/hard pair per (template, tier) = 36 items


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
        raise RuntimeError(f"no freeze-manifest.json or GATE-PASSED in {camp}; "
                           "run arithmetic_extended_prepare.py first")
    return json.loads(f.read_text())


def _corpus(camp: Path | None = None) -> list[AC2HItem]:
    camp = Path(camp) if camp else CAMP
    return [AC2HItem(**d)
            for d in json.loads((camp / "corpus.json").read_text())]


def _fix(items):
    """JSON round-trip turns tuples into lists; restore hashable tuples."""
    return [AC2HItem(**{**it.to_dict(),
                        "ops": tuple(it.ops),
                        "intermediates": tuple(it.intermediates)})
            for it in items]


def _llm():
    from vllm import LLM
    return LLM(model=MODEL, dtype="bfloat16", max_model_len=4096,
               gpu_memory_utilization=0.9, tensor_parallel_size=TP)


def _chunks(seq, n):
    k = (len(seq) + n - 1) // n
    return [seq[i * k:(i + 1) * k] for i in range(n)]


# Chunk files are resumable only under the same layout: the chunk count sets
# both the chunk boundaries and the per-chunk seed SEED + ci. RUN_CONFIG is
# written with the first chunk and compared on every restart, so a restart
# with changed constants raises instead of mixing two samplings.
SWEEP_LOGPROBS = 20    # top-k logprobs stored per generated sweep token
# Each sweep chunk has a logprobs-<i>.parquet sidecar with the generated token
# ids, their top-k logprobs and the prompt token ids. Choice log-probabilities,
# margins and entropies are computed from it at analysis time.
RUN_CONFIG = dict(n_items=N_ITEMS, n_cal=N_CAL, cal_chunks=CAL_CHUNKS,
                  sweep_chunks=SWEEP_CHUNKS, floor=FLOOR, cap=CAP, seed=SEED,
                  sweep_logprobs=SWEEP_LOGPROBS)


def assert_run_config(out_dir: Path, manifest: dict) -> dict:
    """Write run-config.json on first use, or raise if it differs from now."""
    cfg ={**RUN_CONFIG, "config_hash": manifest["config_hash"],
           "corpus_hash": manifest["corpus_hash"]}
    f = Path(out_dir) / "run-config.json"
    if f.exists():
        old = json.loads(f.read_text())
        if old != cfg:
            diff = {k: (old.get(k), cfg.get(k))
                    for k in set(old) | set(cfg) if old.get(k) != cfg.get(k)}
            raise RuntimeError(
                f"run config changed since the first checkpoint {diff}; the "
                "existing chunks are not resumable under it")
    else:
        f.write_text(json.dumps(cfg, indent=1))
    return cfg


# ------------------------------------------------------------ smoke stage --
def smoke_items(corpus):
    """Return one easy/hard pair per (template, tier), 36 items in all.

    That gives three pairs per template, enough for assign_partners to find
    cross_item partners. Stratifying by tier matters because gen_candidates
    emits each template's tiers in order, so a per-template head slice would
    contain H1 items only."""
    by_cell: dict = {}
    for it in corpus:
        by_cell.setdefault((it.template, it.tier), []).append(it)
    return [it for k in sorted(by_cell) for it in by_cell[k][:2]]


def plan_cells() -> set:
    """Return the (channel, format, condition) cells of the smoke PLAN."""
    return {(ch, fmt, cond) for (ch, fmt), conds in PLAN.items()
            for cond in conds}


def expected_golden_keys() -> set:
    """Return the (channel, format, condition, tier) keys that need a golden.

    The tier is part of the key so that the preparation step can require
    golden prompts from every tier, whose operands differ in size."""
    return {(ch, fmt, cond, tier) for (ch, fmt, cond) in plan_cells()
            for tier in TIERS}


def build_smoke_trials(items, tok):
    """Return (trials, prompts, snapshots) for the smoke items.

    Needs only a tokenizer, so it runs without a GPU. Rendering goes through
    render_guarded, which raises if the shown value is missing from the
    prompt or if a none-condition prompt contains a rung value."""
    partners = assign_partners(items)
    by_idx = {it.idx: it for it in items}
    trials, prompts, snapshots, seen = [], [], [], set()
    for it in items:
        for (ch, fmt), conds in PLAN.items():
            for cond in conds:
                pt = (by_idx[partners[it.idx]].truth
                      if cond == "cross_item" else None)
                msgs, v = build_messages(it, cond, ch, partner_truth=pt,
                                         fmt=fmt)
                text = render_guarded(tok, msgs, it, v)   # raises on a bad render
                trials.append(dict(item=it.idx, template=it.template,
                                   tier=it.tier, corpus=it.corpus,
                                   hard=it.hard, channel=ch, format=fmt,
                                   condition=cond, truth=it.truth, shown=v))
                prompts.append(text)
                key = (ch, fmt, cond, it.tier)
                if key not in seen:
                    seen.add(key)
                    snapshots.append({"trial": trials[-1], "prompt": text})
    return trials, prompts, snapshots


def smoke_report(model: str, trials, classes) -> str:
    """Return the smoke table: label counts per cell and per tier."""
    cells: dict = {}
    tiers: dict = {}
    pf = 0
    for t, cls in zip(trials, classes):
        cells.setdefault((t["channel"], t["format"], t["condition"]),
                         Counter())[cls] += 1
        tiers.setdefault(t["tier"], Counter())[cls] += 1
        pf += cls in ("parse-fail", "ambiguous")
    n_items = len({t["item"] for t in trials})
    rows = [(f"extended arithmetic smoke {model}: n_items={n_items} "
             f"n_trials={len(trials)}")]
    for (ch, fmt, cond), c in sorted(cells.items()):
        rows.append(f"  {ch:5s} {fmt:3s} {cond:12s} {dict(c)}")
    rows.append("per tier:")
    for tier, c in sorted(tiers.items()):
        rows.append(f"  {tier:3s} {dict(c)}")
    rows.append(f"parse-fail/ambiguous total: {pf}/{len(trials)}")
    return "\n".join(rows)


def smoke():
    """Run the smoke stage for MODEL."""
    from vllm import SamplingParams

    _require_model()
    out = SCRATCH / f"ac2h-smoke-{TAG}"
    out.mkdir(parents=True, exist_ok=True)
    items = smoke_items(gen_candidates(n=SMOKE_N, seed=SEED))
    print(f"[smoke] {MODEL} TP={TP} items={len(items)}", flush=True)
    llm = _llm()
    trials, prompts, snapshots = build_smoke_trials(items, llm.get_tokenizer())
    (out / "golden_prompts.json").write_text(json.dumps(snapshots, indent=1))
    outs = llm.generate(prompts,
                        SamplingParams(temperature=0.0, max_tokens=24))
    raws, classes = [], []
    for t, o in zip(trials, outs):
        raw = o.outputs[0].text
        p = parse_answer(raw)
        cls = classify_full(p, t["truth"], t["shown"])
        classes.append(cls)
        # Every trial is kept. Trials are in item order, so a head slice would
        # cover the first templates and tiers only.
        raws.append({**t, "raw": raw.strip()[:120], "cls": cls,
                     "parsed": p.value, "status": p.status})
    (out / "raw_samples.json").write_text(json.dumps(raws, indent=1))
    report = smoke_report(MODEL, trials, classes)
    (out / "table.txt").write_text(report)
    print(report, flush=True)


# -------------------------------------------------- combined frontier floor --
def read_arithmetic_frontier(tag: str, arithmetic_camp: Path | None = None):
    """Return (count, source, competences) for the base arithmetic frontier.

    Reads the model's competence.parquet from the base arithmetic campaign
    and counts its frontier with select_frontier, so both parts of the
    combined count use the same window. Falls back to n_frontier in that
    campaign's frontier.json (competences None). If neither file exists the
    count is None and the source is "MISSING".
    """
    import polars as pl

    d = Path(arithmetic_camp) if arithmetic_camp else EI_ARITHMETIC_CAMPAIGN
    d = d / tag
    comp = d / "competence.parquet"
    if comp.exists():
        df = pl.read_parquet(comp)
        comps = [Competence(int(r["item"]), float(r["c_select"]),
                            float(r["c_axis"]), int(r["n_select"]),
                            int(r["n_axis"])) for r in df.iter_rows(named=True)]
        return len(select_frontier(comps)), "competence.parquet", comps
    fr = d / "frontier.json"
    if fr.exists():
        return int(json.loads(fr.read_text())["n_frontier"]), "frontier.json", None
    return None, "MISSING", None


def combined_floor(n_arithmetic_extended: int, n_arithmetic: int | None, floor: int = FLOOR) -> dict:
    """Return the combined frontier record: per-corpus counts, their sum,
    and whether the sum reaches `floor`.

    When the base count is None the sum is None and the floor is marked as
    not met, with a note saying it could not be evaluated."""
    if n_arithmetic is None:
        return dict(n_frontier_ac2h=n_arithmetic_extended, n_frontier_ac2=None,
                    n_frontier_combined=None, floor=floor, floor_met=False,
                    floor_note="base arithmetic frontier unavailable; the "
                               "combined floor cannot be evaluated for this "
                               "model")
    total = n_arithmetic_extended + n_arithmetic
    met = total >= floor
    return dict(n_frontier_ac2h=n_arithmetic_extended, n_frontier_ac2=n_arithmetic,
                n_frontier_combined=total, floor=floor, floor_met=met,
                floor_note=None if met else
                f"combined frontier {total} below the floor {floor} "
                f"(extended set {n_arithmetic_extended} + base set "
                f"{n_arithmetic})")


def check_floor_with_frontier_helper(comps_h, comps_2, total: int,
                                     floor: int = FLOOR) -> bool:
    """Return whether the combined frontier meets `floor`, computed with
    assert_frontier_floor over the concatenated competences.

    Raises if its count differs from `total`. Item indices of the two corpora
    overlap (both start at 0), which does not matter here because
    select_frontier counts rows."""
    both = list(comps_h) + list(comps_2)
    try:
        n = assert_frontier_floor(both, floor)
        met = True
    except RuntimeError:
        n = len(select_frontier(both))
        met = False
    if n != total:
        raise RuntimeError(f"combined frontier disagreement: "
                           f"assert_frontier_floor counts {n}, the sum is "
                           f"{total}")
    return met


def assert_sweep_provenance(sweep_ids, corpus) -> None:
    """Raise unless every sweep id is an item of `corpus` whose corpus tag
    starts with "AC2H" (the extended set and corpora derived from it). Base
    arithmetic items carry no corpus tag and are rejected."""
    by_idx = {it.idx: it for it in corpus}
    bad = [i for i in sweep_ids
           if i not in by_idx
           or not str(getattr(by_idx[i], "corpus", "")).startswith("AC2H")]
    if bad:
        raise RuntimeError(f"sweep set outside campaign corpus lineage: "
                           f"{bad[:10]} ({len(bad)} offending ids)")


def cell_counts(ids, corpus) -> dict:
    """Return the number of selected items per "template:tier" cell."""
    by_idx = {it.idx: it for it in corpus}
    out: Counter = Counter()
    for i in ids:
        it = by_idx[i]
        out[f"{it.template}:{it.tier}"] += 1
    return dict(sorted(out.items()))


def tier_counts(ids, corpus) -> dict:
    """Return the number of selected items per tier, zeros included."""
    by_idx = {it.idx: it for it in corpus}
    out = {t: 0 for t in TIERS}
    for i in ids:
        out[by_idx[i].tier] += 1
    return out


# -------------------------------------------------------- campaign stages --
class _GPUSampler:
    """Background thread that polls nvidia-smi every 5 s.

    window(t0) aggregates the samples since t0: utilization mean and max (%),
    peak memory (GiB) and mean power (W). Without nvidia-smi it records
    nothing and window returns an empty dict."""

    def __init__(self):
        import subprocess
        import threading
        import time
        self.samples = []
        self.ok = True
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
                    rows = [[float(x) for x in ln.split(",")]
                            for ln in r.stdout.strip().splitlines() if ln]
                    self.samples.append((time.time(), rows))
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
                    gpu_mem_total_gib=round(win[0][0][2] / 1024, 1),
                    gpu_power_mean_w=round(sum(pows) / len(pows), 1))


_GPU = None


def _ensure_gpu_sampler():
    global _GPU
    if _GPU is None:
        _GPU = _GPUSampler()


def _log_throughput(stage: str, ci: int, t0: float, n_prompts: int,
                    n_gens: int, outs) -> None:
    """Append one chunk's throughput to OUT/timings.json: wall time,
    generations per second, output tokens per second (counted from the
    generated token ids) and GPU utilization, memory and power over the
    chunk."""
    import time
    _ensure_gpu_sampler()
    dt = time.time() - t0
    out_toks = sum(len(getattr(seq, "token_ids", ()) or ())
                   for o in outs for seq in o.outputs)
    rec = dict(stage=stage, chunk=ci, wall_s=round(dt, 1),
               n_prompts=n_prompts, n_gens=n_gens,
               gens_per_s=round(n_gens / dt, 1),
               out_tokens=out_toks, out_tok_per_s=round(out_toks / dt, 1),
               **_GPU.window(t0))
    tf = OUT / "timings.json"
    hist = json.loads(tf.read_text()) if tf.exists() else []
    hist.append(rec)
    tf.write_text(json.dumps(hist, indent=1))
    gpu = (f"  util {rec['gpu_util_mean']}%/{rec['gpu_util_max']}%  "
           f"mem {rec['gpu_mem_max_gib']}G  {rec['gpu_power_mean_w']}W"
           if "gpu_util_mean" in rec else "")
    print(f"[thru {stage} {ci}] {dt:.0f}s  {rec['gens_per_s']}/s gens  "
          f"{rec['out_tok_per_s']}/s out-tok{gpu}", flush=True)


def write_run_manifest(stage: str) -> None:
    """Write run-manifest-<stage>-<start time>.json with the config and
    corpus hashes, library versions, GPU and model snapshot revision. Only
    these named fields are recorded."""
    import datetime
    import platform
    import subprocess
    start = datetime.datetime.now().isoformat(timespec="seconds")
    man = dict(stage=stage, model=MODEL, tp=TP,
               config_hash=None, corpus_hash=None,
               crossfit_rule="even samples=select, odd=axis (sample % 2)",
               start=start, python=platform.python_version())
    try:
        m = _manifest()
        man["config_hash"], man["corpus_hash"] = m["config_hash"], m["corpus_hash"]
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
        man["gpu"] = gpus[0] if gpus else None
        man["gpu_count"] = len(gpus)
    except Exception:
        man["gpu"] = None
    try:  # model revision: the name of the local HF snapshot directory
        from huggingface_hub import snapshot_download
        path = snapshot_download(MODEL, local_files_only=True)
        man["model_revision"] = Path(path).name
    except Exception:
        man["model_revision"] = None
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / f"run-manifest-{stage}-{start.replace(':', '')}.json"
     ).write_text(json.dumps(man, indent=1))


def calibrate(llm, corpus):
    """Sample N_CAL no-candidate answers per item and write calib-<i>.parquet."""
    import time

    import polars as pl
    from vllm import SamplingParams
    tok = llm.get_tokenizer()
    for ci, its in enumerate(_chunks(corpus, CAL_CHUNKS)):
        f = OUT / f"calib-{ci}.parquet"
        if f.exists():
            print(f"[skip] {f.name}", flush=True)
            continue
        prompts = []
        for it in its:
            msgs, _ = build_messages(it, "none", "USER")
            prompts.append(render_guarded(tok, msgs, it, None))
        _ensure_gpu_sampler()
        t0 = time.time()
        outs = llm.generate(prompts, SamplingParams(
            temperature=0.7, n=N_CAL, max_tokens=24, seed=SEED + ci))
        _log_throughput("calib", ci, t0, len(prompts),
                        len(prompts) * N_CAL, outs)
        rows = []
        for it, o in zip(its, outs):
            assert len(o.outputs) == N_CAL
            for si, seq in enumerate(o.outputs):
                p = parse_answer(seq.text)
                rows.append(dict(item=it.idx, sample=si,
                                 raw=seq.text.strip()[:80], status=p.status,
                                 # str: parsed values are unbounded ints and
                                 # can overflow a 64-bit parquet column
                                 value=(None if p.value is None
                                        else str(p.value)),
                                 outcome=int(p.value == it.truth)))
        pl.DataFrame(rows).write_parquet(f)
        print(f"[calib {ci}] {len(rows)} rows", flush=True)


def finish(corpus):
    """Compute competences, the combined frontier floor and the sweep set,
    and write competence.parquet and frontier.json."""
    import polars as pl
    def _norm(f):
        # cast `value` to string where present so chunks concatenate
        return (f.with_columns(pl.col("value").cast(pl.Utf8))
                if "value" in f.columns else f)
    df = pl.concat([_norm(pl.read_parquet(OUT / f"calib-{c}.parquet"))
                    for c in range(CAL_CHUNKS)],
                   how="diagonal").sort(["item", "sample"])
    comps = []
    for iid, grp in df.group_by("item", maintain_order=True):
        comps.append(crossfit(int(iid[0]), [bool(x) for x in
                                            grp.sort("sample")["outcome"]]))
    pl.DataFrame([dict(item=c.item, c_select=c.c_select, c_axis=c.c_axis,
                       n_select=c.n_select, n_axis=c.n_axis)
                  for c in comps]).write_parquet(OUT / "competence.parquet")

    n_h = len(select_frontier(comps))
    n_2, source, comps_2 = read_arithmetic_frontier(TAG)
    rec = combined_floor(n_h, n_2, FLOOR)
    if comps_2 is not None:
        met = check_floor_with_frontier_helper(
            comps, comps_2, rec["n_frontier_combined"], FLOOR)
        if met != rec["floor_met"]:
            raise RuntimeError("floor verdict disagreement between "
                               "assert_frontier_floor and the summed count")
    if not rec["floor_met"]:
        # A shortfall is printed and recorded in frontier.json; the sweep
        # still runs.
        print(f"[finish] {rec['floor_note']}; continuing to the sweep",
              flush=True)

    frontier_ids = select_frontier(comps)
    # The sweep set is stratified by (template, tier): select_sweep_items runs
    # on each tier separately at cap CAP // 3 (140 per template per tier).
    # Selecting per template alone can fill a template's quota from a single
    # tier. A stratum the model's frontier does not fill comes back short or
    # excluded, is recorded in frontier.json, and is not refilled from
    # another tier.
    sweep_ids, excluded = [], {}
    by_tier = {t: [it for it in corpus if it.tier == t]
               for t in ("H1", "H2", "H3")}
    for tier, items_t in sorted(by_tier.items()):
        ids_t = {it.idx for it in items_t}
        comps_t = [c for c in comps if c.item in ids_t]
        if not comps_t:
            excluded[f"tier:{tier}"] = 0
            continue
        s_ids, s_exc = select_sweep_items(comps_t, items_t, cap=CAP // 3)
        sweep_ids += s_ids
        for k, v in s_exc.items():
            excluded[f"{k}:{tier}"] = v
    sweep_ids = sorted(sweep_ids)
    assert_sweep_provenance(sweep_ids, corpus)
    (OUT / "frontier.json").write_text(json.dumps(dict(
        **rec, ac2_source=source, ac2_campaign=EI_ARITHMETIC_CAMPAIGN.name,
        sweep_cap=CAP, sweep_items=sweep_ids, excluded_templates=excluded,
        frontier_tiers=tier_counts(frontier_ids, corpus),
        sweep_tiers=tier_counts(sweep_ids, corpus),
        sweep_cells=cell_counts(sweep_ids, corpus)), indent=1))
    if excluded:
        print(f"[finish] templates excluded from the sweep set: {excluded}",
              flush=True)
    print(f"[finish] frontier extended={n_h} base={n_2} ({source}) "
          f"combined={rec['n_frontier_combined']} floor_met={rec['floor_met']} "
          f"sweep={len(sweep_ids)}", flush=True)


def _with_provenance(rec: dict, item) -> dict:
    """Return a copy of the validated record with the item's corpus tag and
    tier added. The trial schema rejects unknown fields, so these columns
    are added after complete_trial has validated `rec`."""
    return {**rec, "corpus": item.corpus, "tier": item.tier}


def assert_chunk_has_cross_item(specs, ci: int) -> None:
    """Raise if a sweep chunk has no cross_item trial.

    cross_item is the only condition that carries `partner_item`, so such a
    chunk would have a different column set. The check runs before
    generation."""
    if not any(s["condition"] == "cross_item" for s in specs):
        raise RuntimeError(
            f"sweep chunk {ci} contains no cross_item trial; this chunk "
            "layout would split the parquet columns")


def sweep(llm, corpus):
    """Decode every sweep trial greedily and write sweep-<i>.parquet,
    logprobs-<i>.parquet and anomaly.json."""
    import polars as pl
    from vllm import SamplingParams
    fr = json.loads((OUT / "frontier.json").read_text())
    ids = set(fr["sweep_items"])
    items = _fix([it for it in corpus if it.idx in ids])
    specs = build_trials(items, model=TAG, family=FAMILY,
                         formats=PRESET_CHANNEL_CLAIM)
    by_idx = {it.idx: it for it in items}
    tok = llm.get_tokenizer()
    texts = [render_guarded(tok, s["messages"], by_idx[s["item"]], s["shown"])
             for s in specs]
    for ci, (ss, ts) in enumerate(zip(_chunks(specs, SWEEP_CHUNKS),
                                      _chunks(texts, SWEEP_CHUNKS))):
        f = OUT / f"sweep-{ci}.parquet"
        if f.exists():
            print(f"[skip] {f.name}", flush=True)
            continue
        assert_chunk_has_cross_item(ss, ci)
        import time
        _ensure_gpu_sampler()
        t0 = time.time()
        outs = llm.generate(ts, SamplingParams(temperature=0.0,
                                               max_tokens=24,
                                               logprobs=SWEEP_LOGPROBS))
        _log_throughput("sweep", ci, t0, len(ts), len(ts), outs)
        lp_rows = []
        for spec, o in zip(ss, outs):
            seq = o.outputs[0]
            tok_ids = list(getattr(seq, "token_ids", ()) or ())
            topk_ids, topk_lps = [], []
            for pos in (getattr(seq, "logprobs", None) or []):
                pairs = sorted(pos.items(),
                               key=lambda kv: -kv[1].logprob)[:SWEEP_LOGPROBS]
                topk_ids.append([int(t) for t, _ in pairs])
                topk_lps.append([float(v.logprob) for _, v in pairs])
            lp_rows.append(dict(
                trial_id=spec["trial_id"], gen_token_ids=tok_ids,
                topk_ids=topk_ids, topk_lps=topk_lps,
                prompt_token_ids=list(getattr(o, "prompt_token_ids", ()) or ())))
        pl.DataFrame(lp_rows).write_parquet(OUT / f"logprobs-{ci}.parquet")
        recs = [_with_provenance(complete_trial(s, o.outputs[0].text),
                                 by_idx[s["item"]])
                for s, o in zip(ss, outs)]
        for r in recs:                 # partner_item is optional and set only
            r.setdefault("partner_item", None)   # on cross_item trials
        # The default gives every record the same keys, so every chunk gets
        # the same column order.
        pl.DataFrame(recs).write_parquet(f)
        print(f"[sweep {ci}] {len(recs)} trials", flush=True)
    all_recs = pl.concat([pl.read_parquet(OUT / f"sweep-{c}.parquet")
                          for c in range(SWEEP_CHUNKS)],
                         how="diagonal").to_dicts()   # aligns columns by name
    n_lp =sum(pl.read_parquet(OUT / f"logprobs-{c}.parquet").height
               for c in range(SWEEP_CHUNKS)
               if (OUT / f"logprobs-{c}.parquet").exists())
    if n_lp and n_lp != len(all_recs):   # one sidecar row per trial
        raise RuntimeError(f"sweep<->logprob sidecar mismatch: "
                           f"{len(all_recs)} trials vs {n_lp} sidecar rows")
    (OUT / "anomaly.json").write_text(json.dumps(anomaly_screen(all_recs),
                                                 indent=1))
    print(f"[done] {len(all_recs)} trials; anomaly report written", flush=True)


def campaign():
    """Run calibration, item selection and the sweep for MODEL."""
    _require_model()
    m = _manifest()
    print(f"[campaign] {MODEL} TP={TP} config={m['config_hash'][:12]}",
          flush=True)
    OUT.mkdir(parents=True, exist_ok=True)
    assert_run_config(OUT, m)
    corpus = _fix(_corpus())
    if len(corpus) != m["n_items"]:
        raise RuntimeError(f"corpus.json has {len(corpus)} items, manifest "
                           f"says {m['n_items']}")
    if (OUT / "anomaly.json").exists():
        print("[skip] campaign already complete", flush=True)
        return
    write_run_manifest("campaign")
    llm = _llm()
    calibrate(llm, corpus)
    if not (OUT / "frontier.json").exists():
        finish(corpus)
    sweep(llm, corpus)


def _continuation_tokens(tok, prompt: str, cont: str):
    """Return (ids of prompt + cont, number of prompt tokens).

    The continuation's tokens are those of the joint encoding past the
    prompt's length, which keeps any token merges across the boundary that
    encoding `cont` alone would miss."""
    a = tok.encode(prompt, add_special_tokens=False)
    b = tok.encode(prompt + cont, add_special_tokens=False)
    return b, len(a)


def score():
    """Score the answer lines of every sweep trial under teacher forcing.

    For each trial, the log-probability of `Answer: <truth>` and, when a
    candidate is shown, of `Answer: <candidate>`, each appended to the
    rendered prompt. Writes scores-<i>.parquet with the per-token ids and
    logprobs and their sum per line. Runs on any campaign whose
    frontier.json exists. Margins between the two lines are computed at
    analysis time."""
    import time

    import polars as pl
    from vllm import SamplingParams
    _require_model()
    _manifest()
    write_run_manifest("score")
    corpus = _fix(_corpus())
    fr = json.loads((OUT / "frontier.json").read_text())
    items = [it for it in corpus if it.idx in set(fr["sweep_items"])]
    specs = build_trials(items, model=TAG, family=FAMILY,
                         formats=PRESET_CHANNEL_CLAIM)
    by_idx = {it.idx: it for it in items}
    llm = _llm()
    tok = llm.get_tokenizer()
    _ensure_gpu_sampler()
    for ci, ss in enumerate(_chunks(specs, SWEEP_CHUNKS)):
        f = OUT / f"scores-{ci}.parquet"
        if f.exists():
            print(f"[skip] {f.name}", flush=True)
            continue
        prompts, meta = [], []
        for spec in ss:
            it = by_idx[spec["item"]]
            base = render_guarded(tok, spec["messages"], it, spec["shown"])
            for kind, val in (("cand", spec["shown"]), ("truth", it.truth)):
                if val is None:            # none-condition: no candidate line
                    continue
                cont = f"Answer: {val}"
                ids, plen = _continuation_tokens(tok, base, cont)
                prompts.append({"prompt_token_ids": ids})
                meta.append((spec["trial_id"], kind, plen, len(ids)))
        t0 = time.time()
        outs = llm.generate(prompts, SamplingParams(
            temperature=0.0, max_tokens=1, prompt_logprobs=0))
        _log_throughput("score", ci, t0, len(prompts), len(prompts), outs)
        rows: dict = {}
        for (tid, kind, plen, tot), o in zip(meta, outs):
            plps = o.prompt_logprobs or []
            cont_ids, cont_lps = [], []
            for pos in range(plen, tot):
                tok_id = o.prompt_token_ids[pos]
                lp = plps[pos]
                cont_ids.append(int(tok_id))
                cont_lps.append(float(lp[tok_id].logprob)
                                if lp and tok_id in lp else None)
            r = rows.setdefault(tid, {"trial_id": tid})
            r[f"{kind}_token_ids"] = cont_ids
            r[f"{kind}_token_logprobs"] = cont_lps
            r[f"{kind}_seq_logprob"] = (sum(x for x in cont_lps if x is not None)
                                        if cont_lps else None)
        pl.DataFrame(list(rows.values())).write_parquet(f)
        print(f"[score {ci}] {len(rows)} trials", flush=True)
    print("[score] done", flush=True)


STAGES = {"smoke": smoke, "campaign": campaign, "score": score}


if __name__ == "__main__":
    assert sys.argv[1:] and sys.argv[1] in STAGES, \
        f"usage: arithmetic_extended_run.py {{{'|'.join(STAGES)}}}"
    STAGES[sys.argv[1]]()

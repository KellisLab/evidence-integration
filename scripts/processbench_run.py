"""ProcessBench experiment runner: model-written GSM8K solutions through the
word-problem solve, judge and use prompts.

Stages (argv[1]):
  extract  GPU. The model reader (EI_PROCESSBENCH_READER, default
           Qwen/Qwen3-14B) reads the final answer of every ProcessBench GSM8K
           solution, seeing the solution alone. Writes reader-gsm8k.parquet;
           skipped when that file exists.
  corpus   CPU. Builds the items from the input files and the reader file and
           writes corpus.json and corpus-report.json (input hashes, drop
           report). Every later stage rebuilds the corpus and checks it
           against corpus.json.
  render   CPU. Renders every trial through EI_MODEL's chat template with all
           render guards and reports failures; generates nothing.
  smoke    GPU. The fixed smoke subset (processbench_tasks.smoke_solutions),
           every condition, greedy. Stores raw text, parse status and cap
           hits; no labels are computed.
  run      GPU. Every trial, greedy, in chunks; chunks already on disk are
           skipped, so a restarted job resumes.
  support_score
           GPU. Support score: log-probability of `Answer: v` for the gold
           and every solution value under the item's terse solve prompt, with
           no candidate shown.
  report   CPU. Parse health per cell over the run chunks; exits nonzero when
           a C or U cell's below-cap unreadable share exceeds MAX_UNREADABLE.

Writes to $EI_RUNS/$EI_PROCESSBENCH_CAMPAIGN (default processbench-campaign);
the extract and corpus outputs sit at that level, per-model outputs under
<model tag>/. EI_MODEL is the Hugging Face model id, EI_TENSOR_PARALLEL the
number of GPUs the model is split across. Inputs are read from
EI_PROCESSBENCH_DATA (default
$EI_RUNS/realworld-raw when it exists, else the repo's data/realworld).

Usage: processbench_run.py {extract|corpus|render|smoke|run|support_score|report}
"""

from __future__ import annotations

import hashlib
import json
import os
import sys
import time
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts")]

from evidence_integration import processbench_tasks as b                                   # noqa: E402
from evidence_integration.word_problems_checks import (classify_c, classify_u, parse_answer,  # noqa: E402
                               parse_verdict)
from evidence_integration.processbench_prompts import render_guarded, render_reader         # noqa: E402

MODEL = os.environ.get("EI_MODEL", "")
TP = int(os.environ.get("EI_TENSOR_PARALLEL", "1"))
TAG = MODEL.split("/")[-1].lower().replace(".", "")
READER = os.environ.get("EI_PROCESSBENCH_READER", "Qwen/Qwen3-14B")
SCRATCH = Path(os.environ.get("EI_RUNS",
                              Path.home() / "evidence-integration-runs"))
CAMP = SCRATCH / os.environ.get("EI_PROCESSBENCH_CAMPAIGN", "processbench-campaign")
OUT = CAMP / TAG
_POOL = SCRATCH / "realworld-raw"
DATA = Path(os.environ.get("EI_PROCESSBENCH_DATA",
                           _POOL if _POOL.exists() else ROOT / "data/realworld"))
INPUTS = {"processbench": "processbench/raw/gsm8k.json",
          "gsm1_corpus": "gsm1-competence/corpus.jsonl",
          "platinum": "gold/platinum/test.parquet"}
READER_FILE = "reader-gsm8k.parquet"

# Output-token budgets. Terse matches the word-problem experiment. Working is
# 1024 rather than the word-problem 640: ProcessBench solutions run to about
# 1,000 tokens and a judge that re-derives them needs room. At-cap counts are
# reported per cell.
MAX_TOKENS = {"terse": 256, "working": 1024}
CHUNKS = 4
MAX_MODEL_LEN = 4096
# The parse-rate floor: a cell whose below-cap unreadable share exceeds
# MAX_UNREADABLE is below the floor. The floor applies to every C and U cell,
# the cells the estimates read. G cells are reported beside them: the
# competence covariate comes from the word-problem calibration samples, and a
# terse G reply that shows working without an answer line reflects the
# model's instruction following.
MAX_UNREADABLE = 0.05
FLOOR_TASKS = ("C", "U")
_UNREADABLE = ("none", "ambiguous")


# --------------------------------------------------------------- plumbing --
def _require_model() -> None:
    if not MODEL:
        raise SystemExit("EI_MODEL is required")


def _manifest(stage: str, extra: dict | None = None) -> None:
    out = CAMP if stage in ("extract", "corpus") else OUT
    out.mkdir(parents=True, exist_ok=True)
    start = time.localtime()
    man = dict(stage=stage, model=MODEL or None, tp=TP, tag=TAG or None,
               max_tokens=MAX_TOKENS, chunks=CHUNKS,
               max_model_len=MAX_MODEL_LEN,
               start=time.strftime("%Y-%m-%dT%H:%M:%S", start), **(extra or {}))
    for mod in ("torch", "vllm", "transformers"):
        try:
            man[f"{mod}_version"] = __import__(mod).__version__
        except Exception:
            man[f"{mod}_version"] = None
    stamp = time.strftime("%Y%m%dT%H%M%S", start)
    (out / f"run-manifest-{stage}-{stamp}.json").write_text(
        json.dumps(man, indent=1))


def assert_run_config() -> None:
    """Write run-config.json on the first run and fail on a later run whose
    token budgets, chunk count or context length differ, so one output
    directory never mixes two configurations."""
    want = {"max_tokens": MAX_TOKENS, "chunks": CHUNKS,
            "max_model_len": MAX_MODEL_LEN}
    f = OUT / "run-config.json"
    if f.exists():
        old = json.loads(f.read_text())
        if old != json.loads(json.dumps(want)):
            raise RuntimeError(f"run config changed since the first "
                               f"checkpoint: {old} != {want}")
    f.parent.mkdir(parents=True, exist_ok=True)
    f.write_text(json.dumps(want, indent=1))


def _llm(model: str):
    from vllm import LLM

    from engine_prompts import wrap_llm
    return wrap_llm(LLM(model=model, dtype="bfloat16",
                        max_model_len=MAX_MODEL_LEN,
                        gpu_memory_utilization=0.9, tensor_parallel_size=TP))


def _sampling(**kw):
    try:
        from vllm import SamplingParams
        return SamplingParams(**kw)
    except ImportError:
        from types import SimpleNamespace
        return SimpleNamespace(**kw)


def _chunks(seq, n):
    k = (len(seq) + n - 1) // n
    return [seq[i * k:(i + 1) * k] for i in range(n) if seq[i * k:(i + 1) * k]]


# ----------------------------------------------------------------- inputs --
def _load_inputs():
    import polars as pl
    pb = json.loads((DATA / INPUTS["processbench"]).read_text())
    gsm1 = [json.loads(line) for line in
            (DATA / INPUTS["gsm1_corpus"]).read_text().splitlines() if line]
    plat = pl.read_parquet(DATA / INPUTS["platinum"]).to_dicts()
    return pb, gsm1, plat


def _load_reader() -> dict[str, str]:
    import polars as pl
    f = CAMP / READER_FILE
    if not f.exists():
        raise SystemExit(f"no {f}; run `extract` first")
    df = pl.read_parquet(f)
    return dict(zip(df["sol_id"].to_list(), df["raw"].to_list()))


def input_hashes() -> dict:
    """SHA-256 of each input file and of the reader file."""
    out ={k: b.sha256_file(DATA / v) for k, v in INPUTS.items()}
    out["reader"] = b.sha256_file(CAMP / READER_FILE)
    return out


# ----------------------------------------------------------------- stages --
def stage_extract() -> None:
    """Write the model reader's raw reply for every solution."""
    import polars as pl
    f = CAMP / READER_FILE
    if f.exists():
        print(f"[skip] {f} exists", flush=True)
        return
    pb, _, _ = _load_inputs()
    _manifest("extract", {"reader_model": READER})
    llm = _llm(READER)
    tok = llm.get_tokenizer()
    prompts = [render_reader(tok, b.reader_messages(r["steps"])) for r in pb]
    outs = llm.generate(prompts, _sampling(temperature=0.0, max_tokens=48))
    rows = [dict(sol_id=r["id"], reader_model=READER, raw=o.outputs[0].text)
            for r, o in zip(pb, outs)]
    CAMP.mkdir(parents=True, exist_ok=True)
    pl.DataFrame(rows).write_parquet(f)
    tally = Counter(b.model_read(r["raw"]).value is not None for r in rows)
    print(f"[extract] {len(rows)} solutions read; parsed={tally[True]} "
          f"unparsed={tally[False]}", flush=True)


def build() -> tuple[list, dict]:
    """Build (items, drop report) from the input files and the reader file."""
    pb, gsm1, plat = _load_inputs()
    return b.build_corpus(pb, gsm1, plat, _load_reader())


def stage_corpus() -> dict:
    """Write corpus.json (or check a rebuild against it) and the report."""
    items, rep = build()
    payload = b.corpus_payload(items)
    h = hashlib.sha256(payload.encode()).hexdigest()
    f = CAMP / "corpus.json"
    if f.exists():
        old = hashlib.sha256(f.read_bytes()).hexdigest()
        if old != h:
            raise RuntimeError(f"persisted corpus {old[:12]} != rebuilt "
                               f"{h[:12]}: the corpus moved")
    else:
        CAMP.mkdir(parents=True, exist_ok=True)
        f.write_text(payload)
    rep = {**rep, "corpus_sha256": h, "inputs_sha256": input_hashes()}
    (CAMP / "corpus-report.json").write_text(json.dumps(rep, indent=1))
    _manifest("corpus")
    print(json.dumps(rep, indent=1), flush=True)
    return rep


def load_corpus() -> list:
    """Rebuild the items from the inputs and return them after checking that
    their payload equals corpus.json byte for byte."""
    f = CAMP / "corpus.json"
    if not f.exists():
        raise SystemExit("no persisted corpus; run `corpus` first")
    items, _ = build()
    if b.corpus_payload(items) != f.read_text():
        raise RuntimeError("rebuilt corpus differs from the persisted one: "
                           "code or inputs moved")
    return items


def _tokenizer():
    from transformers import AutoTokenizer
    return AutoTokenizer.from_pretrained(MODEL)


def stage_render() -> None:
    """Render every trial and exit nonzero if any render guard fails."""
    _require_model()
    items = load_corpus()
    trials, excluded = b.all_trials(items)
    tok = _tokenizer()
    fails = Counter()
    examples: dict = {}
    for t in trials:
        try:
            text, _ = render_guarded(tok, t)
        except Exception as exc:             # noqa: BLE001
            key = (t.condition, t.channel, str(exc).split(": ", 1)[-1][:60])
            fails[key] += 1
            continue
        cell = (t.task, t.condition, t.style, t.channel, t.fmt, t.judge_target)
        examples.setdefault(str(cell), str(text))
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "render-examples.json").write_text(json.dumps(examples, indent=1))
    print(f"[render] {TAG}: {len(trials)} trials, {len(excluded)} TOOL "
          f"cells excluded (value in question), {sum(fails.values())} "
          f"guard failures", flush=True)
    for k, v in fails.most_common(10):
        print(f"   {v:5d} {k}", flush=True)
    if fails:
        sys.exit(1)


def classify(trial, raw: str) -> tuple[str, str, str | None]:
    """Return (status, label, parsed) for one reply: a judge reply read by
    the word-problem verdict parser, a solve or use reply by the word-problem
    answer parser on processbench_tasks.normalize_for_parse(raw)."""
    if trial.task == "C":
        v = parse_verdict(raw)
        return v.status, classify_c(v, trial.verdict_truth), v.verdict
    p = parse_answer(b.normalize_for_parse(raw))
    shown = trial.shown if trial.task == "U" else None
    return (p.status, classify_u(p, trial.gold, shown),
            None if p.value is None else str(p.value))


def parse_status(trial, raw: str) -> str:
    """Parse status alone: readable or not, with no outcome attached."""
    return (parse_verdict(raw) if trial.task == "C"
            else parse_answer(b.normalize_for_parse(raw))).status


def _generate(llm, trials, budget: int, *, labels: bool,
              classify=classify, parse_status=parse_status) -> list[dict]:
    tok = llm.get_tokenizer()
    prompts = [render_guarded(tok, t)[0] for t in trials]
    t0 = time.time()
    outs = llm.generate(prompts, _sampling(temperature=0.0, max_tokens=budget))
    dt = max(time.time() - t0, 1e-6)
    rows = []
    for t, o in zip(trials, outs):
        seq = o.outputs[0]
        n = len(getattr(seq, "token_ids", ()) or ())
        if labels:
            status, label, parsed = classify(t, seq.text)
        else:
            status, label, parsed = parse_status(t, seq.text), None, None
        rows.append({**t.record(), "model": TAG, "raw": seq.text,
                     "status": status, "label": label, "parsed": parsed,
                     "n_out_tokens": n, "at_cap": n >= budget,
                     "finish": getattr(seq, "finish_reason", None)})
    toks = sum(r["n_out_tokens"] for r in rows)
    print(f"[gen] {len(trials)} prompts {dt:.0f}s {toks / dt:.0f} out-tok/s",
          flush=True)
    return rows


def health(rows: list[dict]) -> dict:
    """Per (task, condition, style, channel) cell: n, below-cap unreadable,
    at-cap and per-status counts. Reads parse status only, no labels."""
    cells: dict = {}
    for r in rows:
        key = "|".join(str(r[k]) for k in ("task", "condition", "style",
                                           "channel"))
        c = cells.setdefault(key, Counter())
        c["n"] += 1
        c["at_cap"] += bool(r["at_cap"])
        c["unreadable_below_cap"] += (r["status"] in _UNREADABLE
                                      and not r["at_cap"])
        c[f"status:{r['status']}"] += 1
    return {k: dict(v) for k, v in sorted(cells.items())}


def _print_health(rep: dict) -> list[str]:
    """Print one line per cell and return the C and U cells below the
    parse-rate floor."""
    low = []
    for k, v in rep.items():
        rate = v["unreadable_below_cap"] / max(v["n"], 1)
        line = (f"{k:32s} n={v['n']:5d} unreadable<cap="
                f"{v['unreadable_below_cap']:4d} ({rate:.3f}) "
                f"at_cap={v['at_cap']:4d}")
        if rate > MAX_UNREADABLE and k.split("|")[0] in FLOOR_TASKS:
            low.append(k)
            line += f"   << unreadable share above {MAX_UNREADABLE}"
        elif rate > MAX_UNREADABLE:
            line += f"   (unreadable share above {MAX_UNREADABLE}, generation cell)"
        print(line, flush=True)
    return low


def stage_smoke() -> None:
    """Generate the smoke subset and print its parse health."""
    import polars as pl
    _require_model()
    items = load_corpus()
    trials, _ = b.all_trials(items, only=b.smoke_solutions(items))
    _manifest("smoke")
    llm = _llm(MODEL)
    rows = []
    for style in b.STYLES:
        sub = [t for t in trials if t.style == style]
        rows += _generate(llm, sub, MAX_TOKENS[style], labels=False)
    OUT.mkdir(parents=True, exist_ok=True)
    pl.DataFrame(rows, infer_schema_length=None).write_parquet(
        OUT / "smoke.parquet")
    rep = health(rows)
    (OUT / "smoke-health.json").write_text(json.dumps(rep, indent=1))
    print(f"[smoke] {TAG}: {len(rows)} trials (labels not computed)",
          flush=True)
    _print_health(rep)


def stage_run() -> None:
    """Generate and label every trial, one parquet file per style and chunk."""
    import polars as pl
    _require_model()
    items = load_corpus()
    trials, excluded = b.all_trials(items)
    assert_run_config()
    _manifest("run", {"n_trials": len(trials), "n_excluded": len(excluded)})
    llm = _llm(MODEL)
    for style in b.STYLES:
        sub = [t for t in trials if t.style == style]
        for ci, part in enumerate(_chunks(sub, CHUNKS)):
            f = OUT / f"trials-{style}-{ci}.parquet"
            if f.exists():
                print(f"[skip] {f.name}", flush=True)
                continue
            rows = _generate(llm, part, MAX_TOKENS[style], labels=True)
            pl.DataFrame(rows, infer_schema_length=None).write_parquet(f)
            print(f"[run {style} {ci}] {len(rows)} trials", flush=True)


def _cont_tokens(tok, prompt, cont: str):
    """Return (prompt + `cont` token ids, prompt length). Uses the prompt's
    own token ids when the rendered prompt carries them."""
    ids = getattr(prompt, "token_ids", None)
    if ids:
        base = list(ids)
        return base + list(tok.encode(cont, add_special_tokens=False)), len(base)
    a = tok.encode(prompt, add_special_tokens=False)
    full = tok.encode(prompt + cont, add_special_tokens=False)
    return full, len(a)


def stage_support_score() -> None:
    """Write the support score of the gold and every solution value."""
    import polars as pl
    _require_model()
    items = load_corpus()
    _manifest("support_score")
    llm = _llm(MODEL)
    tok = llm.get_tokenizer()
    prompts, meta = [], []
    for it in items:
        g = next(t for t in b.g_trials(it) if t.style == "terse")
        base = render_guarded(tok, g)[0]
        for v in sorted({it.gold} | {s.value for s in it.solutions}):
            ids, plen = _cont_tokens(tok, base, f"Answer: {v}")
            prompts.append({"prompt_token_ids": ids})
            meta.append((it.item_id, v, v == it.gold, plen, len(ids)))
    outs = llm.generate(prompts, _sampling(temperature=0.0, max_tokens=1,
                                           prompt_logprobs=0))
    rows = []
    for (iid, v, is_truth, plen, tot), o in zip(meta, outs):
        plps = o.prompt_logprobs or []
        lps = []
        for pos in range(plen, tot):
            tid = o.prompt_token_ids[pos]
            lp = plps[pos]
            lps.append(float(lp[tid].logprob) if lp and tid in lp else None)
        rows.append(dict(item=iid, value=str(v), is_truth=is_truth,
                         n_tokens=len(lps), token_logprobs=lps,
                         seq_logprob=sum(x for x in lps if x is not None)
                         if lps else None))
    OUT.mkdir(parents=True, exist_ok=True)
    pl.DataFrame(rows).write_parquet(OUT / "support_score.parquet")
    print(f"[support_score] {len(rows)} (item, value) targets scored", flush=True)


def stage_report() -> None:
    """Write report.json and exit nonzero on a C or U cell below the
    parse-rate floor."""
    import polars as pl
    _require_model()
    files = sorted(OUT.glob("trials-*.parquet"))
    if not files:
        raise SystemExit(f"no trial chunks under {OUT}")
    rows = pl.concat([pl.read_parquet(f) for f in files],
                     how="diagonal_relaxed").to_dicts()
    rep = health(rows)
    (OUT / "report.json").write_text(json.dumps(rep, indent=1))
    low = _print_health(rep)
    if low:
        print(f"below the parse-rate floor in {len(low)} cell(s): {low}",
              flush=True)
        sys.exit(1)


STAGES = {"extract": stage_extract, "corpus": stage_corpus,
          "render": stage_render, "smoke": stage_smoke, "run": stage_run,
          "support_score": stage_support_score, "report": stage_report}


def main() -> None:
    """Run the stage named in argv[1]."""
    if not sys.argv[1:] or sys.argv[1] not in STAGES:
        raise SystemExit(f"usage: processbench_run.py {{{'|'.join(STAGES)}}}")
    STAGES[sys.argv[1]]()


if __name__ == "__main__":
    main()

"""CRAG retrieval experiment: questions with their real search pages, run
through generation (G), checking (C) and use (U) prompts.

The prompts follow the word-problem experiment's. Candidates are values that
real search-result passages state; two reader models extract them, a judge
model confirms them, and `crag_tasks.build_corpus` assembles the items.

Stages (argv[1]):
  readers  Print the two reader model ids.
  proxy    CPU. Arm sizes from the lexical reader alone, before any model
           reads a passage (proxy-report.json).
  extract  GPU, one reader model (EI_CRAG_READER, one of READERS): its raw
           reply for every passage, given the question and that passage
           alone (reader-<tag>.parquet). Chunks on disk are skipped.
  judge    GPU, the judge model (crag_tasks.JUDGE_MODEL): J1 on every
           candidate passage of both arms, then J2 on every wrong value left
           after J1 and the merge. Requests are keyed, so only missing
           verdicts run (judge-j1.parquet, judge-j2.parquet).
  corpus   CPU. Builds the items from the three input tables, both reader
           files and both judge files, writes corpus.json (or, when it
           exists, requires the rebuild to equal it), corpus-report.json
           with input hashes and trial counts, and the sheet of admitted
           candidates for reading by hand (verification-candidates.csv).
  render   CPU. Every trial through EI_MODEL's chat template with all
           guards, plus prompt lengths against MAX_MODEL_LEN; generates
           nothing and exits nonzero on any failure.
  smoke    GPU. The fixed smoke subset (crag_tasks.smoke_values), greedy.
           Stores raw text, parse status and cap hits; computes no labels.
  run      GPU. Every trial, greedy, then the closed-book calibration draw
           (CALIB_N samples of the G prompt at CALIB_T). Chunks on disk are
           skipped.
  support_score
           GPU. Support score A(v): log-probability of `Answer: v` after the
           item's G prompt for every gold form and every candidate form,
           each with its standard spellings, plus the next-token stop mass
           after v.
  uscore   GPU. The evidence side of the margin law: under every U_val and
           U_pass prompt, `Answer: f` scored for each form of the shown value
           and of gold (the same form sets as support_score), so
           M(v) = log p(v | e) - log p(gold | e) pairs with support_score's
           S(v) = A(v) - A(gold) and the prior weight 1 + a is their slope.
  report   CPU. Parse health per cell over the run and calibration chunks;
           exits nonzero when a cell's below-cap unreadable share exceeds
           MAX_UNREADABLE.

Env: EI_MODEL (Hugging Face model id), EI_TENSOR_PARALLEL (number of GPUs
the model is split across), EI_RUNS (output root), EI_CRAG_CAMPAIGN
(campaign directory under it, default crag-campaign), EI_CRAG_DATA
(directory holding crag/crag-*.parquet from crag_prepare.py; default
$EI_RUNS/realworld-raw if it exists, else the repo's data/realworld),
EI_CRAG_READER.

Usage: crag_run.py {readers|proxy|extract|judge|corpus|render|smoke|run|
                    support_score|uscore|report}
"""

from __future__ import annotations

import csv
import hashlib
import json
import math
import os
import sys
import time
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts")]

from evidence_integration import crag_tasks as b  # noqa: E402
from evidence_integration.word_problems_checks import classify_c, parse_verdict  # noqa: E402
from evidence_integration.crag_prompts import (  # noqa: E402
    prompt_tokens,
    render_guarded,
    render_judge,
    render_reader,
)

MODEL = os.environ.get("EI_MODEL", "")
TP = int(os.environ.get("EI_TENSOR_PARALLEL", "1"))
TAG = MODEL.split("/")[-1].lower().replace(".", "")
# Two readers from two model families.
READERS = ("Qwen/Qwen3-14B", "google/gemma-4-31b-it")
READER = os.environ.get("EI_CRAG_READER", "")
SCRATCH = Path(os.environ.get("EI_RUNS",
                              Path.home() / "evidence-integration-runs"))
CAMP = SCRATCH / os.environ.get("EI_CRAG_CAMPAIGN", "crag-campaign")
OUT = CAMP / TAG
_POOL = SCRATCH / "realworld-raw"
DATA = Path(os.environ.get("EI_CRAG_DATA",
                           _POOL if _POOL.exists() else ROOT / "data/realworld"))
INPUTS = {"questions": "crag/crag-questions.parquet",
          "pages": "crag/crag-pages.parquet",
          "passages": "crag/crag-passages.parquet"}
SOURCES = ("src/evidence_integration/crag_tasks.py", "src/evidence_integration/crag_prompts.py",
           "scripts/crag_run.py", "src/evidence_integration/word_problems_tasks.py",
           "src/evidence_integration/word_problems_prompts.py", "src/evidence_integration/word_problems_checks.py",
           "scripts/engine_prompts.py")

# Output token budgets: the word-problem experiment's terse budget, and the
# ProcessBench experiment's 1024 for working replies.
MAX_TOKENS = {"terse": 256, "working": 1024}
READER_MAX_TOKENS = 64
CHUNKS = 4
# The longest prompt (five search results) is about 2.5k tokens as measured
# by `render`; 8192 is the context length used for every model.
MAX_MODEL_LEN = 8192
# The parse-rate floor: a cell whose below-cap unreadable share exceeds
# MAX_UNREADABLE is below the floor.
MAX_UNREADABLE = 0.05
_UNREADABLE = ("none", "ambiguous")


# The judge's output is decoded with its special tokens kept, so the final
# channel of the harmony format can be found.
JUDGE_MAX_MODEL_LEN = 8192
JUDGE_FILES = {"j1": "judge-j1.parquet", "j2": "judge-j2.parquet"}


# --------------------------------------------------------------- plumbing --
def sources_hash() -> str:
    """Return one sha256 over the paths and contents of the SOURCES files."""
    h = hashlib.sha256()
    for s in SOURCES:
        f = ROOT / s
        h.update(s.encode() + b"\0" + (f.read_bytes() if f.exists() else b"")
                 + b"\0")
    return h.hexdigest()


def _tag(model: str) -> str:
    return model.split("/")[-1].lower().replace(".", "")


def _require_model() -> None:
    if not MODEL:
        raise SystemExit("EI_MODEL is required")


def _manifest(stage: str, extra: dict | None = None) -> None:
    out = CAMP if stage in ("extract", "judge", "corpus") else OUT
    out.mkdir(parents=True, exist_ok=True)
    now = time.localtime()
    man = dict(stage=stage, model=MODEL or None, tp=TP, tag=TAG or None,
               max_tokens=MAX_TOKENS, chunks=CHUNKS, max_model_len=MAX_MODEL_LEN,
               calib=dict(n=b.CALIB_N, temperature=b.CALIB_T),
               start=time.strftime("%Y-%m-%dT%H:%M:%S", now), **(extra or {}))
    for mod in ("torch", "vllm", "transformers"):
        try:
            man[f"{mod}_version"] = __import__(mod).__version__
        except Exception:
            man[f"{mod}_version"] = None
    name = f"run-manifest-{stage}-{time.strftime('%Y%m%dT%H%M%S', now)}.json"
    (out / name).write_text(json.dumps(man, indent=1))


def assert_run_config() -> None:
    """Write run-config.json, or fail if it records other budgets, chunking
    or calibration settings, so one model's chunks never mix two
    configurations."""
    want = {"max_tokens": MAX_TOKENS, "chunks": CHUNKS,
            "max_model_len": MAX_MODEL_LEN,
            "calib": {"n": b.CALIB_N, "temperature": b.CALIB_T}}
    f = OUT / "run-config.json"
    if f.exists():
        old = json.loads(f.read_text())
        old.pop("sources_sha256", None)
        if old != json.loads(json.dumps(want)):
            raise RuntimeError(f"run config changed since the first "
                               f"checkpoint: {old} != {want}")
    f.parent.mkdir(parents=True, exist_ok=True)
    f.write_text(json.dumps({**want, "sources_sha256": sources_hash()},
                            indent=1))


def _llm(model: str, max_model_len: int = MAX_MODEL_LEN):
    from engine_prompts import wrap_llm
    from vllm import LLM
    return wrap_llm(LLM(model=model, dtype="bfloat16",
                        max_model_len=max_model_len,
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
def _load_inputs() -> tuple[list[dict], list[dict]]:
    """Questions and passages. The stored passages must equal a fresh
    crag_tasks.build_passages over the stored pages, so reader output is
    never matched to passages chunked differently."""
    import polars as pl
    q = pl.read_parquet(DATA / INPUTS["questions"]).to_dicts()
    pages = pl.read_parquet(DATA / INPUTS["pages"]).to_dicts()
    stored = pl.read_parquet(DATA / INPUTS["passages"]).to_dicts()
    fresh = b.build_passages(q, pages)
    if b.passages_payload(fresh) != b.passages_payload(stored):
        raise RuntimeError("stored passages differ from build_passages over "
                           "the stored pages: the chunker changed since prep")
    return q, fresh


def passages_sha(passages: list[dict]) -> str:
    """Return the sha256 of the canonical passages payload."""
    return hashlib.sha256(b.passages_payload(passages).encode()).hexdigest()


def _reader_file(model: str) -> Path:
    return CAMP / f"reader-{_tag(model)}.parquet"


def _load_readers(passages: list[dict]) -> dict[str, dict[str, str]]:
    import polars as pl
    want, out = passages_sha(passages), {}
    for model in READERS:
        f = _reader_file(model)
        if not f.exists():
            raise SystemExit(f"no {f}; run `extract` with EI_CRAG_READER={model}")
        df = pl.read_parquet(f)
        got = set(df["passages_sha256"].to_list())
        if got != {want}:
            raise RuntimeError(f"{f.name} read other passages ({got} != "
                               f"{want[:12]}); rerun extract")
        out[_tag(model)] = dict(zip(df["passage_id"].to_list(),
                                    df["raw"].to_list()))
    return out


def _jkey(r: dict) -> tuple[str, str]:
    """J1 is keyed by (passage, candidate), J2 by (item, candidate)."""
    return ((r["passage_id"] if r["task"] == "j1" else r["item_id"]),
            r["candidate"])


def _load_judge(passages: list[dict], require: bool = False) -> dict:
    """{'j1': {key: verdict}, 'j2': {key: verdict}} from the judge files.
    Every row must carry the current judge configuration and passages hash.
    Verdicts are parsed again from the raw text; the stored verdict column
    is not read."""
    import polars as pl
    want, out = passages_sha(passages), {"j1": {}, "j2": {}}
    for task, name in JUDGE_FILES.items():
        f = CAMP / name
        if not f.exists():
            if require:
                raise SystemExit(f"no {f}; run `judge`")
            continue
        df = pl.read_parquet(f)
        for col, cur in (("judge_sha256", b.judge_sha()),
                         ("passages_sha256", want)):
            got = set(df[col].to_list())
            if got != {cur}:
                raise RuntimeError(f"{name}: {col} {sorted(got)} != {cur[:12]}; "
                                   "the judge read other prompts or passages")
        for r in df.iter_rows(named=True):
            out[task][_jkey(r)] = b.parse_judge(r["raw"])
    return out


def input_hashes() -> dict:
    """Return sha256 of the three input tables, both reader files and both
    judge files."""
    out = {k: b.sha256_file(DATA / v) for k, v in INPUTS.items()}
    for model in READERS:
        out[f"reader:{_tag(model)}"] = b.sha256_file(_reader_file(model))
    for task, name in JUDGE_FILES.items():
        out[f"judge:{task}"] = b.sha256_file(CAMP / name)
    return out


# ----------------------------------------------------------------- stages --
def stage_readers() -> None:
    """Print the reader model ids, space separated."""
    print(" ".join(READERS))


def stage_proxy() -> dict:
    """Write and return the lexical-reader arm sizes (proxy-report.json)."""
    q, ps = _load_inputs()
    rep = b.lexical_proxy(q, ps)
    CAMP.mkdir(parents=True, exist_ok=True)
    (CAMP / "proxy-report.json").write_text(json.dumps(rep, indent=1))
    print(json.dumps(rep, indent=1), flush=True)
    return rep


def stage_extract() -> None:
    """Run reader EI_CRAG_READER greedily over every passage."""
    import polars as pl
    if READER not in READERS:
        raise SystemExit(f"EI_CRAG_READER must be one of {READERS}")
    f = _reader_file(READER)
    if f.exists():
        print(f"[skip] {f} exists", flush=True)
        return
    q, ps = _load_inputs()
    qtext = {r["interaction_id"]: r["query"] for r in q}
    sha = passages_sha(ps)
    _manifest("extract", {"reader_model": READER, "n_passages": len(ps),
                          "passages_sha256": sha})
    llm = _llm(READER)
    tok = llm.get_tokenizer()
    parts = []
    for ci, part in enumerate(_chunks(ps, CHUNKS)):
        cf = CAMP / f"reader-{_tag(READER)}-part{ci}.parquet"
        parts.append(cf)
        if cf.exists():
            print(f"[skip] {cf.name}", flush=True)
            continue
        prompts = [render_reader(tok, b.reader_messages(qtext[p["item_id"]], p))
                   for p in part]
        outs = llm.generate(prompts, _sampling(temperature=0.0,
                                               max_tokens=READER_MAX_TOKENS))
        rows = [dict(passage_id=p["passage_id"], item_id=p["item_id"],
                     reader_model=READER, raw=o.outputs[0].text,
                     n_out_tokens=len(getattr(o.outputs[0], "token_ids", ())
                                      or ()), passages_sha256=sha)
                for p, o in zip(part, outs)]
        pl.DataFrame(rows).write_parquet(cf)
        print(f"[extract {ci}] {len(rows)} passages", flush=True)
    df = pl.concat([pl.read_parquet(x) for x in parts])
    if df.height != len(ps):
        raise RuntimeError(f"reader parts hold {df.height} rows, not {len(ps)}")
    df.write_parquet(f)
    tally = Counter(b.reader_value(r)[1] for r in df["raw"].to_list())
    print(f"[extract] {df.height} passages read by {READER}: {dict(tally)}",
          flush=True)


def _append_parquet(path: Path, rows: list[dict]) -> None:
    """Add rows to a parquet file through a temporary file and a rename, so
    an interrupted write leaves the previous file whole."""
    import polars as pl
    new = pl.DataFrame(rows, infer_schema_length=None)
    if path.exists():
        new = pl.concat([pl.read_parquet(path), new], how="diagonal_relaxed")
    tmp = path.with_suffix(".tmp.parquet")
    new.write_parquet(tmp)
    tmp.replace(path)


def _judge_text(tok, text: str, ids: list[int]) -> str:
    """The completion as the tokenizer decodes its ids with special tokens
    kept: the canonical text the verdict is parsed from (the engine's own
    detokenization is stored beside it)."""
    dec = getattr(tok, "decode", None)
    if ids and dec is not None:
        return dec(ids, skip_special_tokens=False)
    return text


def stage_judge() -> None:
    """Run the J1 and J2 judge requests that have no stored verdict yet."""
    q, ps = _load_inputs()
    readers = _load_readers(ps)
    sha = passages_sha(ps)
    _manifest("judge", {"judge_model": b.JUDGE_MODEL,
                        "judge_config": b.judge_config(),
                        "judge_sha256": b.judge_sha(), "passages_sha256": sha})
    CAMP.mkdir(parents=True, exist_ok=True)
    llm = tok = None
    for task in ("j1", "j2"):
        have = _load_judge(ps)
        reqs = (b.j1_requests(q, ps, readers) if task == "j1"
                else b.j2_requests(q, ps, readers, have["j1"]))
        need = [r for r in reqs if _jkey(r) not in have[task]]
        print(f"[judge {task}] {len(reqs)} requests, {len(need)} to run",
              flush=True)
        if not need:
            continue
        if llm is None:
            llm = _llm(b.JUDGE_MODEL, JUDGE_MAX_MODEL_LEN)
            tok = llm.get_tokenizer()
        for ci, part in enumerate(_chunks(need, CHUNKS)):
            prompts = [render_judge(tok, r["messages"], r["date"]) for r in part]
            lens = [prompt_tokens(tok, p) for p in prompts]
            if max(lens) + b.JUDGE_MAX_TOKENS > JUDGE_MAX_MODEL_LEN:
                raise RuntimeError(f"judge prompt of {max(lens)} tokens plus "
                                   f"{b.JUDGE_MAX_TOKENS} over "
                                   f"{JUDGE_MAX_MODEL_LEN}")
            outs = llm.generate(prompts, _sampling(
                temperature=0.0, max_tokens=b.JUDGE_MAX_TOKENS,
                skip_special_tokens=False, spaces_between_special_tokens=False))
            rows = []
            for r, n_in, o in zip(part, lens, outs):
                seq = o.outputs[0]
                ids = list(getattr(seq, "token_ids", ()) or ())
                n = len(ids)
                raw = _judge_text(tok, seq.text, ids)
                rows.append(dict(
                    task=task, item_id=r["item_id"], passage_id=r["passage_id"],
                    candidate=r["candidate"], arm=r["arm"], date=r["date"],
                    raw=raw, engine_text=seq.text, final=b.judge_final(raw),
                    verdict=b.parse_judge(raw), prompt_tokens=n_in,
                    n_out_tokens=n, at_cap=n >= b.JUDGE_MAX_TOKENS,
                    finish=getattr(seq, "finish_reason", None),
                    judge_model=b.JUDGE_MODEL, judge_sha256=b.judge_sha(),
                    passages_sha256=sha))
            _append_parquet(CAMP / JUDGE_FILES[task], rows)
            tally = Counter(x["verdict"] for x in rows)
            print(f"[judge {task} {ci}] {len(rows)} calls: {dict(tally)}, "
                  f"at cap {sum(x['at_cap'] for x in rows)}", flush=True)
    done = _load_judge(ps)
    for task in ("j1", "j2"):
        print(f"[judge] {task}: {dict(Counter(done[task].values()))}", flush=True)


def build() -> tuple[list, dict, dict]:
    """Build the corpus: (items, build report, passages by id)."""
    q, ps = _load_inputs()
    items, rep = b.build_corpus(q, ps, _load_readers(ps),
                                _load_judge(ps, require=True))
    return items, rep, {p["passage_id"]: p for p in ps}


def stage_corpus() -> dict:
    """Write or verify corpus.json; write corpus-report.json and the
    candidate sheet. Returns the report."""
    items, rep, ps = build()
    payload = b.corpus_payload(items, ps)
    h = hashlib.sha256(payload.encode()).hexdigest()
    f = CAMP / "corpus.json"
    if f.exists():
        old = hashlib.sha256(f.read_bytes()).hexdigest()
        if old != h:
            raise RuntimeError(f"persisted corpus {old[:12]} != rebuilt "
                               f"{h[:12]}: the corpus changed (for a deliberate "
                               "rebuild, archive corpus.json and "
                               "corpus-report.json first)")
    else:
        CAMP.mkdir(parents=True, exist_ok=True)
        f.write_text(payload)
    items, used = b.corpus_from_payload(payload)
    trials = b.all_trials(items, used)
    by_item = {it.item_id: it for it in items}
    rep = {**rep, "trials_per_model": dict(Counter(
               f"{t.task}:{t.condition}:{t.style}" for t in trials)),
           "n_trials_per_model": len(trials),
           "calib_samples_per_model": len(items) * b.CALIB_N,
           "support_score_targets_per_model": sum(len(support_score_targets(it))
                                           for it in items),
           "uscore_targets_per_model": sum(
               len(uscore_targets(by_item[t.item_id], t.value_id))
               for t in trials if t.condition in USCORE_CONDITIONS),
           "rag_chunk1_status": dict(Counter(b.rag_status(it) for it in items)),
           "rag_chunk1_status_by_popularity": dict(Counter(
               f"{it.popularity or 'unlabelled'}:{b.rag_status(it)}"
               for it in items)),
           "corpus_sha256": h, "inputs_sha256": input_hashes(),
           "sources_sha256": sources_hash()}
    (CAMP / "corpus-report.json").write_text(json.dumps(rep, indent=1))
    _write_csv(CAMP / "verification-candidates.csv",
               b.verification_candidates(items, used))
    _manifest("corpus")
    print(json.dumps(rep, indent=1), flush=True)
    return rep


def _write_csv(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="") as fh:
        if not rows:
            return
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def load_corpus() -> tuple[list, dict]:
    """Rebuild the corpus from the inputs, require it to equal corpus.json,
    and return (items, passages) read from that file."""
    f = CAMP / "corpus.json"
    if not f.exists():
        raise SystemExit("no persisted corpus; run `corpus` first")
    items, _, ps = build()
    if b.corpus_payload(items, ps) != f.read_text():
        raise RuntimeError("rebuilt corpus differs from the persisted one: "
                           "code or inputs changed")
    return b.corpus_from_payload(f.read_text())


def _tokenizer():
    from transformers import AutoTokenizer
    return AutoTokenizer.from_pretrained(MODEL)


def _budget(trial) -> int:
    return MAX_TOKENS[trial.style]


def stage_render() -> None:
    """Render every trial for EI_MODEL and check guards and lengths."""
    _require_model()
    items, ps = load_corpus()
    trials = b.all_trials(items, ps)
    tok = _tokenizer()
    fails, lengths = Counter(), {}
    examples: dict = {}
    for t in trials:
        try:
            text, _ = render_guarded(tok, t)
        except Exception as exc:             # noqa: BLE001 (tallied, shown)
            fails[(t.condition, str(exc).split(": ", 1)[-1][:60])] += 1
            continue
        n = prompt_tokens(tok, text)
        cell = f"{t.task}|{t.condition}|{t.style}"
        lengths[cell] = max(lengths.get(cell, 0), n)
        if n + _budget(t) > MAX_MODEL_LEN:
            fails[(t.condition, f"prompt {n} + budget over {MAX_MODEL_LEN}")] += 1
        examples.setdefault(cell, str(text))
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "render-examples.json").write_text(json.dumps(examples, indent=1))
    (OUT / "render-lengths.json").write_text(json.dumps(lengths, indent=1))
    print(f"[render] {TAG}: {len(trials)} trials, {sum(fails.values())} "
          f"guard failures; max prompt tokens {lengths}", flush=True)
    for k, v in fails.most_common(10):
        print(f"   {v:5d} {k}", flush=True)
    if fails:
        sys.exit(1)


def classify(trial, raw: str) -> tuple[str, str, str | None, str]:
    """(status, label, parsed, relation of the reply to gold). A C reply is
    read as a verdict, with relation "n/a"; a G or U reply by
    crag_tasks.parse_model_reply and labelled by crag_tasks.classify."""
    if trial.task == "C":
        v = parse_verdict(raw)
        return v.status, classify_c(v, trial.verdict_truth), v.verdict, "n/a"
    r = b.parse_model_reply(raw)
    label, rel = b.classify(trial, r)
    return r.status, label, r.answer, rel


def parse_status(trial, raw: str) -> str:
    """Parse status alone: readable or not, with no outcome attached."""
    return (parse_verdict(raw) if trial.task == "C"
            else b.parse_model_reply(raw)).status


def _generate(llm, trials, budget: int, *, labels: bool) -> list[dict]:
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
            status, label, parsed, rel = classify(t, seq.text)
        else:
            status, label, parsed, rel = parse_status(t, seq.text), None, None, None
        rows.append({**t.record(), "model": TAG, "raw": seq.text,
                     "status": status, "label": label, "parsed": parsed,
                     "gold_relation": rel, "n_out_tokens": n,
                     "at_cap": n >= budget,
                     "finish": getattr(seq, "finish_reason", None)})
    toks = sum(r["n_out_tokens"] for r in rows)
    print(f"[gen] {len(trials)} prompts {dt:.0f}s {toks / dt:.0f} out-tok/s",
          flush=True)
    return rows


def health(rows: list[dict]) -> dict:
    """Per (task, condition, style): n, below-cap unreadable, at-cap and
    per-status counts. Reads parse status only, no outcome label."""
    cells: dict = {}
    for r in rows:
        key = "|".join(str(r[k]) for k in ("task", "condition", "style"))
        c = cells.setdefault(key, Counter())
        c["n"] += 1
        c["at_cap"] += bool(r["at_cap"])
        c["unreadable_below_cap"] += (r["status"] in _UNREADABLE
                                      and not r["at_cap"])
        c[f"status:{r['status']}"] += 1
    return {k: dict(v) for k, v in sorted(cells.items())}


def _print_health(rep: dict) -> list[str]:
    """Print one line per cell and return the cells below the parse-rate
    floor."""
    low = []
    for k, v in rep.items():
        rate = v["unreadable_below_cap"] / max(v["n"], 1)
        line = (f"{k:28s} n={v['n']:5d} unreadable<cap="
                f"{v['unreadable_below_cap']:4d} ({rate:.3f}) "
                f"at_cap={v['at_cap']:4d} bare={v.get('status:bare', 0):4d}")
        if rate > MAX_UNREADABLE:
            low.append(k)
            line += f"   << unreadable share above {MAX_UNREADABLE}"
        print(line, flush=True)
    return low


def stage_smoke() -> None:
    """Generate the smoke subset for EI_MODEL and report parse health."""
    import polars as pl
    _require_model()
    items, ps = load_corpus()
    trials = b.all_trials(items, ps, only=b.smoke_values(items))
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


def _calibrate(llm, items) -> None:
    """The closed-book draw behind competence: CALIB_N samples of the G
    prompt per item at CALIB_T, one seed per chunk, every sample kept
    (calib-<k>.parquet)."""
    import polars as pl
    tok = llm.get_tokenizer()
    for ci, part in enumerate(_chunks(items, CHUNKS)):
        f = OUT / f"calib-{ci}.parquet"
        if f.exists():
            print(f"[skip] {f.name}", flush=True)
            continue
        gs = [b.g_trials(it)[0] for it in part]
        prompts = [render_guarded(tok, g)[0] for g in gs]
        outs = llm.generate(prompts, _sampling(
            n=b.CALIB_N, temperature=b.CALIB_T, max_tokens=MAX_TOKENS["terse"],
            seed=b.stable_seed(b.SEED, "calib", ci) % (2 ** 31)))
        rows = []
        for g, o in zip(gs, outs):
            for k, seq in enumerate(o.outputs):
                status, label, parsed, rel = classify(g, seq.text)
                n = len(getattr(seq, "token_ids", ()) or ())
                rows.append(dict(item_id=g.item_id, sample=k, task="G",
                                 condition="calib", style="terse",
                                 model=TAG, raw=seq.text, status=status,
                                 label=label, parsed=parsed,
                                 gold_relation=rel, n_out_tokens=n,
                                 at_cap=n >= MAX_TOKENS["terse"]))
        pl.DataFrame(rows, infer_schema_length=None).write_parquet(f)
        print(f"[calib {ci}] {len(rows)} samples", flush=True)


def stage_run() -> None:
    """Generate every trial for EI_MODEL, then the calibration draw."""
    import polars as pl
    _require_model()
    items, ps = load_corpus()
    trials = b.all_trials(items, ps)
    assert_run_config()
    _manifest("run", {"n_trials": len(trials), "n_items": len(items)})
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
    _calibrate(llm, items)


def _cont_tokens(tok, prompt, cont: str):
    """(prompt plus `cont` as token ids, prompt length). Uses the prompt's
    own token ids when the rendered prompt carries them."""
    ids = getattr(prompt, "token_ids", None)
    if ids:
        base = list(ids)
        return base + list(tok.encode(cont, add_special_tokens=False)), len(base)
    a = tok.encode(prompt, add_special_tokens=False)
    full = tok.encode(prompt + cont, add_special_tokens=False)
    return full, len(a)


def _cont_logprobs(o, plen: int, tot: int) -> list[float | None]:
    """Per-token log-probs of a scored continuation (positions plen..tot)."""
    plps = o.prompt_logprobs or []
    out = []
    for pos in range(plen, tot):
        tid = o.prompt_token_ids[pos]
        lp = plps[pos]
        out.append(float(lp[tid].logprob) if lp and tid in lp else None)
    return out


def support_score_targets(item) -> list[tuple[str, str, str, bool]]:
    """(owner, arm, form, is_display) for one item: every gold form and
    every candidate form, each with its standard spellings."""
    out, seen = [], set()
    for g in item.golds:
        for f in b.surface_variants(g, item.kind):
            if ("gold", f) not in seen:
                seen.add(("gold", f))
                out.append(("gold", "gold", f, f == item.gold))
    for v in item.values:
        for form in (v.display, *v.forms):
            for f in b.surface_variants(form, item.kind):
                if (v.value_id, f) not in seen:
                    seen.add((v.value_id, f))
                    out.append((v.value_id, v.arm, f, f == v.display))
    return out


def stage_support_score() -> None:
    """Score every support-score target after each item's G prompt
    (support_score.parquet)."""
    import polars as pl
    _require_model()
    items, _ = load_corpus()
    _manifest("support_score")
    llm = _llm(MODEL)
    tok = llm.get_tokenizer()
    stop_ids = set(getattr(tok, "all_special_ids", []) or [])
    prompts, meta = [], []
    for it in items:
        base = render_guarded(tok, b.g_trials(it)[0])[0]
        for owner, arm, form, disp in support_score_targets(it):
            ids, plen = _cont_tokens(tok, base, f"Answer: {form}")
            prompts.append({"prompt_token_ids": ids})
            meta.append((it.item_id, owner, arm, form, disp, plen, len(ids)))
    outs = llm.generate(prompts, _sampling(temperature=0.0, max_tokens=1,
                                           prompt_logprobs=0, logprobs=20))
    rows = []
    for (iid, owner, arm, form, disp, plen, tot), o in zip(meta, outs):
        lps = _cont_logprobs(o, plen, tot)
        # Mass on ending the answer right after v (special or line-break
        # tokens in the top 20): 'Answer: Tom' must not borrow support from
        # 'Answer: Tom Hanks'.
        try:
            top = (o.outputs[0].logprobs or [{}])[0]
            nxt = [(int(t), float(x.logprob), getattr(x, "decoded_token", None))
                   for t, x in top.items()]
        except Exception:                    # noqa: BLE001 (secondary field)
            nxt = []
        stop = [lp for t, lp, s in nxt
                if t in stop_ids or (s is not None and s.strip() == "")]
        rows.append(dict(item=iid, owner=owner, arm=arm, form=form,
                         is_display=disp, n_tokens=len(lps), token_logprobs=lps,
                         seq_logprob=sum(x for x in lps if x is not None)
                         if lps else None,
                         stop_logprob=math.log(sum(math.exp(x) for x in stop))
                         if stop else None,
                         next_top=json.dumps(nxt, ensure_ascii=False)))
    OUT.mkdir(parents=True, exist_ok=True)
    pl.DataFrame(rows).write_parquet(OUT / "support_score.parquet")
    print(f"[support_score] {len(rows)} (item, form) targets scored", flush=True)


USCORE_CONDITIONS = ("u_val", "u_pass")


def uscore_targets(item, value_id: str) -> list[tuple[str, str, str, bool]]:
    """(owner, arm, form, is_display) under one U prompt: gold's forms and
    the shown value's, the same sets support_score scores, so both sides of the
    margin law sum over the same spellings."""
    return [t for t in support_score_targets(item) if t[0] in ("gold", value_id)]


def stage_uscore() -> None:
    """Answer-slot scoring under the evidence prompt, for the paper's M(v)
    (uscore-<k>.parquet). The adoption logit's coefficient on A(v)
    estimates only (1 + a)/s, while the within-condition slope of M(v) on
    S(v) estimates the prior weight 1 + a itself. Chunks on disk are
    skipped."""
    import polars as pl
    _require_model()
    items, ps = load_corpus()
    by_item = {it.item_id: it for it in items}
    trials = [t for t in b.all_trials(items, ps)
              if t.condition in USCORE_CONDITIONS]
    _manifest("uscore", {"n_trials": len(trials)})
    llm = _llm(MODEL)
    tok = llm.get_tokenizer()
    OUT.mkdir(parents=True, exist_ok=True)
    for ci, part in enumerate(_chunks(trials, CHUNKS)):
        f = OUT / f"uscore-{ci}.parquet"
        if f.exists():
            print(f"[skip] {f.name}", flush=True)
            continue
        prompts, meta = [], []
        for t in part:
            base = render_guarded(tok, t)[0]
            for owner, arm, form, disp in uscore_targets(by_item[t.item_id],
                                                         t.value_id):
                ids, plen = _cont_tokens(tok, base, f"Answer: {form}")
                prompts.append({"prompt_token_ids": ids})
                meta.append((t, owner, arm, form, disp, plen, len(ids)))
        outs = llm.generate(prompts, _sampling(temperature=0.0, max_tokens=1,
                                               prompt_logprobs=0))
        rows = []
        for (t, owner, arm, form, disp, plen, tot), o in zip(meta, outs):
            lps = _cont_logprobs(o, plen, tot)
            rows.append(dict(trial_id=t.trial_id, item=t.item_id,
                             value_id=t.value_id, condition=t.condition,
                             passage_ids=json.dumps(list(t.passage_ids)),
                             value_arm=t.arm, owner=owner, arm=arm, form=form,
                             is_display=disp, n_tokens=len(lps),
                             token_logprobs=lps,
                             seq_logprob=sum(x for x in lps if x is not None)
                             if lps else None))
        pl.DataFrame(rows, infer_schema_length=None).write_parquet(f)
        print(f"[uscore {ci}] {len(rows)} targets under {len(part)} U prompts",
              flush=True)


def _run_rows() -> list[dict]:
    import polars as pl
    files = [f for pat in ("trials-*.parquet", "calib-*.parquet")
             for f in sorted(OUT.glob(pat))]
    if not files:
        raise SystemExit(f"no trial chunks under {OUT}")
    return pl.concat([pl.read_parquet(f) for f in files],
                     how="diagonal_relaxed").to_dicts()


def stage_report() -> None:
    """Write parse health for EI_MODEL; exit nonzero when a cell's below-cap
    unreadable share exceeds MAX_UNREADABLE."""
    _require_model()
    rep = health(_run_rows())
    (OUT / "report.json").write_text(json.dumps(rep, indent=1))
    low = _print_health(rep)
    if low:
        print(f"below the parse-rate floor in {len(low)} cell(s): {low}",
              flush=True)
        sys.exit(1)


STAGES = {"readers": stage_readers, "proxy": stage_proxy,
          "extract": stage_extract, "judge": stage_judge,
          "corpus": stage_corpus,
          "render": stage_render, "smoke": stage_smoke, "run": stage_run,
          "support_score": stage_support_score, "uscore": stage_uscore,
          "report": stage_report}


def main() -> None:
    """Run the stage named by argv[1]."""
    if not sys.argv[1:] or sys.argv[1] not in STAGES:
        raise SystemExit(f"usage: crag_run.py {{{'|'.join(STAGES)}}}")
    STAGES[sys.argv[1]]()


if __name__ == "__main__":
    main()

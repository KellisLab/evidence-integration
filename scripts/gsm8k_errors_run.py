"""The models' own GSM8K errors, shown back to each model as references.

Each receiver is shown wrong values that the twelve models produced on the
same item in the word-problem calibration samples: its own attractor, a
sibling's, another family's, and a magnitude-matched control value
(gsm8k_errors_tasks builds the candidates). Trials use the word-problem
reference prompts with terse answers.

Stages (argv[1]):
  corpus   Model-free. Builds every receiver's candidate sets from the twelve
           models' calibration parquets, GSM8K-Platinum gold and the
           word-problem corpus. Writes corpus.json, corpus-report.json (counts
           and input hashes) and predictions.json (calibration-only
           quantities per receiver). A later run rebuilds the corpus and
           fails if it differs from corpus.json.
  render   Model-free. Renders every trial of EI_MODEL through its chat
           template with all prompt guards, reports failures, and exits
           nonzero if any trial fails.
  smoke    Greedy generation on a fixed seeded subset of the receiver's items
           (gsm8k_errors_tasks.smoke_items). Stores raw text, parse status and
           cap hits; no labels are computed.
  run      Every trial of the receiver, greedy, in chunks. Chunks already on
           disk are skipped, so a restarted job resumes.
  support_score
           Support score A(v), the log-probability of `Answer: v` under the
           item's terse G prompt, for gold and every candidate value.
  predict  Model-free, needs `support_score` for every receiver. Fits the
           word-problem adoption curve (logistic in the margin A(v) - A(gold)) on the
           designed wrong references, applies it to every natural candidate,
           and writes predictions-full.json and predictions-full.md.
  report   Parse health per cell over the run chunks. Exits nonzero when a
           U cell's below-cap unreadable share exceeds MAX_UNREADABLE.

Order: corpus, render and smoke, support_score for all twelve receivers, predict,
run.

The engine, sampling, generation rows, parse health and continuation scoring
are imported from processbench_run. Replies are labelled by `classify` below,
the word-problem answer and verdict parsers on the raw reply.

Usage: gsm8k_errors_run.py {corpus|render|smoke|run|support_score|predict|report}

Env: EI_MODEL (Hugging Face model id), EI_TENSOR_PARALLEL (number of GPUs the
model is split across), EI_RUNS (output root), EI_GSM8K_ERRORS_CAMPAIGN (default
gsm8k-errors-campaign),
EI_GSM8K_ERRORS_CALIBRATION (word-problem calibration directory, default
$EI_RUNS/gsm1-campaign if it exists, else data/realworld/gsm1-calib),
EI_PROCESSBENCH_DATA (word-problem corpus and Platinum, read as in
processbench_run).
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

import processbench_run as processbench                                       # noqa: E402
from evidence_integration import gsm8k_errors_tasks as b                                   # noqa: E402
from evidence_integration.processbench_prompts import render_guarded                        # noqa: E402
from evidence_integration.word_problems_checks import (classify_c, classify_u,  # noqa: E402
                                                       parse_answer, parse_verdict)
from processbench_run import (MODEL, SCRATCH, TAG, TP, _chunks, _cont_tokens,  # noqa: E402
                     _generate, _llm, _print_health, _require_model,
                     _sampling, _tokenizer, health)

CAMP = SCRATCH / os.environ.get("EI_GSM8K_ERRORS_CAMPAIGN", "gsm8k-errors-campaign")
OUT = CAMP / TAG
_SCRATCH_CALIB = SCRATCH / "gsm1-campaign"
CALIB = Path(os.environ.get("EI_GSM8K_ERRORS_CALIBRATION", _SCRATCH_CALIB if _SCRATCH_CALIB.exists()
                            else ROOT / "data/realworld/gsm1-calib"))
MAX_TOKENS = processbench.MAX_TOKENS["terse"]      # every trial is terse
CHUNKS = 8
MAX_MODEL_LEN = processbench.MAX_MODEL_LEN
MAX_UNREADABLE = processbench.MAX_UNREADABLE


def classify(trial, raw: str) -> tuple[str, str, str | None]:
    """Return (status, label, parsed) for one reply, read by the word-problem
    parsers on the raw text: a judge reply as a verdict, any other reply as
    an answer."""
    if trial.task == "C":
        v = parse_verdict(raw)
        return v.status, classify_c(v, trial.verdict_truth), v.verdict
    p = parse_answer(raw)
    shown = trial.shown if trial.task == "U" else None
    return (p.status, classify_u(p, trial.gold, shown),
            None if p.value is None else str(p.value))


def parse_status(trial, raw: str) -> str:
    """Parse status alone: readable or not, with no outcome attached."""
    return (parse_verdict(raw) if trial.task == "C" else parse_answer(raw)).status


# --------------------------------------------------------------- plumbing --
def _require_receiver() -> None:
    _require_model()
    if TAG not in b.MODELS:
        raise SystemExit(f"{TAG} is not one of the twelve models: {sorted(b.MODELS)}")


def _manifest(stage: str, extra: dict | None = None) -> None:
    out = CAMP if stage in ("corpus", "predict") else OUT
    out.mkdir(parents=True, exist_ok=True)
    start = time.strftime("%Y-%m-%dT%H:%M:%S")
    man = dict(stage=stage, model=MODEL or None, tp=TP, tag=TAG or None,
               max_tokens=MAX_TOKENS, chunks=CHUNKS, max_model_len=MAX_MODEL_LEN,
               formats=b.FORMATS, start=start, **(extra or {}))
    for mod in ("torch", "vllm", "transformers"):
        try:
            man[f"{mod}_version"] = __import__(mod).__version__
        except Exception:
            man[f"{mod}_version"] = None
    (out / f"run-manifest-{stage}-{start.replace('-', '').replace(':', '')}.json").write_text(
        json.dumps(man, indent=1))


def assert_run_config() -> None:
    """Record the token budget, chunking and formats in run-config.json, and
    fail if a restarted run finds different values there, so one output
    directory never mixes two configurations."""
    want = {"max_tokens": MAX_TOKENS, "chunks": CHUNKS,
            "max_model_len": MAX_MODEL_LEN, "formats": b.FORMATS}
    f = OUT / "run-config.json"
    if f.exists():
        old = json.loads(f.read_text())
        if old != json.loads(json.dumps(want)):
            raise RuntimeError(f"run config changed since the first "
                               f"checkpoint: {old} != {want}")
    f.parent.mkdir(parents=True, exist_ok=True)
    f.write_text(json.dumps(want, indent=1))


# ----------------------------------------------------------------- inputs --
def _calib_files(tag: str) -> list[Path]:
    files = sorted((CALIB / tag).glob("calib-*.parquet"))
    if not files:
        raise SystemExit(f"no calibration parquets under {CALIB / tag}")
    return files


def load_calib() -> dict[str, dict[str, list[tuple[int, str | None]]]]:
    """Calibration draws per model tag, resampled rows dropped:
    item -> [(sample index, parsed value)]."""
    import polars as pl
    out: dict = {}
    for tag in b.MODELS:
        df = pl.concat([pl.read_parquet(f) for f in _calib_files(tag)],
                       how="diagonal_relaxed")
        df = df.filter(~pl.col("resampled")).select("item", "sample", "value")
        d: dict = {}
        for item, s, v in df.iter_rows():
            d.setdefault(item, []).append((s, v))
        out[tag] = d
    return out


def load_word_problems_support_score() -> dict[str, dict[tuple[str, int], float]]:
    """Word-problem support scores A(v) per model tag, keyed (item, value).
    Used for predictions.json and for fitting the adoption curve; a tag
    without support_score.parquet maps to an empty dict."""
    import polars as pl
    out: dict = {}
    for tag in b.MODELS:
        f = CALIB / tag / "support_score.parquet"
        if not f.exists():
            out[tag] = {}
            continue
        a = pl.read_parquet(f)
        out[tag] = {(i, int(v)): lp for i, v, lp in
                    zip(a["item"], a["value"], a["seq_logprob"])}
    return out


def load_word_problems_sweep(tag: str) -> list[dict]:
    """One model's word-problem U sweep rows (sweep-*.parquet, written by
    word_problems_run.py), with the fields the adoption-curve fit reads."""
    import polars as pl
    files = sorted((CALIB / tag).glob("sweep-*.parquet"))
    if not files:
        raise SystemExit(f"no word-problem sweep parquets under {CALIB / tag}")
    df = pl.concat([pl.read_parquet(f) for f in files], how="diagonal_relaxed")
    return df.select("item", "shown", "truth", "label", "condition", "channel",
                     "resampled").to_dicts()


def load_gsm8k_errors_support_score(tag: str) -> dict[tuple[str, int], float] | None:
    """This experiment's A(v) for one receiver, keyed (item, value), or None
    when its support_score.parquet does not exist yet."""
    import polars as pl
    f = CAMP / tag / "support_score.parquet"
    if not f.exists():
        return None
    a = pl.read_parquet(f)
    return {(i, int(v)): lp for i, v, lp in
            zip(a["item"], a["value"], a["seq_logprob"]) if lp is not None}


def _load_word_problems_and_platinum():
    import polars as pl
    gsm1 = [json.loads(line) for line in
            (processbench.DATA / processbench.INPUTS["gsm1_corpus"]).read_text().splitlines()
            if line]
    plat = pl.read_parquet(processbench.DATA / processbench.INPUTS["platinum"]).to_dicts()
    return gsm1, plat


def input_hashes() -> dict:
    """SHA-256 of the word-problem corpus, Platinum, and all calibration parquets."""
    out = {k: processbench.b.sha256_file(processbench.DATA / processbench.INPUTS[k])
           for k in ("gsm1_corpus", "platinum")}
    h = hashlib.sha256()
    for tag in b.MODELS:
        for f in _calib_files(tag):
            h.update(f"{tag}/{f.name}".encode() + b"\0" + f.read_bytes() + b"\0")
    out["calibration"] = h.hexdigest()
    return out


# ----------------------------------------------------------------- stages --
def build() -> tuple[list, dict]:
    """Build and check the corpus from the inputs; returns (items, report)."""
    gsm1, plat = _load_word_problems_and_platinum()
    items, rep = b.build_corpus(load_calib(), gsm1, plat)
    b.check_items(items)
    return items, rep


def stage_corpus() -> dict:
    """Write corpus.json (or check a rebuild against it), the corpus report and predictions.json."""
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
    counts = {}
    for r in b.MODELS:
        trials, excluded = b.all_trials(items, r)
        counts[r] = dict(n_trials=len(trials), n_tool_excluded=len(excluded),
                         n_support_score_targets=len(b.support_score_targets(items, r)),
                         source_sets=b.exclusive_rows(items, r))
    rep = {**rep, "trials": counts, "corpus_sha256": h,
           "inputs_sha256": input_hashes(),
           "calib_dir": CALIB.name, "data_dir": processbench.DATA.name}
    (CAMP / "corpus-report.json").write_text(json.dumps(rep, indent=1))
    pred = b.predictions(items, load_word_problems_support_score())
    (CAMP / "predictions.json").write_text(json.dumps(pred, indent=1))
    _manifest("corpus")
    print(json.dumps({k: v for k, v in rep.items() if k != "receivers"},
                     indent=1), flush=True)
    for r, p in rep["receivers"].items():
        print(f"[corpus] {r}: {p['n_items']} items, {p['n_candidates']} "
              f"candidates, {counts[r]['n_trials']} trials", flush=True)
    return rep


def load_corpus() -> list:
    """Rebuild the corpus from the inputs and return it, failing if it differs
    from corpus.json."""
    f = CAMP / "corpus.json"
    if not f.exists():
        raise SystemExit("no persisted corpus; run `corpus` first")
    items, _ = build()
    if b.corpus_payload(items) != f.read_text():
        raise RuntimeError("rebuilt corpus differs from the persisted one: "
                           "code or inputs moved")
    return items


def stage_render() -> None:
    """Render every trial of the receiver and tally guard failures."""
    _require_receiver()
    items = load_corpus()
    trials, excluded = b.all_trials(items, TAG)
    tok = _tokenizer()
    fails = Counter()
    examples: dict = {}
    for t in trials:
        try:
            text, _ = render_guarded(tok, t)
        except Exception as exc:             # noqa: BLE001 - tallied, shown
            key = (t.condition, t.channel, str(exc).split(": ", 1)[-1][:60])
            fails[key] += 1
            continue
        examples.setdefault(str((t.task, t.channel, t.fmt)), str(text))
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "render-examples.json").write_text(json.dumps(examples, indent=1))
    print(f"[render] {TAG}: {len(trials)} trials, {len(excluded)} TOOL cells "
          f"excluded (value in question), {sum(fails.values())} guard "
          f"failures", flush=True)
    for k, v in fails.most_common(10):
        print(f"   {v:5d} {k}", flush=True)
    if fails:
        sys.exit(1)


def stage_smoke() -> None:
    """Generate the smoke subset without labels and write smoke.parquet and its parse health."""
    import polars as pl
    _require_receiver()
    items = load_corpus()
    trials, _ = b.all_trials(items, TAG, only=b.smoke_items(items, TAG))
    _manifest("smoke", {"n_trials": len(trials)})
    llm = _llm(MODEL)
    rows = _generate(llm, trials, MAX_TOKENS, labels=False,
                     classify=classify, parse_status=parse_status)
    OUT.mkdir(parents=True, exist_ok=True)
    pl.DataFrame(rows, infer_schema_length=None).write_parquet(
        OUT / "smoke.parquet")
    rep = health(rows)
    (OUT / "smoke-health.json").write_text(json.dumps(rep, indent=1))
    print(f"[smoke] {TAG}: {len(rows)} trials (labels not computed)",
          flush=True)
    _print_health(rep)


def stage_run() -> None:
    """Generate and label every trial of the receiver into trials-<k>.parquet chunks."""
    import polars as pl
    _require_receiver()
    items = load_corpus()
    trials, excluded = b.all_trials(items, TAG)
    assert_run_config()
    _manifest("run", {"n_trials": len(trials), "n_excluded": len(excluded)})
    llm = _llm(MODEL)
    for ci, part in enumerate(_chunks(trials, CHUNKS)):
        f = OUT / f"trials-{ci}.parquet"
        if f.exists():
            print(f"[skip] {f.name}", flush=True)
            continue
        rows = _generate(llm, part, MAX_TOKENS, labels=True,
                         classify=classify, parse_status=parse_status)
        pl.DataFrame(rows, infer_schema_length=None).write_parquet(f)
        print(f"[run {ci}] {len(rows)} trials", flush=True)


def stage_support_score() -> None:
    """Score log P(`Answer: v`) under the terse G prompt for gold and every
    candidate value; seq_logprob sums the defined token log-probabilities."""
    import polars as pl
    _require_receiver()
    items = load_corpus()
    targets = b.support_score_targets(items, TAG)
    _manifest("support_score", {"n_targets": len(targets)})
    llm = _llm(MODEL)
    tok = llm.get_tokenizer()
    prompts, meta, base = [], [], {}
    for it, v in targets:
        if it.item_id not in base:
            base[it.item_id] = render_guarded(tok, b.g_trial(it))[0]
        ids, plen = _cont_tokens(tok, base[it.item_id], f"Answer: {v}")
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


def stage_predict() -> dict:
    """Predicted adoption per receiver from A(v) alone (gsm8k_errors_tasks.predict_receiver).
    The output is marked partial when any receiver has no support_score.parquet."""
    items = load_corpus()
    word_problems_asc = load_word_problems_support_score()
    full = dict(generated=time.strftime("%Y-%m-%dT%H:%M:%S"),
                corpus_sha256=hashlib.sha256(
                    b.corpus_payload(items).encode()).hexdigest(),
                receivers={}, missing=[])
    for r in b.MODELS:
        asc = load_gsm8k_errors_support_score(r)
        if asc is None:
            full["missing"].append(r)
            print(f"[predict] {r}: no support_score.parquet yet", flush=True)
            continue
        pred = b.predict_receiver(items, r, load_word_problems_sweep(r), word_problems_asc[r], asc)
        full["receivers"][r] = pred
        h = pred["fit"].get("held_out", {})
        print(f"[predict] {r}: slope {pred['fit']['slope_per_nat']:+.4f}/nat, "
              f"held-out log loss {h.get('log_loss')}, max rung err "
              f"{h.get('rung_abs_err_max')}; margins with coverage "
              f"{pred['n_with_margin']}/{pred['n_candidates']}; predicted "
              f"{pred['predicted_exclusive']}", flush=True)
    full["partial"] = bool(full["missing"])
    (CAMP / "predictions-full.json").write_text(json.dumps(full, indent=1))
    (CAMP / "predictions-full.md").write_text(b.predictions_markdown(full))
    _manifest("predict", {"partial": full["partial"], "missing": full["missing"]})
    if full["partial"]:
        print(f"[predict] partial: {len(full['missing'])} receivers without "
              "support_score; the analysis reads predictions-full.json only when every "
              "receiver has one", flush=True)
    return full


def stage_report() -> None:
    """Parse health over the run chunks; exits 1 when a U cell's below-cap
    unreadable share exceeds MAX_UNREADABLE."""
    import polars as pl
    _require_receiver()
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


STAGES = {"corpus": stage_corpus, "render": stage_render, "smoke": stage_smoke,
          "run": stage_run, "support_score": stage_support_score, "predict": stage_predict,
          "report": stage_report}


def main() -> None:
    """Run the stage named in argv[1]."""
    if not sys.argv[1:] or sys.argv[1] not in STAGES:
        raise SystemExit(f"usage: gsm8k_errors_run.py {{{'|'.join(STAGES)}}}")
    STAGES[sys.argv[1]]()


if __name__ == "__main__":
    main()

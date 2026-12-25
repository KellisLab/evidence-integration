"""Arithmetic experiment for one model: calibrate, select items, sweep.

Calibration draws 48 samples per corpus item at temperature 0.7 with no
candidate shown and scores each as parsed answer == truth. Per-item
competence comes from a cross-fit split of those samples, and the sweep set
is drawn from the frontier items. The sweep runs each sweep item under every
condition of the channel-claim format preset with greedy decoding, writes
schema-validated records that keep the raw reply, and ends with an anomaly
report. Output is written in chunks, and chunks already on disk are skipped,
so a restarted job resumes where it stopped.

Reads freeze-manifest.json, corpus.json and the GATE-PASSED marker from
$EI_RUNS/$EI_ARITHMETIC_CAMPAIGN (default ac2-campaign), written by arithmetic_prepare.py, and
writes to $EI_RUNS/$EI_ARITHMETIC_CAMPAIGN/<model tag>/. EI_MODEL is the Hugging Face model
id, EI_TENSOR_PARALLEL the number of GPUs the model is split across.

Usage: arithmetic_run.py campaign
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / "src"))

from evidence_integration.arithmetic_tasks import SEED, ArithmeticItem                    # noqa: E402
from evidence_integration.arithmetic_competence import crossfit                    # noqa: E402
from evidence_integration.arithmetic_orchestration import (PRESET_CHANNEL_CLAIM,     # noqa: E402
                                    anomaly_screen, assert_frontier_floor,
                                    build_trials, complete_trial,
                                    select_sweep_items)
from evidence_integration.arithmetic_parser import parse_answer                     # noqa: E402
from evidence_integration.arithmetic_prompts import build_messages, render_guarded  # noqa: E402

MODEL = os.environ["EI_MODEL"]
TP = int(os.environ.get("EI_TENSOR_PARALLEL", "1"))
TAG = MODEL.split("/")[-1].lower().replace(".", "")
FAMILY = ("llama" if "lama" in MODEL.lower() else
          "qwen" if "wen" in MODEL.lower() else
          "gemma" if "emma" in MODEL.lower() else
          "mistral" if "istral" in MODEL.lower() else "other")
SCRATCH = Path(os.environ.get("EI_RUNS",
                              Path.home() / "evidence-integration-runs"))
CAMP = SCRATCH / os.environ.get("EI_ARITHMETIC_CAMPAIGN", "ac2-campaign")
OUT = CAMP / TAG
N_CAL, CAL_CHUNKS, SWEEP_CHUNKS, FLOOR, CAP = 48, 4, 4, 600, 720


def _manifest():
    f = CAMP / "freeze-manifest.json"
    if not f.exists() or not (CAMP / "GATE-PASSED").exists():
        raise RuntimeError(f"no freeze-manifest.json or GATE-PASSED in {CAMP}; "
                           "run arithmetic_prepare.py first")
    return json.loads(f.read_text())


def _corpus() -> list[ArithmeticItem]:
    return [ArithmeticItem(**d) for d in json.loads((CAMP / "corpus.json").read_text())]


def _fix(items):
    """Restore the tuple fields that a JSON round-trip turns into lists."""
    return [ArithmeticItem(**{**it.to_dict(),
                       "ops": tuple(it.ops),
                       "intermediates": tuple(it.intermediates)})
            for it in items]


def _llm():
    from vllm import LLM

    from engine_prompts import wrap_llm
    return wrap_llm(LLM(model=MODEL, dtype="bfloat16", max_model_len=4096,
                        gpu_memory_utilization=0.9, tensor_parallel_size=TP))


def _chunks(seq, n):
    k = (len(seq) + n - 1) // n
    return [seq[i * k:(i + 1) * k] for i in range(n)]


def calibrate(llm, corpus):
    """Sample N_CAL no-candidate replies per item; write calib-<k>.parquet."""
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
        outs = llm.generate(prompts, SamplingParams(
            temperature=0.7, n=N_CAL, max_tokens=24, seed=SEED + ci))
        rows = []
        for it, o in zip(its, outs):
            assert len(o.outputs) == N_CAL
            for si, seq in enumerate(o.outputs):
                p = parse_answer(seq.text)
                rows.append(dict(item=it.idx, sample=si,
                                 raw=seq.text.strip()[:80], status=p.status,
                                 outcome=int(p.value == it.truth)))
        pl.DataFrame(rows).write_parquet(f)
        print(f"[calib {ci}] {len(rows)} rows", flush=True)


def finish(corpus):
    """Compute competence, check the frontier floor, choose the sweep items.

    Writes competence.parquet and frontier.json.
    """
    import polars as pl
    df = pl.concat([pl.read_parquet(OUT / f"calib-{c}.parquet")
                    for c in range(CAL_CHUNKS)]).sort(["item", "sample"])
    comps = []
    for iid, grp in df.group_by("item", maintain_order=True):
        comps.append(crossfit(int(iid[0]), [bool(x) for x in
                                            grp.sort("sample")["outcome"]]))
    pl.DataFrame([dict(item=c.item, c_select=c.c_select, c_axis=c.c_axis,
                       n_select=c.n_select, n_axis=c.n_axis)
                  for c in comps]).write_parquet(OUT / "competence.parquet")
    # Fewer than FLOOR frontier items is an error. With EI_ARITHMETIC_FLOOR_MODE=flag
    # the run records the shortfall in frontier.json (floor_met false) and
    # sweeps the frontier items it has.
    try:
        n = assert_frontier_floor(comps, FLOOR)
    except RuntimeError as e:
        if os.environ.get("EI_ARITHMETIC_FLOOR_MODE") != "flag":
            raise
        from evidence_integration.arithmetic_competence import select_frontier
        n = len(select_frontier(comps))
        print(f"[finish] {e}; continuing under "
              f"EI_ARITHMETIC_FLOOR_MODE=flag", flush=True)
    sweep_ids, excluded = select_sweep_items(comps, corpus, cap=CAP)
    (OUT / "frontier.json").write_text(json.dumps(
        dict(n_frontier=n, floor=FLOOR, floor_met=n >= FLOOR,
             sweep_items=sweep_ids, excluded_templates=excluded)))
    if excluded:
        print(f"[finish] templates excluded from the sweep set: {excluded}",
              flush=True)
    print(f"[finish] frontier={n} sweep={len(sweep_ids)}", flush=True)


def sweep(llm, corpus):
    """Run all trials on the sweep items greedily; write sweep-<k>.parquet
    and anomaly.json."""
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
        outs = llm.generate(ts, SamplingParams(temperature=0.0, max_tokens=24))
        recs = [complete_trial(s, o.outputs[0].text)
                for s, o in zip(ss, outs)]
        pl.DataFrame(recs).write_parquet(f)
        print(f"[sweep {ci}] {len(recs)} trials", flush=True)
    all_recs = pl.concat([pl.read_parquet(OUT / f"sweep-{c}.parquet")
                          for c in range(SWEEP_CHUNKS)]).to_dicts()
    (OUT / "anomaly.json").write_text(json.dumps(anomaly_screen(all_recs),
                                                 indent=1))
    print(f"[done] {len(all_recs)} trials; anomaly report written", flush=True)


def main():
    m = _manifest()
    print(f"[campaign] {MODEL} TP={TP} config={m['config_hash'][:12]}",
          flush=True)
    OUT.mkdir(parents=True, exist_ok=True)
    corpus = _fix(_corpus())
    done = (OUT / "anomaly.json").exists()
    if done:
        print("[skip] campaign already complete", flush=True)
        return
    llm = _llm()
    calibrate(llm, corpus)
    if not (OUT / "frontier.json").exists():
        finish(corpus)
    sweep(llm, corpus)


if __name__ == "__main__":
    assert sys.argv[1:] == ["campaign"], "usage: arithmetic_run.py campaign"
    main()

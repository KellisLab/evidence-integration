#!/usr/bin/env python3
"""Science answers with room to work.

    EI_MODEL=... EI_TENSOR_PARALLEL=1 science_working_run.py run | plan
"""
import hashlib
import json
import os
import sys
import time
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts")]
import question_checks_run as q  # noqa: E402

s2, gcu = q.s2, q.gcu
OUT = s2.SCRATCH / "science-working" / q.TAG
BUDGET = s2.MAX_TOKENS["uwork"]
FAMS = (("phys2", "kin", 1), ("phys2", "cal", 1), ("qm1", "pt", 7), ("gen1", "ped", 5))
SOURCES = ("scripts/science_working_run.py", "scripts/heldout_runner.py")


def fam(p):
    return str(p.spec["cell"]).split(":")[0]


def trials():
    out = {}
    for mod in dict.fromkeys(m for m, _, _ in FAMS):
        cfg = q.MOD[mod][0]
        items = s2.load_split(cfg, "main")
        by_idx, by_cand = s2._index(items)
        plans = s2._u_plans(cfg, items)
        for m, f, step in FAMS:
            if m != mod:
                continue
            for ch in ("USER", "TOOL"):
                pp = [p for p in plans if fam(p) == f and p.spec["channel"] == ch and p.spec["condition"] != "correct"]
                assert pp, (mod, f, ch)
                out[(f, ch.lower())] = (cfg, pp[::step], by_idx, by_cand)
    return out


def generate(llm, name, cfg, plans, by_idx, by_cand):
    from vllm import SamplingParams
    tok = llm.get_tokenizer()
    ps = [s2._render_plan(cfg, tok, p, by_idx, by_cand, "working") for p in plans]
    t0 = time.time()
    outs = llm.generate(ps, SamplingParams(temperature=0.0, max_tokens=BUDGET))
    rows, k = [], 0
    for p, pr, o in zip(plans, ps, outs):
        x = o.outputs[0]
        n = len(x.token_ids or ())
        k += n
        rows.append(s2._row(gcu.complete_trial(p, x.text), dict(
            arm=name, n_out_tokens=n, budget=BUDGET, at_cap=n >= BUDGET, finish=x.finish_reason, prompt_text=str(pr))))
    print(f"[gen] {name} {len(rows)} in {time.time() - t0:.0f}s {k / max(1e-6, time.time() - t0):.0f} tok/s "
          f"{dict(Counter(r['status'] for r in rows))}", flush=True)
    return rows


def run():
    import polars as pl
    import vllm
    from vllm import LLM

    from engine_prompts import wrap_llm
    OUT.mkdir(parents=True, exist_ok=True)
    ts = trials()
    (OUT / f"manifest-{os.environ.get('SLURM_JOB_ID', 'solo')}.json").write_text(json.dumps(dict(
        model=q.MODEL, vllm=vllm.__version__, start=time.strftime("%Y-%m-%dT%H:%M:%S"), node=os.environ.get("SLURMD_NODENAME"),
        trials={"-".join(k): len(v[1]) for k, v in ts.items()},
        sources={s: hashlib.sha256((ROOT / s).read_bytes()).hexdigest() for s in SOURCES}), indent=1))
    todo = [(k, v) for k, v in ts.items() if not (OUT / f"room-{k[0]}-{k[1]}.parquet").exists()]
    print(f"[plan] {sum(len(v[1]) for v in ts.values())} trials, {len(todo)} files to do", flush=True)
    if todo:
        llm = wrap_llm(LLM(model=q.MODEL, dtype="bfloat16", max_model_len=q.MAX_LEN, gpu_memory_utilization=0.9,
                           tensor_parallel_size=q.TP))
        for k, v in todo:
            f = OUT / f"room-{k[0]}-{k[1]}.parquet"
            rows = generate(llm, f"room-{k[0]}-{k[1]}", *v)
            tmp = f.with_suffix(f".tmp{os.getpid()}")
            pl.DataFrame(rows, infer_schema_length=None).write_parquet(tmp)
            tmp.rename(f)
    (OUT / "DONE").write_text(time.strftime("%Y-%m-%dT%H:%M:%S"))
    print("[done]", flush=True)


def plan():
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(q.MODEL)
    for k, (cfg, pp, bi, bc) in trials().items():
        ps = [str(s2._render_plan(cfg, tok, p, bi, bc, "working")) for p in pp]
        L = max(len(tok(x, add_special_tokens=False)["input_ids"]) for x in ps)
        assert L + BUDGET <= q.MAX_LEN
        print(k, len(pp), "items", len({p.spec["item"] for p in pp}), dict(Counter(p.spec["condition"] for p in pp)), "longest prompt", L)
        if k in (("pt", "user"), ("kin", "tool")):
            print(ps[0][-1500:], "\n-----")


if __name__ == "__main__":
    {"run": run, "plan": plan}[sys.argv[1]]()

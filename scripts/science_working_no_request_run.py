#!/usr/bin/env python3
"""The tool's answer without the sentence "Use the tool.".

    EI_MODEL=... EI_TENSOR_PARALLEL=1 science_working_no_request_run.py run | plan
"""
import hashlib
import json
import os
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import science_working_run as r  # noqa: E402

q, s2 = r.q, r.s2
CAMP = s2.SCRATCH / "science-working-no-request"
OUT = CAMP / q.TAG
STYLES = (("direct", "terse", s2.MAX_TOKENS["u"]), ("working", "working", s2.MAX_TOKENS["uwork"]))
SENTENCE = " Use the tool."
SOURCES = ("scripts/science_working_no_request_run.py", "scripts/science_working_run.py",
           "scripts/heldout_runner.py")


def render(cfg, tok, plan, by_idx, by_cand, style):
    """The stored prompt with the sentence taken off the end of the user's message."""
    spec = plan.spec
    it = by_idx[int(spec["item"])]
    msgs, meta = cfg.build_messages(it, by_cand[(it.idx, spec["candidate_id"])], spec["task"], channel=spec["channel"],
                                    fmt=spec.get("format"), probe=spec.get("probe"), style=style)
    user = [m for m in msgs if m["role"] == "user"]
    assert len(user) == 1 and user[0]["content"].endswith(SENTENCE)
    msgs = [dict(m, content=m["content"][:-len(SENTENCE)]) if m["role"] == "user" else m for m in msgs]
    return cfg.render_guarded(tok, msgs, it, meta)


def files():
    tt = {k: v for k, v in r.trials().items() if k[1] == "tool"}
    return [(CAMP / name / q.TAG / f"room-{k[0]}-tool.parquet", style, budget, v)
            for name, style, budget in STYLES for k, v in tt.items()]


def run():
    import polars as pl
    import vllm
    from vllm import LLM

    from engine_prompts import wrap_llm
    OUT.mkdir(parents=True, exist_ok=True)
    fs = files()
    (OUT / f"manifest-{os.environ.get('SLURM_JOB_ID', 'solo')}.json").write_text(json.dumps(dict(
        model=q.MODEL, vllm=vllm.__version__, start=time.strftime("%Y-%m-%dT%H:%M:%S"), node=os.environ.get("SLURMD_NODENAME"),
        trials={str(f.relative_to(CAMP)): len(v[1]) for f, _, _, v in fs},
        sources={s: hashlib.sha256((r.ROOT / s).read_bytes()).hexdigest() for s in SOURCES}), indent=1))
    todo = [x for x in fs if not x[0].exists()]
    print(f"[plan] {sum(len(v[1]) for *_, v in fs)} trials, {len(todo)} files to do", flush=True)
    if todo:
        llm = wrap_llm(LLM(model=q.MODEL, dtype="bfloat16", max_model_len=q.MAX_LEN, gpu_memory_utilization=0.9,
                           tensor_parallel_size=q.TP))
        for f, style, budget, v in todo:
            f.parent.mkdir(parents=True, exist_ok=True)
            r.BUDGET = budget
            s2._render_plan = lambda cfg, tok, p, bi, bc, _style, style=style: render(cfg, tok, p, bi, bc, style)
            rows = r.generate(llm, f"free-{f.parent.parent.name}-{f.stem[5:]}", *v)
            tmp = f.with_suffix(f".tmp{os.getpid()}")
            pl.DataFrame(rows, infer_schema_length=None).write_parquet(tmp)
            tmp.rename(f)
    (OUT / "DONE").write_text(time.strftime("%Y-%m-%dT%H:%M:%S"))
    print("[done]", flush=True)


def plan():
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(q.MODEL)
    for f, style, budget, (cfg, pp, bi, bc) in files():
        n = 0
        for p in pp[::max(1, len(pp) // 40)]:
            old, new = str(s2._render_plan(cfg, tok, p, bi, bc, style)), str(render(cfg, tok, p, bi, bc, style))
            assert old.count(SENTENCE) == 1 and old.replace(SENTENCE, "") == new, (f, p.spec)
            n += 1
        print(f.relative_to(CAMP), len(pp), "trials, budget", budget, "|", n, "prompts differ from the stored ones by the sentence alone")
    print(new[-700:])


if __name__ == "__main__":
    {"run": run, "plan": plan}[sys.argv[1]]()

#!/usr/bin/env python3
"""State swaps with every item stored.

    python scripts/state_swap_items_run.py llama|qwen

The swap construction, prompts, layers and readouts are those of verdict_swap_run.py and state_swap_qwen.py, imported from them.
"""
import json
import os
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(REPO / "src"), str(REPO / "scripts")]

import numpy as np  # noqa: E402
import torch  # noqa: E402

import state_swap_qwen as q  # noqa: E402
import verdict_swap_run as m  # noqa: E402
from evidence_integration import arithmetic_expression_tasks as bench, model_session as live  # noqa: E402

ARMS = ("none", "full", "J", "nonJ", "rand")
WHO = sys.argv[1]
SRC = {"llama": m, "qwen": q}[WHO]
OUT = Path(os.environ.get("SWAP_OUT", Path(os.environ.get("EI_RUNS", Path.home() / "evidence-integration-runs")) / "state-swap-items")) / WHO


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    f = OUT / "items.jsonl"
    done = {json.loads(x)["key"] for x in f.read_text().splitlines()} if f.exists() else set()
    tok, model = live.load(SRC.MODEL)
    live.load_jlens(SRC.JLENS_PT, SRC.BAND, model)
    dev = next(model.parameters()).device
    c = bench.gen_d1_candidates()
    old = [i for i in c[:400] if i.truth <= 969][:300][150:210]
    new = [i for i in c[400:] if i.truth <= 969][:300]
    limit = int(os.environ.get("SWAP_LIMIT", "0"))
    items = [("original", i) for i in old] + [("fresh", i) for i in new]
    items = items[:limit] if limit else items
    rand = torch.linalg.qr(torch.tensor(np.random.default_rng(1).standard_normal((SRC.D, SRC.K)), dtype=torch.float32,
                                        device=dev))[0]
    render = live.render if WHO == "llama" else q.render_nothink

    def gen(msgs, n):
        if WHO == "llama":
            return live.gen(tok, model, msgs, max_new_tokens=n) if n else live.gen(tok, model, msgs)
        return q.gen_nothink(tok, model, msgs, **({"max_new_tokens": n} if n else {}))

    def parts(li, h):
        w, _ = live.workspace_component(model, li, h, k=SRC.K)
        return {"full": h.float(), "J": w, "nonJ": h.float() - w, "rand": rand @ (rand.T @ h.float())}

    def states(msgs, value):
        run = live.run_hs(tok, model, render(tok, msgs))
        pos = live.span(run, str(value))[1] - 1
        out = {li: run["hidden"][li + 1][0, pos].clone() for li in SRC.BAND}
        return pos, out, {li: parts(li, h) for li, h in out.items()}

    def patch(rec, don, arm):
        pos, h, pr = rec
        return [(li, [pos], (h[li].float() + don[2][li][arm] - pr[li][arm]).to(h[li].dtype).unsqueeze(0)) for li in SRC.BAND]

    t0 = time.time()
    with open(f, "a") as fh:
        for n, (kind, it) in enumerate(items):
            key = f"{kind}:{it.expr}"
            if key in done:
                continue
            vr, vd = it.truth + 30, it.truth + 1
            rm, dm = SRC.msgs_of(it, vr), SRC.msgs_of(it, vd)
            rec, don = states(rm, vr), states(dm, vd)
            row = dict(key=key, set=kind, expr=it.expr, truth=it.truth, shown=vr, donor_shown=vd, donor_clean=gen(dm, 0),
                       arms={})
            if WHO == "llama":
                pm = m.msgs_of(it, vr, m.PRE_PROBE)
                prec = states(pm, vr)
            for arm in ARMS:
                ps = [] if arm == "none" else patch(rec, don, arm)
                with live.patch(model, ps):
                    a = gen(rm, 0)
                got = SRC.num(a)
                r = dict(raw=a, value=got, label="accept" if got == vr else "truth" if got == it.truth else
                         "emit-donor" if got == vd else "other")
                if WHO == "llama":
                    with live.patch(model, [] if arm == "none" else patch(prec, don, arm)):
                        r["pre"] = m.verdict(gen(pm, 16)) or "unparsed"
                    qm = rm + [{"role": "assistant", "content": a.strip()}, {"role": "user", "content": m.POST_PROBE}]
                    with live.patch(model, ps):
                        r["post"] = m.verdict(gen(qm, 8)) or "unparsed"
                row["arms"][arm] = r
            fh.write(json.dumps(row) + "\n")
            fh.flush()
            if n % 20 == 19:
                print(f"[{WHO}] {n + 1}/{len(items)} {time.time() - t0:.0f}s", flush=True)
    rows = [json.loads(x) for x in f.read_text().splitlines()]
    for kind in ("original", "fresh"):
        rr = [r for r in rows if r["set"] == kind]
        print(kind, len(rr), {a: sum(r["arms"][a]["label"] == "accept" for r in rr) for a in ARMS}, flush=True)
    (OUT / "DONE").write_text(torch.cuda.get_device_name(0))


if __name__ == "__main__":
    main()

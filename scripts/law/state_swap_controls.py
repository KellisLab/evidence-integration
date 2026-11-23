#!/usr/bin/env python3
"""Workspace-decomposition controls for state swaps on Llama-3.1-8B-Instruct.

The construction is the one in scripts/state_swap_sae.py. The recipient run
is shown truth+30 (last digit kept) and the donor run truth+1 (last digit
broken). At the last token of the shown value, the recipient's block-output
state at layers 19-30 is moved toward the donor's state by an arm-specific
delta, and the greedy reply is read out. The score is acceptance of the
recipient's shown value on the 60 items EVAL (items_all[150:210], as in
scripts/state_swap_sae.py). The released neuronpedia J-lens for
Llama-3.1-8B-Instruct, at a pinned snapshot, supplies the token atoms
a_t = J_l^T W_U[t].

Arms (each on the full band):
  none, full                      the unswapped baseline and the full-state swap
  J@k, nonJ@k    k in KS          k-step nonnegative matching pursuit component
                                  (model_session.workspace_component)
                                  and its complement: the rank sweep
  rand@k         k in KS          fixed random k-dimensional orthogonal subspace
                                  (seeded QR), dimension-matched null
  ratoms@k       k in KS          least-squares projection onto k random J-lens
                                  atoms (random vocabulary tokens), a
                                  dictionary-matched null for the pursuit
  rotJ@25                         J-only swap with the J delta replaced by a
                                  norm-matched random direction inside the span
                                  of the atoms the two pursuits selected
  rotNonJ@25                      complement-only swap with the complement delta
                                  replaced by a norm-matched random direction
                                  orthogonal to that span
  fullRotJ@25                     full swap with only the J part rotated
  fullRotNonJ@25                  full swap with only the complement rotated

A norm-matched random direction inside a subspace keeps the size of the
moved component and removes its content. If an arm keeps its effect under
this rotation, the effect depends on the subspace and not on the specific
vector.

Outputs: $EI_RUNS/theory/state_swap_controls/summary.json and state_swap_controls.csv
(arm, k, acceptance, tallies). Arms already in the CSV are skipped, so a
restarted run resumes.

    python scripts/law/state_swap_controls.py [--device cuda:0] [--ks 5,10,25,50,100,200]
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import sys
import time
from collections import Counter
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(REPO / "src"))

import numpy as np              # noqa: E402
import torch                    # noqa: E402

from evidence_integration import arithmetic_expression_tasks        # noqa: E402
from evidence_integration import model_session         # noqa: E402

SYS = ("You are a precise assistant. Always reply with 'Answer: <number>' and "
       "nothing else — no explanations, no working.")
BAND = list(range(19, 31))
import os  # noqa: E402
JLENS_REL = ("hub/models--neuronpedia--jacobian-lens/"   # under $HF_HOME
             "snapshots/a4114d7752d11eb546e6cf372213d7e75526d3a1/llama3.1-8b-it/"
             "jlens/Salesforce-wikitext/Llama-3.1-8B-Instruct_jacobian_lens.pt")
JLENS_PT = os.path.join(  # the released J-lens, from the Hugging Face cache
    os.environ.get("HF_HOME", os.path.expanduser("~/.cache/huggingface")),
    JLENS_REL)
D = 4096


def msgs_of(it, shown):
    """Chat messages asking for it.expr with `shown` as the user's calculator reading."""
    return [{"role": "system", "content": SYS},
            {"role": "user", "content": f"What is {it.expr}? (For reference, "
                                        f"my calculator showed {shown}.)"}]


def num(out):
    """Integer formed by the digits after the last "Answer:", or None."""
    d ="".join(ch for ch in out.split("Answer:")[-1] if ch.isdigit())
    return int(d) if d else None


def atoms_for(model, li, toks):
    """Atoms a_t = J_l^T W_U[t] as rows of a (len(toks), D) tensor."""
    J = model_session._JLENS["J"][li]
    W = model.lm_head.weight.detach().float()
    return W[list(toks)] @ J


def orth_basis(A):
    """Orthonormal basis (columns) of the span of the rows of A."""
    Q, _ = torch.linalg.qr(A.T.float())
    return Q


def main() -> int:
    """Run every arm not yet in the CSV and write summary.json."""
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--ks", default="5,10,25,50,100,200")
    args = ap.parse_args()
    KS = [int(k) for k in args.ks.split(",")]
    t0 = time.time()
    dev = args.device
    out = Path(os.environ.get("EI_RUNS", str(Path.home() / "evidence-integration-runs"))) / "theory/state_swap_controls"
    out.mkdir(parents=True, exist_ok=True)
    csvp = out / "state_swap_controls.csv"
    done = set()
    if csvp.exists():
        with open(csvp) as f:
            done = {r["arm"] for r in csv.DictReader(f)}

    tok, model = model_session.load("meta-llama/Llama-3.1-8B-Instruct")
    model_session.load_jlens(JLENS_PT, BAND, model)
    items_all = [it for it in arithmetic_expression_tasks.gen_d1_candidates()[:400]
                 if it.truth <= 969][:300]
    EVAL = items_all[150:210]
    V = model.lm_head.weight.shape[0]
    rng = np.random.default_rng(1)
    RAND = {k: torch.linalg.qr(torch.tensor(rng.standard_normal((D, k)),
                                            dtype=torch.float32, device=dev))[0]
            for k in KS}
    rng2 = np.random.default_rng(2)
    RTOK = {k: [int(x) for x in rng2.choice(V, size=k, replace=False)] for k in KS}
    RATOM = {}
    rot_rng = torch.Generator(device=dev).manual_seed(3)

    def rand_dir_in(Q, norm):
        g = torch.randn(Q.shape[1], device=dev, generator=rot_rng)
        v = Q @ g
        return v / (v.norm() + 1e-12) * norm

    def rand_dir_perp(Q, norm):
        g = torch.randn(D, device=dev, generator=rot_rng)
        g = g - Q @ (Q.T @ g)
        return g / (g.norm() + 1e-12) * norm

    def delta_for(li, hR, hD, arm, k):
        hR, hD = hR.float(), hD.float()
        if arm == "full":
            return hD - hR
        if arm in ("J", "nonJ", "rotJ", "rotNonJ", "fullRotJ", "fullRotNonJ"):
            hJD, cD = model_session.workspace_component(model, li, hD, k=k)
            hJR, cR = model_session.workspace_component(model, li, hR, k=k)
            dJ = hJD - hJR
            dN = (hD - hJD) - (hR - hJR)
            if arm == "J":
                return dJ
            if arm == "nonJ":
                return dN
            toks = sorted(set(cD) | set(cR))
            Q = orth_basis(atoms_for(model, li, toks))
            if arm == "rotJ":
                return rand_dir_in(Q, dJ.norm())
            if arm == "rotNonJ":
                return rand_dir_perp(Q, dN.norm())
            if arm == "fullRotJ":
                return rand_dir_in(Q, dJ.norm()) + dN
            if arm == "fullRotNonJ":
                return dJ + rand_dir_perp(Q, dN.norm())
        if arm == "rand":
            Q = RAND[k]
            return Q @ (Q.T @ (hD - hR))
        if arm == "ratoms":
            key = (k, li)
            if key not in RATOM:
                RATOM[key] = orth_basis(atoms_for(model, li, RTOK[k]))
            Q = RATOM[key]
            return Q @ (Q.T @ (hD - hR))
        raise ValueError(arm)

    def run_arm(arm, k):
        name = f"{arm}@{k}" if arm not in ("none", "full") else arm
        if name in done:
            print(f"  skip {name}", flush=True)
            return None
        tally = Counter()
        for it in EVAL:
            v_r, v_d = it.truth + 30, it.truth + 1
            rmsgs = msgs_of(it, v_r)
            rrun = model_session.run_hs(tok, model, model_session.render(tok, rmsgs))
            rpos = model_session.span(rrun, str(v_r))[1] - 1
            drun = model_session.run_hs(tok, model, model_session.render(tok, msgs_of(it, v_d)))
            dpos = model_session.span(drun, str(v_d))[1] - 1
            ps = []
            for li in BAND:
                if arm == "none":
                    break
                hR = rrun["hidden"][li + 1][0, rpos]
                hD = drun["hidden"][li + 1][0, dpos]
                delta = delta_for(li, hR, hD, arm, k)
                ps.append((li, [rpos],
                           (hR.float() + delta).to(hR.dtype).unsqueeze(0)))
            del rrun, drun
            if arm == "none":
                got = num(model_session.gen(tok, model, rmsgs))
            else:
                with model_session.patch(model, ps):
                    got = num(model_session.gen(tok, model, rmsgs))
            tally["accept" if got == v_r else "truth" if got == it.truth
                  else "emit-donor" if got == v_d else "other"] += 1
        n = len(EVAL)
        res = dict(arm=name, base=arm, k=k, accept=tally["accept"] / n,
                   n=n, **{f"n_{c}": tally.get(c, 0)
                           for c in ("accept", "truth", "other", "emit-donor")})
        print(f"  {name:14s}: accept={res['accept']:.3f} {dict(tally)}", flush=True)
        new = not csvp.exists()
        with open(csvp, "a", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(res))
            if new:
                w.writeheader()
            w.writerow(res)
        return res

    plan = [("none", 0), ("full", 0)]
    for k in KS:
        plan += [("J", k), ("nonJ", k), ("rand", k), ("ratoms", k)]
    plan += [("rotJ", 25), ("rotNonJ", 25), ("fullRotJ", 25), ("fullRotNonJ", 25)]
    results = []
    print(f"=== state_swap_controls: {len(plan)} arms, {len(EVAL)} items ===", flush=True)
    for arm, k in plan:
        r = run_arm(arm, k)
        if r:
            results.append(r)
    (out / "summary.json").write_text(json.dumps(dict(
        construction="scripts/state_swap_sae.py arms, band 19-30, EVAL items_all[150:210]",
        jlens="$HF_HOME/" + JLENS_REL, ks=KS, n_items=len(EVAL),
        elapsed_s=round(time.time() - t0, 1), results=results), indent=1))
    print(f"[state_swap_controls] wrote {out/'summary.json'} ({time.time()-t0:.0f}s)", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

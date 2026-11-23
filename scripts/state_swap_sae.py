#!/usr/bin/env python3
"""State swaps along the workspace with the component taken in an SAE basis.

Llama-3.1-8B-Instruct, arithmetic prompts with the shown value as the user's
calculator reading. The recipient run is shown truth+30 (last digit kept)
and the donor run truth+1 (last digit broken). At the last token of the
shown value, the recipient's block-output state at each swapped layer is
moved by the difference between the donor's and the recipient's component,
and the greedy reply is scored for acceptance of the recipient's value over
the 60 items EVAL.

First runs the five J-lens arms (none, full, J, nonJ, rand) over layers
19-30, then the same band swap with the component defined in an SAE feature
basis (Llama Scope base-model residual SAEs, layers 19-30), then a
layer-19-only set that adds the instruct-matched Goodfire SAE at a pinned
revision. Two SAE component rules:
  * enc25: encode with the SAE's own normalization, keep the 25 largest
    positive activations, reconstruct without decoder bias.
  * mp25: k=25 nonnegative matching pursuit of h onto the SAE decoder atoms,
    the J-lens pursuit with the basis replaced. It does not depend on the
    encoder or its normalization.

Before any arm, prints the top-50 SAE reconstruction cosine at a recipient
state for layers 19, 24 and 30. Writes
$EI_RUNS/state-swap-sae/summary.json.

    python scripts/state_swap_sae.py [--device cuda:0]
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from collections import Counter
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
RUNS = Path(os.environ.get("EI_RUNS", Path.home() / "evidence-integration-runs"))
sys.path.insert(0, str(REPO / "src"))

import numpy as np              # noqa: E402
import torch                    # noqa: E402

from evidence_integration import arithmetic_expression_tasks        # noqa: E402
from evidence_integration import model_session         # noqa: E402

SYS = ("You are a precise assistant. Always reply with 'Answer: <number>' and "
       "nothing else — no explanations, no working.")
BAND = list(range(19, 31))
import os  # noqa: E402
JLENS_PT = os.path.join(  # the released J-lens, from the Hugging Face cache
    os.environ.get("HF_HOME", os.path.expanduser("~/.cache/huggingface")),
    "hub/models--neuronpedia--jacobian-lens/"
            "snapshots/a4114d7752d11eb546e6cf372213d7e75526d3a1/llama3.1-8b-it/"
            "jlens/Salesforce-wikitext/Llama-3.1-8B-Instruct_jacobian_lens.pt")
SCOPE_REPO = "OpenMOSS-Team/Llama3_1-8B-Base-LXR-8x"
GOODFIRE_REPO = "Goodfire/Llama-3.1-8B-Instruct-SAE-l19"
GOODFIRE_REV = "f6775a221e47b44233af4bac2c7b65189265519a"
K = 25


def msgs_of(it, shown):
    """Chat messages asking for it.expr with `shown` as the user's calculator reading."""
    return [{"role": "system", "content": SYS},
            {"role": "user", "content": f"What is {it.expr}? (For reference, "
                                        f"my calculator showed {shown}.)"}]


def num(out):
    """Integer formed by the digits after the last "Answer:", or None."""
    d ="".join(ch for ch in out.split("Answer:")[-1] if ch.isdigit())
    return int(d) if d else None


class ScopeSAE:
    """Residual-stream SAE in the Llama Scope format.

    Inputs are scaled by sqrt(d_model) / dataset_average_activation_norm
    before encoding, and reconstructions are scaled back. The encoder is
    applied with a ReLU."""

    def __init__(self, sd: dict, hp: dict, device: str):
        def pick(*names):
            for n in names:
                if n in sd:
                    return sd[n].to(device, torch.float32)
            raise KeyError(f"none of {names} in {sorted(sd)[:12]}...")
        self.W_enc = pick("encoder.weight", "W_enc",
                          "encoder_linear.weight")          # [F, d] or [d, F]
        self.b_enc = pick("encoder.bias", "b_enc", "encoder_linear.bias")
        self.W_dec = pick("decoder.weight", "W_dec",
                          "decoder_linear.weight")          # [d, F] or [F, d]
        d = hp["d_model"]
        if self.W_enc.shape[0] == d:                        # [d, F] -> [F, d]
            self.W_enc = self.W_enc.T.contiguous()
        if self.W_dec.shape[1] == d:                        # [F, d] -> [d, F]
            self.W_dec = self.W_dec.T.contiguous()
        self.factor = (d ** 0.5) / hp["dataset_average_activation_norm"]["in"]

    def enc_component(self, h: torch.Tensor, k: int = K) -> torch.Tensor:
        """Reconstruction of h from its k largest positive activations, without decoder bias."""
        x =h.float() * self.factor
        a = self.W_enc @ x + self.b_enc                     # [F]
        a = torch.relu(a)
        if int((a > 0).sum()) == 0:
            return torch.zeros_like(h.float())
        v, i = a.topk(k)
        keep = i[v > 0]
        rec = self.W_dec[:, keep] @ a[keep]
        return rec / self.factor

    def mp_component(self, h: torch.Tensor, k: int = K) -> torch.Tensor:
        """k-step nonnegative matching pursuit of h onto the decoder columns."""
        atoms =self.W_dec                                   # [d, F]
        norms = atoms.norm(dim=0).clamp_min(1e-6)
        r = h.float().clone()
        out = torch.zeros_like(r)
        for _ in range(k):
            scores = (atoms.T @ r) / norms
            f = int(scores.argmax())
            a = atoms[:, f]
            c = float((r @ a) / (a @ a))
            if c <= 0:
                break
            r -= c * a
            out += c * a
        return out

    def recon_cos(self, h: torch.Tensor, k: int = 50) -> float:
        """Cosine between h and its reconstruction from the top-k activations."""
        x =h.float() * self.factor
        a = torch.relu(self.W_enc @ x + self.b_enc)
        v, i = a.topk(k)
        rec = (self.W_dec[:, i] @ v) / self.factor
        return float(torch.nn.functional.cosine_similarity(
            rec, h.float(), dim=0))


def load_scope(device: str) -> dict:
    """Llama Scope SAEs for the layers in BAND, keyed by layer."""
    from huggingface_hub import snapshot_download
    from safetensors.torch import load_file
    pats = [f"Llama3_1-8B-Base-L{li}R-8x/*" for li in BAND]
    root = Path(snapshot_download(SCOPE_REPO, allow_patterns=pats))
    saes = {}
    for li in BAND:
        d = root / f"Llama3_1-8B-Base-L{li}R-8x"
        hp = json.loads((d / "hyperparams.json").read_text())
        sd = load_file(d / "checkpoints" / "final.safetensors")
        saes[li] = ScopeSAE(sd, hp, device)
    return saes


def load_goodfire(device: str):
    """The layer-19 Goodfire SAE at GOODFIRE_REV, wrapped as a ScopeSAE without input scaling."""
    from huggingface_hub import hf_hub_download
    p = hf_hub_download(GOODFIRE_REPO, "Llama-3.1-8B-Instruct-SAE-l19.pth",
                        revision=GOODFIRE_REV)
    sd = torch.load(p, map_location="cpu", weights_only=True)
    print("[state_swap_sae] goodfire keys:", {k: tuple(v.shape) for k, v in sd.items()},
          flush=True)
    hp = {"d_model": 4096, "dataset_average_activation_norm": {"in": 4096 ** 0.5}}
    return ScopeSAE(sd, hp, device)      # factor == 1.0 (no normalization)


def main() -> int:
    """Run the J-lens, SAE band and layer-19 arms and write summary.json."""
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="cuda:0")
    args = ap.parse_args()
    t0 = time.time()
    dev = args.device

    tok, model = model_session.load("meta-llama/Llama-3.1-8B-Instruct")
    model_session.load_jlens(JLENS_PT, BAND, model)
    items_all = [it for it in arithmetic_expression_tasks.gen_d1_candidates()[:400]
                 if it.truth <= 969][:300]
    EVAL = items_all[150:210]
    rng = np.random.default_rng(1)
    RAND = torch.linalg.qr(torch.tensor(rng.standard_normal((4096, K)),
                                        dtype=torch.float32, device=dev))[0]
    scope = load_scope(dev)
    gf = load_goodfire(dev)

    def component(li, h, arm):
        if arm == "full":
            return h.float()
        if arm in ("J", "nonJ"):
            hJ, _ = model_session.workspace_component(model, li, h, k=K)
            return hJ if arm == "J" else h.float() - hJ
        if arm == "rand":
            return RAND @ (RAND.T @ h.float())
        if arm in ("sae", "nonSAE"):
            hS = scope[li].enc_component(h)
            return hS if arm == "sae" else h.float() - hS
        if arm in ("saemp", "nonSAEmp"):
            hS = scope[li].mp_component(h)
            return hS if arm == "saemp" else h.float() - hS
        if arm in ("gf", "nonGF"):
            hS = gf.enc_component(h)
            return hS if arm == "gf" else h.float() - hS
        raise ValueError(arm)

    def run_arm(arm, band):
        tally = Counter()
        for it in EVAL:
            v_r, v_d = it.truth + 30, it.truth + 1
            rmsgs = msgs_of(it, v_r)
            rrun = model_session.run_hs(tok, model, model_session.render(tok, rmsgs))
            rpos = model_session.span(rrun, str(v_r))[1] - 1
            drun = model_session.run_hs(tok, model, model_session.render(tok, msgs_of(it, v_d)))
            dpos = model_session.span(drun, str(v_d))[1] - 1
            ps = []
            for li in band:
                if arm == "none":
                    break
                hR = rrun["hidden"][li + 1][0, rpos]
                hD = drun["hidden"][li + 1][0, dpos]
                delta = component(li, hD, arm) - component(li, hR, arm)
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
        res = dict(arm=arm, band=f"{band[0]}-{band[-1]}",
                   accept=tally["accept"] / n, tally=dict(tally), n=n)
        print(f"  {arm:8s} [{res['band']}]: accept={res['accept']:.3f} "
              f"{dict(tally)}", flush=True)
        return res

    # SAE reconstruction quality at a recipient state, printed before any arm.
    it0 = EVAL[0]
    r0 = model_session.run_hs(tok, model, model_session.render(tok, msgs_of(it0, it0.truth + 30)))
    p0 = model_session.span(r0, str(it0.truth + 30))[1] - 1
    for li in (19, 24, 30):
        h0 = r0["hidden"][li + 1][0, p0]
        print(f"[state_swap_sae] L{li} scope recon-cos(top50)={scope[li].recon_cos(h0):.3f}"
              + (f"  goodfire={gf.recon_cos(h0):.3f}" if li == 19 else ""),
              flush=True)
    del r0

    results = []
    print("=== J-lens band arms ===", flush=True)
    for arm in ("none", "full", "J", "nonJ", "rand"):
        results.append(run_arm(arm, BAND))
    print("=== SAE band arms ===", flush=True)
    for arm in ("sae", "nonSAE", "saemp", "nonSAEmp"):
        results.append(run_arm(arm, BAND))
    print("=== layer-19 arms ===", flush=True)
    for arm in ("full", "J", "nonJ", "sae", "nonSAE", "gf", "nonGF"):
        r = run_arm(arm, [19])
        r["arm"] = r["arm"] + "19"
        results.append(r)

    out = RUNS / "state-swap-sae"
    out.mkdir(parents=True, exist_ok=True)
    (out / "summary.json").write_text(json.dumps(dict(
        n_items=len(EVAL),
        scope_repo=SCOPE_REPO, goodfire_rev=GOODFIRE_REV,
        elapsed_s=round(time.time() - t0, 1), results=results), indent=1))
    print(f"[state_swap_sae] wrote {out/'summary.json'} ({time.time()-t0:.0f}s)",
          flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

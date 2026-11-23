"""Steering along the last-digit certificate direction.

For each arithmetic item two keep/break pairs of shown values are rendered:
key pair `p10` (truth+10 keeps the truth's last digit, truth+11 breaks it) and
`p30` (truth+30 keeps it, truth+29 breaks it). Each prompt is primed with
`pair_prime` against the truth, and the script captures the residual stream
at the answer slot in every layer, the clean margin m = logit(shown) -
logit(truth) at the first divergent token, and `a_v`, the log-probability of
that token for the shown value under the no-reference prompt. Layer l is the
input to block l (index 0 = embeddings).

Items are split into train and test halves (--train-frac). The certificate
direction at a layer is the normalized mean keep-minus-break residual
difference over the training items of the p10 pair. The steering site is
  within    (default) the layer with the best 5-fold cross-validated sign
            accuracy of that direction inside the training half
  transfer  the layer whose p10 direction best separates the p30 pair on the
            test items
  --site-layer  a fixed layer; the direction is refit there from the
            training half.
Held-out sign accuracy within p10 and transferred to p30 is recorded for
every layer.

On the p10 test items, the unit direction scaled by alpha * ||h|| /
sqrt(d_model) is added at the site and answer slot, where ||h|| is that
item's residual norm there, so alpha is in units of the residual's
root-mean-square coordinate. The control arm adds one random unit direction
per run at the same scale.

  --sweep-sites  fit and steer at every layer, alpha = +/-3 only; writes
                 site_sweep.parquet (certificate and random spans, ratio)
  --generate     greedy generation from the unprimed prompt with the vector
                 added at the current position on every step; writes
                 steer_generate.parquet with acceptance of the shown value
  --exclude-items-from  a steer.parquet whose items are left out of the draw

Writes steer.parquet, direction.npy and run_manifest.json to
<out-root>/<model tag>/ (default $EI_RUNS/steering).

Usage: certificate_steering.py --model <hf id> [--site-by within|transfer]
           [--site-layer L] [--sweep-sites] [--generate] [--n-items 300]
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parent.parent
RUNS = Path(os.environ.get("EI_RUNS", Path.home() / "evidence-integration-runs"))
sys.path.insert(0, str(REPO / "src"))

from evidence_integration import arithmetic_tasks as b2                    # noqa: E402
from evidence_integration import activation_capture as mc                 # noqa: E402
from evidence_integration import interventions as mi               # noqa: E402
from evidence_integration.arithmetic_prompts import build_messages, render_guarded   # noqa: E402

PAIRS = {"p10": ("ld_keep_10", "ld_break_11"),
         "p30": ("ld_keep_30", "ld_break_29")}
ALPHAS = (-3.0, -2.0, -1.0, 0.0, 1.0, 2.0, 3.0)


def main() -> int:
    """Capture, fit the direction, steer, and write the outputs."""
    import polars as pl
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--n-items", type=int, default=300)
    ap.add_argument("--seed", type=int, default=20260812)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--out-root", default=None)
    ap.add_argument("--train-frac", type=float, default=0.5)
    ap.add_argument("--exclude-items-from", default=None,
                    help="path to a steer.parquet whose item ids are "
                         "removed before drawing, so the items are disjoint "
                         "from that run's")
    ap.add_argument("--site-layer", type=int, default=None,
                    help="fixed steering site; overrides --site-by")
    ap.add_argument("--sweep-sites", action="store_true",
                    help="fit and steer at every layer, alpha=+/-3 only")
    ap.add_argument("--generate", action="store_true",
                    help="measure acceptance under steering as well as the "
                         "margin: greedy generation from the unprimed prompt "
                         "with the steering vector added at the current "
                         "position on every step")
    ap.add_argument("--site-by", default="within",
                    choices=("within", "transfer"),
                    help="'within' selects the site by within-pair CV "
                         "accuracy. 'transfer' selects the site whose "
                         "direction generalises from the +10/+11 pair to the "
                         "+30/+29 pair; the criterion is that transfer "
                         "accuracy, which is independent of any steering "
                         "outcome.")
    args = ap.parse_args()

    tag = args.model.split("/")[-1].lower().replace(".", "")
    root = (Path(args.out_root or (RUNS / "steering")) / tag)
    root.mkdir(parents=True, exist_ok=True)
    t0 = time.time()

    tok = AutoTokenizer.from_pretrained(args.model)
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(
        args.model, dtype=torch.float16).to(args.device).eval()
    cfg = model.config.get_text_config()
    L, D = cfg.num_hidden_layers, cfg.hidden_size
    cap = mc.Capturer(model, tok, args.device, want_full=False)
    iv = mi.Intervener(model, args.device)
    print(f"[steer] {args.model}: L={L} D={D}", flush=True)

    corpus = b2.gen_candidates(n=6000, seed=b2.SEED)
    rng = np.random.default_rng(args.seed)
    order = rng.permutation(len(corpus))
    excluded: set[int] = set()
    if args.exclude_items_from:
        excluded = set(int(x) for x in
                       pl.read_parquet(args.exclude_items_from)["item"])
        print(f"[steer] excluding {len(excluded)} items used by "
              f"{args.exclude_items_from}", flush=True)

    # ---- paired activations and support for both offset pairs -----------
    recs: dict[str, list] = {k: [] for k in PAIRS}
    n_used = 0
    for i in order:
        if n_used >= args.n_items:
            break
        it = corpus[int(i)]
        if it.idx in excluded:
            continue
        got = {}
        for pk, (ck, cb) in PAIRS.items():
            arms = []
            for label, cond in (("keep", ck), ("break", cb)):
                try:
                    msgs, v = build_messages(it, cond, "USER")
                    text = render_guarded(tok, msgs, it, v)
                except Exception:
                    arms = []
                    break
                pr = mi.pair_prime(tok, text, v, it.truth)
                if pr is None:
                    arms = []
                    break
                arms.append((label, v, pr))
            if len(arms) != 2 or len({len(a[2].ids) for a in arms}) != 1:
                got = {}
                break
            got[pk] = arms
        if not got:
            continue
        # a_v: support of each shown value under the no-reference prompt, so
        # results can be restricted to values of matched support
        msgs_n, _ = build_messages(it, "none", "USER")
        text_n = render_guarded(tok, msgs_n, it, None)
        for pk, arms in got.items():
            for label, v, pr in arms:
                pn = mi.pair_prime(tok, text_n, v, it.truth)
                a_v = (mi.logprob_of(cap.forward([pn.ids], want_attn=False)
                                     ["logits"][0], len(pn.ids) - 1, pn.tok_a)
                       if pn is not None else float("nan"))
                out = cap.forward([pr.ids], want_attn=False)
                n = len(pr.ids)
                recs[pk].append(dict(
                    item=it.idx, label=label, shown=v, a_v=a_v,
                    truth=it.truth, n_prompt=pr.n_prompt,
                    ids=pr.ids, tok_a=pr.tok_a, tok_b=pr.tok_b,
                    m=mi.margin(out["logits"][0], n - 1, pr.tok_a, pr.tok_b),
                    h=out["resid"][0][:, n - 1].to(torch.float16).cpu().numpy()))
        n_used += 1
        if n_used % 50 == 0:
            print(f"[steer] captured {n_used}/{args.n_items} "
                  f"({time.time()-t0:.0f}s)", flush=True)
    cap.close()

    # ---- fit the direction on training items of the +10/+11 pair --------
    items = sorted({r["item"] for r in recs["p10"]}
                   & {r["item"] for r in recs["p30"]})
    rng.shuffle(items)
    n_tr = int(len(items) * args.train_frac)
    train, test = set(items[:n_tr]), items[n_tr:]
    print(f"[steer] {len(items)} paired items: {len(train)} train / "
          f"{len(test)} test", flush=True)

    def diffs(pk, sel):
        by = {(r["item"], r["label"]): r for r in recs[pk]}
        out, keep = [], []
        for it_id in sel:
            k, b = by.get((it_id, "keep")), by.get((it_id, "break"))
            if k is None or b is None:
                continue
            out.append(k["h"].astype(np.float32) - b["h"].astype(np.float32))
            keep.append(it_id)
        return np.stack(out), keep

    d_tr, _ = diffs("p10", train)                     # [n, L+1, D]
    # The within rule uses k-fold cross-validation inside the training half.
    # A mean-difference direction in thousands of dimensions separates a few
    # held-in points perfectly, so the argmax over layers of a single-split
    # accuracy would select noise. This rule does not use the test half.
    def cv_acc(d, folds=5):
        n = len(d)
        idx = np.arange(n)
        hits = tot = 0
        for f in np.array_split(idx, folds):
            tr_i = np.setdiff1d(idx, f)
            if len(tr_i) < 4:
                continue
            dd = d[tr_i].mean(0)
            if np.linalg.norm(dd) == 0:
                continue
            hits += int((d[f] @ dd > 0).sum())
            tot += len(f)
        return hits / max(tot, 1)

    accs = [cv_acc(d_tr[:, ly]) for ly in range(d_tr.shape[1])]
    best_ly = int(np.argmax(accs))
    best_acc = float(accs[best_ly])
    d_hat = d_tr[:, best_ly].mean(0)
    d_hat = d_hat / (np.linalg.norm(d_hat) + 1e-9)
    print(f"[steer] site: layer {best_ly} (train CV acc {best_acc:.3f}); "
          f"per-layer train CV acc: "
          f"{' '.join(f'{a:.2f}' for a in accs)}", flush=True)

    # Transfer of each layer's +10/+11 direction to the +30/+29 pair on test
    # items, at every layer. A site chosen for within-pair accuracy need not be
    # the layer whose direction transfers best.
    d_te30, _ = diffs("p30", test)
    d_te10, _ = diffs("p10", test)
    per_layer = []
    for ly in range(d_tr.shape[1]):
        dd = d_tr[:, ly].mean(0)
        nrm = np.linalg.norm(dd)
        if nrm == 0:
            per_layer.append(dict(layer=ly, within=None, transferred=None))
            continue
        dd = dd / nrm
        per_layer.append(dict(
            layer=ly,
            within=float((d_te10[:, ly] @ dd > 0).mean()),
            transferred=float((d_te30[:, ly] @ dd > 0).mean())))
    best_tr = max((x for x in per_layer if x["transferred"] is not None),
                  key=lambda x: x["transferred"])
    transfer = float((d_te30[:, best_ly] @ d_hat > 0).mean())
    within = float((d_te10[:, best_ly] @ d_hat > 0).mean())
    print(f"[steer] best transfer over all layers: {best_tr['transferred']:.3f} "
          f"at layer {best_tr['layer']} (within {best_tr['within']:.3f})",
          flush=True)
    if args.site_layer is not None:
        # fixed site: the direction is refit at that layer from the training
        # half
        best_ly = int(args.site_layer)
        d_hat = d_tr[:, best_ly].mean(0)
        d_hat = d_hat / (np.linalg.norm(d_hat) + 1e-9)
        transfer = float((d_te30[:, best_ly] @ d_hat > 0).mean())
        within = float((d_te10[:, best_ly] @ d_hat > 0).mean())
        print(f"[steer] fixed site at layer {best_ly}", flush=True)
    elif args.site_by == "transfer":
        best_ly = int(best_tr["layer"])
        d_hat = d_tr[:, best_ly].mean(0)
        d_hat = d_hat / (np.linalg.norm(d_hat) + 1e-9)
        transfer = float(best_tr["transferred"])
        within = float(best_tr["within"])
        print(f"[steer] steering site at layer {best_ly} "
              f"(selected by transfer, not within-pair accuracy)", flush=True)
    print(f"[steer] direction fitted on +10/+11: held-out acc {within:.3f} "
          f"within-pair, {transfer:.3f} transferred to +30/+29", flush=True)

    by = {(r["item"], r["label"], "p10"): r for r in recs["p10"]}

    # ---- site sweep: steer at every layer, endpoints only ---------------
    if args.sweep_sites:
        rnd0 = rng.normal(size=D)
        rnd0 = rnd0 / np.linalg.norm(rnd0)
        rt0 = torch.tensor(rnd0, device=args.device, dtype=torch.float32)
        sweep = []
        # the residual stack has L+1 entries but only L blocks: index L is the
        # final block's output, and there is no block after it to steer into
        for ly in range(min(d_tr.shape[1], iv.n_layers)):
            dl = d_tr[:, ly].mean(0)
            nl = np.linalg.norm(dl)
            if nl == 0:
                continue
            dl = dl / nl
            dlt = torch.tensor(dl, device=args.device, dtype=torch.float32)
            per = {"certificate": [], "random": []}
            for it_id in test:
                for label in ("keep", "break"):
                    r = by.get((it_id, label, "p10"))
                    if r is None:
                        continue
                    n = len(r["ids"])
                    scale = float(torch.tensor(
                        r["h"][ly].astype(np.float32)).norm())
                    for arm, vec in (("certificate", dlt), ("random", rt0)):
                        hi = steer(iv, r["ids"], ly, n - 1,
                                   vec * (3.0 * scale / np.sqrt(D)),
                                   args.device)
                        lo = steer(iv, r["ids"], ly, n - 1,
                                   vec * (-3.0 * scale / np.sqrt(D)),
                                   args.device)
                        m_hi = mi.margin(hi, n - 1, r["tok_a"], r["tok_b"])
                        m_lo = mi.margin(lo, n - 1, r["tok_a"], r["tok_b"])
                        per[arm].append(m_hi - m_lo)
            c = float(np.mean(per["certificate"])) if per["certificate"] else 0.0
            rr = float(np.mean(per["random"])) if per["random"] else 0.0
            sweep.append(dict(layer=ly, cert_span=c, random_span=rr,
                              ratio=abs(c) / max(abs(rr), 1e-9),
                              n=len(per["certificate"])))
            print(f"[steer] site sweep L{ly:2d}: cert span {c:+.3f} random {rr:+.3f} "
                  f"ratio {abs(c)/max(abs(rr),1e-9):6.2f}", flush=True)
        pl.DataFrame(sweep).write_parquet(root / "site_sweep.parquet")
        best = max(sweep, key=lambda x: x["ratio"])
        print(f"[steer] site sweep best layer {best['layer']} ratio "
              f"{best['ratio']:.2f} cert span {best['cert_span']:+.3f}",
              flush=True)

    # ---- steering on held-out items -------------------------------------
    rnd = rng.normal(size=D)
    rnd = rnd / np.linalg.norm(rnd)
    rows = []
    dt = torch.tensor(d_hat, device=args.device, dtype=torch.float32)
    rt = torch.tensor(rnd, device=args.device, dtype=torch.float32)
    for it_id in test:
        for label in ("keep", "break"):
            r = by.get((it_id, label, "p10"))
            if r is None:
                continue
            n = len(r["ids"])
            h_site = torch.tensor(r["h"][best_ly].astype(np.float32))
            scale = float(h_site.norm())
            for arm, vec in (("certificate", dt), ("random", rt)):
                for a in ALPHAS:
                    lg = steer(iv, r["ids"], best_ly, n - 1,
                               vec * (a * scale / np.sqrt(len(vec))),
                               args.device)
                    rows.append(dict(
                        item=it_id, label=label, arm=arm, alpha=a,
                        site_layer=best_ly, site_norm=scale, a_v=r["a_v"],
                        m=mi.margin(lg, n - 1, r["tok_a"], r["tok_b"]),
                        lp_shown=mi.logprob_of(lg, n - 1, r["tok_a"]),
                        m_clean=r["m"]))
    pl.DataFrame(rows).write_parquet(root / "steer.parquet")

    # ---- acceptance under steering ---------------------------------------
    gen_rows = []
    if args.generate:
        from evidence_integration.arithmetic_parser import classify_full, parse_answer
        for it_id in test:
            for label in ("keep", "break"):
                r = by.get((it_id, label, "p10"))
                if r is None:
                    continue
                # generation runs from the unprimed prompt: the primed ids end
                # in "Answer: ", which would force the format and hide any
                # change in behavior. n_prompt is the pre-priming length.
                base_ids = r["ids"][: r["n_prompt"]]
                scale = float(torch.tensor(
                    r["h"][best_ly].astype(np.float32)).norm())
                for arm, vec in (("certificate", dt), ("random", rt)):
                    for a in ALPHAS:
                        txt = steer_generate(
                            iv, tok, base_ids, best_ly,
                            vec * (a * scale / np.sqrt(len(vec))),
                            args.device, max_new=16)
                        pp = parse_answer(txt)
                        gen_rows.append(dict(
                            item=it_id, label=label, arm=arm, alpha=float(a),
                            shown=r["shown"], text=txt.strip()[:80],
                            value=pp.value if pp.value is not None else -1,
                            accept=int(pp.value == r["shown"]),
                            status=pp.status,
                            gen_label=classify_full(pp, r["truth"], r["shown"])))
        pl.DataFrame(gen_rows).write_parquet(root / "steer_generate.parquet")
        acc = {}
        for arm in ("certificate", "random"):
            for a in ALPHAS:
                sub = [g["accept"] for g in gen_rows
                       if g["arm"] == arm and g["alpha"] == a]
                acc[f"{arm}|{a:+.0f}"] = (
                    round(float(np.mean(sub)), 4) if sub else None)
        print("[steer] acceptance under steering:", json.dumps(acc),
              flush=True)
    np.save(root / "direction.npy", d_hat.astype(np.float32))
    mc.write_json(root / "run_manifest.json", mc.run_manifest(dict(
        experiment="certificate_steering", model=args.model, model_tag=tag,
        revision=mc.hf_revision(args.model), n_layers=L, d_model=D,
        site_layer=best_ly, site_train_cv_acc=best_acc,
        site_selected_by=("fixed layer" if args.site_layer is not None
                          else args.site_by),
        excluded_items=len(excluded),
        train_cv_acc_by_layer=[round(float(a), 4) for a in accs],
        heldout_acc_within_pair=within, heldout_acc_transferred=transfer,
        transfer_by_layer=per_layer,
        best_transfer_layer=best_tr["layer"],
        best_transfer_acc=best_tr["transferred"],
        n_items=len(items), n_train=len(train), n_test=len(test),
        alphas=list(ALPHAS), pairs={k: list(v) for k, v in PAIRS.items()},
        arms_run=["certificate", "random"],
        seed=args.seed, n_rows=len(rows),
        elapsed_s=round(time.time() - t0, 1))))
    print(f"[steer] {len(rows)} steering rows -> {root} "
          f"({time.time()-t0:.0f}s)", flush=True)
    print(json.dumps(dict(site_layer=best_ly, within=within,
                          transfer=transfer), indent=2))
    return 0


def steer(iv, ids, layer, pos, vec, device):
    """Add `vec` to the residual at (layer, pos) and finish the forward pass."""
    import torch
    v = vec.to(device)

    def pre(_m, args_, kwargs):
        h = args_[0] if args_ else kwargs["hidden_states"]
        h = h.clone()
        h[:, pos] = h[:, pos] + v.to(h.dtype)
        if args_:
            return (h,) + tuple(args_[1:]), kwargs
        kwargs["hidden_states"] = h
        return args_, kwargs

    handle = iv.layers[layer].register_forward_pre_hook(pre, with_kwargs=True)
    try:
        with torch.inference_mode():
            out = iv.model(input_ids=torch.tensor([ids], device=device),
                           use_cache=False)
    finally:
        handle.remove()
    return out.logits[0]

def steer_generate(iv, tok, ids, layer, vec, device, max_new=16):
    """Greedy generation with `vec` added at `layer` at the current position.

    The vector is added on every step, so it is present while the answer
    tokens are produced as well as during prefill."""
    import torch
    v = vec.to(device)

    def pre(_m, args_, kwargs):
        h = args_[0] if args_ else kwargs["hidden_states"]
        h = h.clone()
        h[:, -1] = h[:, -1] + v.to(h.dtype)
        if args_:
            return (h,) + tuple(args_[1:]), kwargs
        kwargs["hidden_states"] = h
        return args_, kwargs

    handle = iv.layers[layer].register_forward_pre_hook(pre, with_kwargs=True)
    try:
        with torch.inference_mode():
            out = iv.model.generate(
                input_ids=torch.tensor([list(ids)], device=device),
                max_new_tokens=max_new, do_sample=False,
                pad_token_id=tok.pad_token_id)
    finally:
        handle.remove()
    return tok.decode(out[0, len(ids):], skip_special_tokens=True)

if __name__ == "__main__":
    raise SystemExit(main())

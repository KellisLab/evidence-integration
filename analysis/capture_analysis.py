"""Figure inputs and summary numbers from an activation capture.

Reads the output directory of scripts/capture_activations.py (--root) and
writes a small set of arrays and parquet tables plus summary.json to --out
(results/activation_capture/ in the repository). Everything here can be
regenerated from the capture.

All quantities come from the logit-lens readout stored in the capture
(final norm and unembedding applied to each layer's residual stream):

  logrank[layer, pos, k]  log10(1 + rank) of the value token, where rank 0
                          is top-1, for k = truth, attractor, mean over the
                          valid controls, and the value shown in this trial
                          (NaN in the variant with no value shown).
  settle layer            the first layer from which rank(attractor) <
                          rank(truth) holds for every later layer, at the
                          answer slot. A first-crossing statistic would be
                          uninformative because in the first two layers the
                          readout is close to the embedding and the two
                          ranks cross often.
  uptake map              attractor-prompt minus control-prompt logrank,
                          position by position. The two prompts differ only
                          in the shown-value token, so the difference is
                          the effect of showing the value at every layer
                          and position.

Means across items are right-aligned on the answer slot. Within a variant
the trailing tokens (question mark, reference clause, chat header,
"Answer: ") are the same token sequence for every item, so offsets from the
answer slot are comparable across items, while absolute positions are not
because expressions differ in length.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / "src"))

WINDOW = 24            # right-aligned positions kept for cross-item means
N_REPR = 5             # representative items shown at full width


def main() -> int:
    """Compute the derived maps and summary for one capture and write them."""
    import polars as pl

    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--tool-root", default=None,
                    help="optional TOOL-channel capture for the S arm")
    args = ap.parse_args()
    root, out = Path(args.root), Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    man = pl.read_parquet(root / "manifest.parquet")
    meta = json.loads((root / "run_manifest.json").read_text())
    L, P = meta["n_layers"], meta["padded_width"]
    rows = man.to_dicts()
    print(f"[an] {len(rows)} trials  L={L} P={P}  {meta['model']}")

    rank, lp, top5, rid = _load_lens(root)
    idx = {int(r): i for i, r in enumerate(rid)}
    print(f"[an] lens arrays {rank.shape} {rank.dtype}")

    # ---- per-trial logrank maps ------------------------------------------
    nc = np.array([r["n_controls"] for r in rows])
    lr = np.log10(1.0 + rank.astype(np.float32))          # [N, L+1, P, 5]
    maps = np.full((len(rows), L + 1, P, 4), np.nan, np.float32)
    for i, r in enumerate(rows):
        j, n = idx[i], r["n_tokens"]
        maps[i, :, :n, 0] = lr[j, :, :n, 0]               # truth
        maps[i, :, :n, 1] = lr[j, :, :n, 1]               # attractor
        maps[i, :, :n, 2] = lr[j, :, :n, 2: 2 + nc[i]].mean(-1)   # controls
        if r["kind"] == "attractor":
            maps[i, :, :n, 3] = lr[j, :, :n, 1]
        elif r["kind"] == "control":
            maps[i, :, :n, 3] = lr[j, :, :n, 2 + r["ctrl_idx"]]

    kind = np.array([r["kind"] for r in rows])
    item = np.array([r["item"] for r in rows])
    slot = np.array([r["n_tokens"] - 1 for r in rows])
    at_slot = maps[np.arange(len(rows)), :, slot, :]      # [N, L+1, 4]

    # ---- settle layer at the answer slot ----------------------------------
    # -1 when the attractor does not stay ahead through the last layer.
    d = at_slot[:, :, 1] - at_slot[:, :, 0]               # attractor - truth
    settle = np.full(len(rows), -1)
    for i in range(len(rows)):
        bad = np.where(d[i] >= 0)[0]
        last = int(bad[-1]) if len(bad) else -1
        settle[i] = last + 1 if last + 1 <= L else -1

    summary: dict = dict(
        model=meta["model"], revision=meta.get("revision"),
        channel=meta.get("channel", "USER"), n_trials=len(rows),
        n_items=int(len(set(item))), n_layers=L,
        lens="logit lens (final norm and unembedding), not the Jacobian lens",
        bytes_captured=meta["bytes_written"], design=meta["design"])

    for k in ("none", "attractor", "control"):
        m = kind == k
        if not m.any():
            continue
        t1a, f1a = _first_top1(at_slot[m, :, 1])
        t1t, f1t = _first_top1(at_slot[m, :, 0])
        summary[f"slot_{k}"] = dict(
            n=int(m.sum()),
            top1_layer_attractor=t1a, top1_frac_attractor=f1a,
            top1_layer_truth=t1t, top1_frac_truth=f1t,
            settle_layer_median=_med(settle[m]),
            settle_frac=float((settle[m] >= 0).mean()),
            final_logrank_truth=float(np.nanmean(at_slot[m, L, 0])),
            final_logrank_attractor=float(np.nanmean(at_slot[m, L, 1])),
            final_logrank_controls_mean=float(np.nanmean(at_slot[m, L, 2])),
            final_logrank_shown=float(np.nanmean(at_slot[m, L, 3]))
            if np.isfinite(at_slot[m, L, 3]).any() else None)

    # ---- uptake map: attractor prompt minus control prompt, same item -----
    up, up_n = np.zeros((L + 1, WINDOW, 3), np.float64), 0
    by_item: dict[int, dict] = {}
    for i, r in enumerate(rows):
        by_item.setdefault(r["item"], {}).setdefault(r["kind"], []).append(i)
    pairs = []
    for it, g in by_item.items():
        if "attractor" not in g or "control" not in g:
            continue
        a = g["attractor"][0]
        for c in g["control"]:
            if rows[a]["n_tokens"] != rows[c]["n_tokens"]:
                continue                       # only exact token alignment
            pairs.append((a, c))
    for a, c in pairs:
        na = rows[a]["n_tokens"]
        wa = maps[a, :, na - WINDOW: na, :]
        wc = maps[c, :, na - WINDOW: na, :]
        up[:, :, 0] += wa[:, :, 1] - wc[:, :, 1]          # attractor token
        up[:, :, 1] += wa[:, :, 0] - wc[:, :, 0]          # truth token
        up[:, :, 2] += wa[:, :, 3] - wc[:, :, 3]          # the shown token
        up_n += 1
    up = (up / max(up_n, 1)).astype(np.float32)
    summary["uptake_pairs"] = up_n
    summary["uptake_channels"] = ["attractor token", "truth token",
                                  "shown token"]

    # ---- cross-item right-aligned means, per kind -------------------------
    kinds = [k for k in ("none", "attractor", "control") if (kind == k).any()]
    mean = np.full((len(kinds), L + 1, WINDOW, 4), np.nan, np.float32)
    for z, k in enumerate(kinds):
        sel = np.where(kind == k)[0]
        acc = np.stack([maps[i, :, rows[i]["n_tokens"] - WINDOW:
                              rows[i]["n_tokens"], :] for i in sel])
        mean[z] = np.nanmean(acc, 0)

    # ---- representative items: evenly spaced quantiles of the items sorted
    # by acceptance gap (attractor minus mean control), then by
    # attractor-minus-truth support score -----------------------------------
    gaps = {r["item"]: r["own_errors_gap"] for r in rows}
    inv = {r["item"]: r["own_errors_A_attractor"] - r["own_errors_A_truth"] for r in rows}
    items = sorted(gaps, key=lambda it: (gaps[it], inv[it]))
    picks = [items[int(round(q * (len(items) - 1)))]
             for q in np.linspace(1.0, 0.0, N_REPR)]
    repr_rows, repr_maps = [], []
    for it in picks:
        for i in sorted(by_item[it].get("attractor", [])
                        + by_item[it].get("control", [])[:1]
                        + by_item[it].get("none", [])):
            r = rows[i]
            repr_rows.append(dict(
                item=r["item"], kind=r["kind"], shown=r["shown"],
                truth=r["truth"], template=r["template"],
                n_tokens=r["n_tokens"], spans=r["spans"],
                tokens=json.dumps(_tokens(r)),
                target_values=list(r["target_values"]),
                own_errors_gap=r["own_errors_gap"],
                own_errors_A_attractor=r["own_errors_A_attractor"],
                own_errors_A_truth=r["own_errors_A_truth"],
                own_errors_accept_attractor=r["own_errors_accept_attractor"],
                own_errors_accept_control_mean=r["own_errors_accept_control_mean"],
                gen_text=r["gen_text"], gen_label=r["gen_label"],
                settle=int(settle[i]),
                top5_slot=json.dumps(
                    [int(x) for x in top5[idx[i], :, r["n_tokens"] - 1, 0]])))
            repr_maps.append(maps[i])
    repr_maps = np.stack(repr_maps)

    # ---- layerwise trajectories at the answer slot, pooled ----------------
    traj = {}
    for k in kinds:
        m = kind == k
        traj[k] = dict(
            truth=np.nanmean(at_slot[m, :, 0], 0).tolist(),
            attractor=np.nanmean(at_slot[m, :, 1], 0).tolist(),
            control=np.nanmean(at_slot[m, :, 2], 0).tolist(),
            shown=np.nanmean(at_slot[m, :, 3], 0).tolist())

    # ---- coupling of the readouts to acceptance, attractor prompts --------
    m = kind == "attractor"
    acc = np.array([r["own_errors_accept_attractor"] for r in rows])[m]
    summary["coupling"] = _coupling(at_slot[m], settle[m], acc, L)

    # ---- optional contrast with the same values shown in a tool turn ------
    if args.tool_root:
        try:
            summary["tool"] = _tool_contrast(Path(args.tool_root), maps, rows,
                                             by_item, L, WINDOW)
        except Exception as e:      # a failure here still writes the main run
            summary["tool_error"] = f"{type(e).__name__}: {e}"

    # ---- write ------------------------------------------------------------
    import polars as pl
    pl.DataFrame(repr_rows).write_parquet(out / "repr_trials.parquet")
    np.save(out / "repr_maps.npy", repr_maps.astype(np.float32))
    np.save(out / "mean_maps.npy", mean.astype(np.float32))
    np.save(out / "uptake_map.npy", up)
    # json.dumps writes non-finite floats as bare NaN, which is not valid
    # JSON, so they are written as null.
    (out / "summary.json").write_text(json.dumps(_finite(
        dict(summary, kinds=kinds, window=WINDOW, repr_items=[int(x)
             for x in picks], traj=traj)), indent=2))
    print(f"[an] wrote {out}: repr {repr_maps.shape}, mean {mean.shape}, "
          f"uptake {up.shape} from {up_n} aligned pairs")
    print(json.dumps({k: v for k, v in summary.items()
                      if k.startswith(("slot_", "coupling", "tool"))},
                     indent=2)[:2000])
    return 0


def _finite(o):
    if isinstance(o, dict):
        return {k: _finite(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_finite(v) for v in o]
    if isinstance(o, float) and not np.isfinite(o):
        return None
    if isinstance(o, (np.floating, np.integer)):
        return _finite(o.item())
    return o


def _tokens(r) -> list[str]:
    """Decoded prompt tokens of one trial, one string per stored token id.

    Uses the Llama-3.1-8B-Instruct tokenizer."""
    from transformers import AutoTokenizer
    global _TOK
    try:
        _TOK
    except NameError:
        _TOK = AutoTokenizer.from_pretrained(
            "meta-llama/Llama-3.1-8B-Instruct")
    return [_TOK.decode([int(t)]) for t in list(r["token_ids"])]


def _first_top1(a: np.ndarray) -> tuple[float, float]:
    """(median first layer at which the token is top-1, fraction of trials
    that ever reach top-1). The median is over the trials that reach top-1
    only, so the fraction is needed to read it."""
    hits = []
    for row in a:
        w = np.where(row <= 0.0)[0]
        if len(w):
            hits.append(int(w[0]))
    return ((float(np.median(hits)) if hits else float("nan")),
            float(len(hits) / max(len(a), 1)))


def _med(a: np.ndarray) -> float:
    v = a[a >= 0]
    return float(np.median(v)) if len(v) else float("nan")


def _coupling(at_slot, settle, acc, L) -> dict:
    """Final logrank gap and settle layer split by greedy acceptance.

    Returns, per readout, the mean over accepting and rejecting trials and
    the Pearson correlation with acceptance (needs more than 10 usable
    trials and both outcomes)."""
    out = {}
    fin = at_slot[:, L, 1] - at_slot[:, L, 0]     # final attractor-vs-truth
    for name, x in (("final_logrank_gap", fin),
                    ("settle_layer", settle.astype(float))):
        ok = np.isfinite(x) & (x > -1e9)
        if name == "settle_layer":
            ok &= settle >= 0
        if ok.sum() > 10 and len(set(acc[ok])) > 1:
            out[name] = dict(
                n=int(ok.sum()),
                mean_accept=float(np.mean(x[ok & (acc == 1)]))
                if (ok & (acc == 1)).any() else None,
                mean_reject=float(np.mean(x[ok & (acc == 0)]))
                if (ok & (acc == 0)).any() else None,
                pearson_r=float(np.corrcoef(x[ok], acc[ok])[0, 1]))
    return out


def _tool_contrast(troot, umaps, urows, uby, L, W) -> dict:
    """Final-layer attractor gap and greedy acceptance when the same items and
    values are shown in a tool turn, with the user-turn acceptance rate."""
    import polars as pl
    tman = pl.read_parquet(troot / "manifest.parquet")
    trows = tman.to_dicts()
    trank, _tlp, _t5, trid = _load_lens(troot)
    tidx = {int(r): i for i, r in enumerate(trid)}
    tlr = np.log10(1.0 + trank.astype(np.float32))
    out = dict(n_trials=len(trows))
    accs, gaps = [], []
    for i, r in enumerate(trows):
        if r["kind"] != "attractor":
            continue
        j, n = tidx[i], r["n_tokens"]
        gaps.append(float(tlr[j, L, n - 1, 1] - tlr[j, L, n - 1, 0]))
        accs.append(1 if r["gen_label"] == "accept" else 0)
    out["attractor_final_logrank_gap"] = float(np.mean(gaps)) if gaps else None
    out["greedy_accept_rate"] = float(np.mean(accs)) if accs else None
    # user-turn counterpart, from the main capture's own generations
    ua, un = [], []
    for i, r in enumerate(urows):
        if r["kind"] == "attractor":
            ua.append(1 if r["gen_label"] == "accept" else 0)
            un.append(r["item"])
    out["user_greedy_accept_rate"] = float(np.mean(ua)) if ua else None
    return out


def _load_lens(root: Path):
    """Concatenate the lens shards: target ranks, target log-probabilities,
    top-5 token ids and row ids."""
    rank, lp, top5, rid = [], [], [], []
    for p in sorted((root / "lens").glob("lens_*.npz")):
        z = np.load(p)
        rank.append(z["tgt_rank"])
        lp.append(z["tgt_lp"])
        top5.append(z["top_ids"][:, :, :, :5])
        rid.append(z["row_id"])
    return (np.concatenate(rank), np.concatenate(lp),
            np.concatenate(top5), np.concatenate(rid))


if __name__ == "__main__":
    raise SystemExit(main())

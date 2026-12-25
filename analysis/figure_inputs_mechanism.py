"""Figure data for the mechanism figures: patching, attention knockout and uptake as tidy CSV.

    python analysis/figure_inputs_mechanism.py --out figures/data/

Companion to `analysis/figure_inputs.py` for a single model. The patching and knockout
inputs are the patching results (`patch_curves.npy` and `summary.json`, written by
`scripts/patching_and_knockout.py` and summarized by `analysis/patching_analysis.py`).
The uptake map comes from the activation-capture results (`uptake_map.npy` and
`summary.json`, from `scripts/capture_activations.py` and `analysis/capture_analysis.py`).
Curves, anchors, per-arm deviation summaries and knockout cells stored in the summary
are copied as they are. The computed quantities are the mean curve over items per arm
(`kind=mean`) and the uptake extrema and control residues.

Outputs (all under --out):
  patching.csv    per-item and mean patching curves for the three arms
  patching_anchors.csv  clean-run anchors, per-arm deviation summaries, and the first
                  layer at which each arm's patch drives the margin below zero
  uptake.csv   attractor-shown minus control-shown difference map, layer by position
  uptake_stats.csv  per-channel extrema and the residues at positions where no
                  difference is possible
  knockout.csv the twelve attention-knockout cells (band by query scope by
                  {shown value, matched random key}) and the log-probability
                  anchors
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parent.parent
SRC = REPO / "results" / "patching"
SRC1 = REPO / "results" / "activation_capture"

# The figure code converts `x`, `value`, `ci_lo` and `ci_hi` to numbers by name,
# so the patched layer is `x` and the margin is `value`. `item` is only a
# grouping key for the per-item lines.
PATCH_COLS = ["arm", "kind", "item", "x", "frac_depth", "value"]
ANCHOR_COLS = ["kind", "key", "label", "value", "ci_lo", "ci_hi", "note"]

# Clean-run anchors. `recipient` is the attractor-shown run (the model's own
# modal wrong answer is shown), `donor` the control-shown run of the same item,
# and `none` the run with no reference.
ANCHOR_LABEL = {
    "m_recipient": "attractor shown (recipient)",
    "m_donor": "control shown (donor)",
    "m_none": "no reference",
}

# Arms in figure order: the patch before the shown value (where it can have no
# effect), then at the shown value, then at the answer slot.
ARM_ORDER = ["pre_shown", "shown_value", "answer_slot"]
ARM_LABEL = {
    "pre_shown": "before the shown value",
    "shown_value": "at the shown value",
    "answer_slot": "at the answer slot",
}


def write_csv(path: Path, rows: list[dict], order: list[str]) -> int:
    """Write rows with the given column order and return the row count."""
    with path.open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=order, extrasaction="raise")
        w.writeheader()
        w.writerows(rows)
    return len(rows)


def _num(x):
    """Round to 4 decimals, far below the resolution of the plotted margins."""
    return "" if x is None else round(float(x), 4)


def _small(x):
    """Two significant digits, for near-zero residues that `_num` would round to 0.0."""
    if x is None:
        return ""
    v = float(x)
    return 0.0 if v == 0 else float(f"{v:.2g}")


def patch_rows(curves: np.ndarray, summary: dict) -> list[dict]:
    """Per-item and mean patching curves, one row per arm, item and layer."""
    arms = summary["arms"]
    n_layers = curves.shape[2]
    rows: list[dict] = []
    for arm in ARM_ORDER:
        if arm not in arms:
            continue
        ai = arms.index(arm)
        block = curves[ai]                       # (n_items, n_layers)
        for k in range(block.shape[0]):
            for layer in range(n_layers):
                rows.append(dict(
                    arm=arm, kind="item", item=k, x=layer,
                    frac_depth=round(layer / (n_layers - 1), 4),
                    value=_num(block[k, layer]),
                ))
        mean = block.mean(axis=0)
        for layer in range(n_layers):
            rows.append(dict(
                arm=arm, kind="mean", item=-1, x=layer,
                frac_depth=round(layer / (n_layers - 1), 4),
                value=_num(mean[layer]),
            ))
    return rows


def anchor_rows(summary: dict) -> list[dict]:
    """Rows of patching_anchors.csv: anchors, per-arm deviations and crossings."""
    rows: list[dict] = []
    for key, value in summary["anchors"].items():
        rows.append(dict(kind="anchor", key=key, label=ANCHOR_LABEL.get(key, key),
                         value=_num(value), ci_lo="", ci_hi="", note=""))

    for arm in ARM_ORDER:
        e = summary.get("patching", {}).get(arm)
        if not e:
            continue
        ci = e.get("mean_abs_dev_ci") or [None, None]
        rows.append(dict(
            kind="arm", key=arm, label=ARM_LABEL[arm],
            value=_num(e.get("mean_abs_dev")), ci_lo=_num(ci[0]), ci_hi=_num(ci[1]),
            note=f"n={e.get('n')} max|dm|={_num(e.get('max_abs_dev'))} "
                 f"flipped={_num(e.get('frac_flipped'))}",
        ))
        # First layer whose patch drives the margin below zero. An arm that
        # never crosses has None, written as an empty value rather than 0.
        cm, iqr = e.get("cross_median"), e.get("cross_iqr") or [None, None]
        rows.append(dict(
            kind="crossing", key=arm, label=ARM_LABEL[arm], value=_num(cm),
            ci_lo=_num(iqr[0]), ci_hi=_num(iqr[1]),
            note="first layer whose patch drives the margin below zero"
                 if cm is not None else "never crosses",
        ))
    return rows


KNOCKOUT_COLS = ["kind", "key", "band", "queries", "keys", "label",
                 "value", "ci_lo", "ci_hi", "n", "note"]

# The knockout (summary key `knockout`) severs attention from one key position to a
# set of query positions and reads log P(attractor). Three layer bands, two
# query scopes and two key choices give twelve cells, all written here.
BAND_LABEL = {
    "early_0_19": "layers 0-19",
    "band_20_28": "layers 20-28",
    "all": "all layers",
}
QUERY_LABEL = {
    "slot_only": "answer slot only",
    "all_downstream": "all downstream",
}
# Row order: `all_downstream`, then the narrower `slot_only`.
KNOCKOUT_QUERY_ORDER = ["all_downstream", "slot_only"]
KNOCKOUT_BAND_ORDER = ["early_0_19", "band_20_28", "all"]

# `recipient` (clean, attractor shown) and `none` (no reference) are the two
# levels a knockout is compared with. `donor` (control shown) is also written.
LP_ANCHOR_LABEL = {
    "recipient": "clean, attractor shown",
    "none": "no reference shown (the prior alone)",
    "donor": "control shown",
}


def knockout_rows(summary: dict) -> list[dict]:
    """Rows of knockout.csv: the log-probability anchors, then the twelve cells."""
    rows: list[dict] = []

    for key, lp in summary["lp_anchors"].items():
        value, lo, hi = lp
        rows.append(dict(
            kind="anchor", key=key, band="", queries="", keys="",
            label=LP_ANCHOR_LABEL.get(key, key),
            value=_num(value), ci_lo=_num(lo), ci_hi=_num(hi),
            n=summary.get("n_items", ""),
            note="attention intact; reference level, not a knockout"))

    for queries in KNOCKOUT_QUERY_ORDER:
        for band in KNOCKOUT_BAND_ORDER:
            for keys in ("shown_value", "random_ctrl"):
                cell = summary["knockout"].get(f"{band}|{queries}|{keys}")
                if not cell:
                    continue
                lo, hi = cell["lp_attr_ci"]
                rows.append(dict(
                    kind="knockout" if keys == "shown_value" else "control",
                    key=f"{band}|{queries}|{keys}",
                    band=band, queries=queries, keys=keys,
                    label=f"{BAND_LABEL[band]}, {QUERY_LABEL[queries]}",
                    value=_num(cell["lp_attr"]), ci_lo=_num(lo), ci_hi=_num(hi),
                    n=cell.get("n", ""), note=""))
    return rows


UPTAKE_COLS = ["channel", "layer", "x", "value"]
UPTAKE_STAT_COLS = ["channel", "key", "label", "value", "x", "layer", "note"]

# Only the two channels that track the same token in both conditions are
# written. The third stored channel, "shown token", follows the attractor in
# one condition and the control in the other, so its difference compares the
# ranks of two different tokens.
UPTAKE_CHANNELS = {
    "attractor token": "attractor",
    "truth token": "truth",
}


def uptake_rows(umap: np.ndarray, summary: dict) -> tuple[list[dict], list[dict]]:
    """Rows of uptake.csv and uptake_stats.csv from the (layer, position, channel) map."""
    names = summary["uptake_channels"]
    n_layers, n_pos = umap.shape[0], umap.shape[1]
    # The capture window is right-aligned on the answer slot because items have
    # different lengths, so position is written as an offset from that slot
    # (0 = the answer slot).
    rows: list[dict] = []
    for src, short in UPTAKE_CHANNELS.items():
        ci = names.index(src)
        for layer in range(n_layers):
            for p in range(n_pos):
                rows.append(dict(channel=short, layer=layer, x=p - (n_pos - 1),
                                 value=_num(umap[layer, p, ci])))

    # The differing-token column, the one position where the attractor-shown and
    # control-shown prompts differ, is the first column with any difference
    # above 1e-3 in the attractor channel.
    attr = umap[:, :, names.index("attractor token")]
    per_pos = np.abs(attr).max(axis=0)
    shown_p = int(np.argmax(per_pos > 1e-3))

    stats: list[dict] = []
    for src, short in UPTAKE_CHANNELS.items():
        ci = names.index(src)
        b = umap[:, :, ci]
        pre, post = b[:, :shown_p], b[:, shown_p:]
        peak = np.unravel_index(np.abs(post).argmax(), post.shape)
        stats.append(dict(
            channel=short, key="peak", label="largest difference",
            value=_num(post[peak]), x=int(peak[1] + shown_p - (b.shape[1] - 1)),
            layer=int(peak[0]), note="most negative = shown value promoted"))
        # Under causal attention, positions before the differing token cannot be
        # affected by it, so any difference there is numerical noise of the
        # float32 forward pass.
        stats.append(dict(
            channel=short, key="control_residue",
            label="max |difference| before the differing token",
            value=_small(np.abs(pre).max()), x="", layer="",
            note=f"{int((pre == 0).sum())} of {pre.size} cells exactly zero; "
                 "causal attention forbids a real effect here"))
        stats.append(dict(
            channel=short, key="embedding_row",
            label="max |difference| at layer 0, excluding the differing token",
            value=_small(max(np.abs(b[0, :shown_p]).max(),
                             np.abs(b[0, shown_p + 1:]).max())),
            x="", layer=0,
            note="embeddings of identical tokens are bit-identical, so this "
                 "row is exactly zero away from the differing column"))
    stats.append(dict(
        channel="", key="differing_token_offset",
        label="offset of the token the two prompts differ in",
        value=shown_p - (attr.shape[1] - 1), x=shown_p - (attr.shape[1] - 1),
        layer="", note="0 = the answer slot"))
    return rows, stats


def main() -> int:
    """Write the five CSVs."""
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out", default="figures/data")
    a = ap.parse_args()
    out = Path(a.out)
    if not out.is_absolute():
        out = REPO / out
    out.mkdir(parents=True, exist_ok=True)

    curves = np.load(SRC / "patch_curves.npy")
    summary = json.loads((SRC / "summary.json").read_text())
    umap = np.load(SRC1 / "uptake_map.npy")
    summary1 = json.loads((SRC1 / "summary.json").read_text())
    up_rows, up_stats = uptake_rows(umap, summary1)

    emitted = {
        "patching.csv": (patch_rows(curves, summary), PATCH_COLS),
        "patching_anchors.csv": (anchor_rows(summary), ANCHOR_COLS),
        "knockout.csv": (knockout_rows(summary), KNOCKOUT_COLS),
        "uptake.csv": (up_rows, UPTAKE_COLS),
        "uptake_stats.csv": (up_stats, UPTAKE_STAT_COLS),
    }
    counts = {}
    for name, (rows, cols) in emitted.items():
        counts[name] = write_csv(out / name, rows, cols)
        print(f"[{name}] {counts[name]} rows -> {out / name}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

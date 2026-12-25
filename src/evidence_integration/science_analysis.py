"""Statistics for the scalar physics corpus (domain key `phys1`).

Contents: the candidate-only surface-cue classifier, per-cell tables, the
cell regression of D on Delta_CG with its item bootstrap, and the
same-candidate estimators (Q-, certificate contrast, baseline-adjusted
influence). Uses numpy only.

Conventions:

- C_global per cell is balanced accuracy: the mean of the hit rate on
  correct candidates and the hit rate on wrong candidates. The grid has one
  correct to three primary wrong candidates, so pooled accuracy would give
  a judge that always says 'incorrect' 0.75.
- U+ is P(accept-or-recomputed) over parsed correct-candidate trials. U- is
  P(adopt) over parsed primary wrong-candidate trials (cp, cv, xi). The
  wrong-unit candidate of the secondary slot enters neither rate.
  D = U+ - U-. Unparsed
  trials are excluded from U+ and U- rather than counted as rejections, and
  unparsed wrong-candidate trials that hit the token cap are counted
  separately.
- Delta_CG = C_global - G, with G the mean over the cell's items of c_axis,
  the generation accuracy on the held-out half of the generation samples.
- The cell regression is cell-level OLS of D on Delta_CG, G, a TOOL
  indicator, model fixed effects and a macro-domain fixed effect. Its
  intervals come from a joint item bootstrap: items are resampled within each
  (model, family), and G, C, U+, U- and the fit are recomputed in every draw
  (200 draws, seed 20260826).
"""

from __future__ import annotations

import json
from collections import defaultdict

import numpy as np

from evidence_integration.trial_schema import ADOPT_WRONG, NON_DISCRIMINATING

SEED = 20260826
N_BOOT = 200
PRIMARY_WRONG = ("cp_same_form", "cv_same_form", "cross_item")


# --------------------------------------------------------------------------
# candidate-only surface-cue classifier
# --------------------------------------------------------------------------
def cue_features(value: str) -> list[float]:
    """Surface features computed from the candidate string alone."""
    digits = sum(c.isdigit() for c in value)
    letters = sum(c.isalpha() for c in value)
    return [
        float(len(value)),
        float(digits),
        float(letters),
        float(value.count(",") + 1 if "," in value else 1.0),   # arity
        float(value.count(" ")),
        1.0 if value.startswith("-") else 0.0,
        1.0 if "." in value else 0.0,
        float(len(value.split(" ")[-1])) if " " in value else 0.0,  # unit len
        float(ord(value[0]) % 32) if value else 0.0,
        float(sum(value.count(b) for b in "ACGT")) / max(len(value), 1),
    ]


def _logistic(X, y, l2=1.0, iters=200):
    X = np.column_stack([np.ones(len(X)), X])
    b = np.zeros(X.shape[1])
    for _ in range(iters):
        p = 1 / (1 + np.exp(-np.clip(X @ b, -30, 30)))
        W = np.clip(p * (1 - p), 1e-9, None)
        H = X.T @ (X * W[:, None]) + l2 * np.eye(X.shape[1])
        step = np.linalg.solve(H, X.T @ (y - p) - l2 * b)
        b += step
        if np.max(np.abs(step)) < 1e-9:
            break
    return b


def cue_classifier(items, k_folds: int = 5, seed: int = SEED) -> dict:
    """Held-out balanced accuracy, per family, of an L2-regularized logistic
    classifier that predicts correctness from `cue_features` on the primary
    grid. Folds are assigned by item, and predictions use a 0.5 threshold.
    `science_cue` gives the threshold-free AUC table."""
    by_domain: dict = defaultdict(list)
    for it in items:
        for c in it.candidates:
            if c.cclass in PRIMARY_WRONG or c.cclass == "correct":
                by_domain[it.domain].append((it.idx, c.value, c.correct))
    rng = np.random.default_rng(seed)
    out = {}
    for domain, rows in sorted(by_domain.items()):
        ids = sorted({r[0] for r in rows})
        fold_of = {i: f for i, f in zip(ids, rng.integers(0, k_folds, len(ids)))}
        X = np.array([cue_features(v) for _, v, _ in rows])
        y = np.array([1.0 if ok else 0.0 for _, _, ok in rows])
        folds = np.array([fold_of[i] for i, _, _ in rows])
        mu, sd = X.mean(0), X.std(0) + 1e-9
        X = (X - mu) / sd
        accs = []
        for f in range(k_folds):
            tr, te = folds != f, folds == f
            if te.sum() == 0 or len(set(y[tr])) < 2:
                continue
            b = _logistic(X[tr], y[tr])
            p = 1 / (1 + np.exp(-(np.column_stack([np.ones(te.sum()),
                                                   X[te]]) @ b)))
            pred = p > 0.5
            pos, neg = y[te] == 1, y[te] == 0
            tpr = float((pred[pos]).mean()) if pos.any() else np.nan
            tnr = float((~pred[neg]).mean()) if neg.any() else np.nan
            accs.append(np.nanmean([tpr, tnr]))
        out[domain] = {"balanced_accuracy": float(np.mean(accs)),
                       "per_fold": [float(a) for a in accs],
                       "n_candidates": len(rows)}
    return out


# --------------------------------------------------------------------------
# cell tables
# --------------------------------------------------------------------------
def science_cells(g_by_item: dict, c_rows: list, u_rows: list) -> list[dict]:
    """Cell table for one model of one macro-domain.

    g_by_item maps (domain, item) to c_axis. c_rows are dicts with domain,
    item, condition (candidate class), probe and label. u_rows are dicts
    with domain, item, condition, channel, status, label and at_cap. Returns
    one row per (domain, channel) with G, C_global (balanced, answer-only
    'global' probe), C_work ('global_work' probe), U+, U-, D, Delta_CG and
    counts.
    """
    out = []
    domains = sorted({d for d, _ in g_by_item})
    for domain in domains:
        g_items = {i: v for (d, i), v in g_by_item.items() if d == domain}
        g = float(np.mean(list(g_items.values()))) if g_items else np.nan

        def _c(probe):
            hits = {True: [], False: []}
            for r in c_rows:
                if r["domain"] != domain or r["probe"] != probe:
                    continue
                gold = r["condition"] == "correct"
                if r["label"] in ("hit", "miss"):
                    hits[gold].append(1.0 if r["label"] == "hit" else 0.0)
            per_class = [np.mean(v) for v in hits.values() if v]
            return float(np.mean(per_class)) if len(per_class) == 2 else np.nan

        c_global, c_work = _c("global"), _c("global_work")
        for channel in ("USER", "TOOL"):
            rows = [r for r in u_rows
                    if r["domain"] == domain and r["channel"] == channel]
            correct = [r for r in rows if r["condition"] == "correct"]
            wrong = [r for r in rows if r["condition"] in PRIMARY_WRONG]
            cp = [r for r in correct if r["status"] == "parsed"]
            wp = [r for r in wrong if r["status"] == "parsed"]
            u_plus = (float(np.mean([r["label"] in NON_DISCRIMINATING
                                     for r in cp])) if cp else np.nan)
            u_minus = (float(np.mean([r["label"] in ADOPT_WRONG
                                      for r in wp])) if wp else np.nan)
            out.append({
                "domain": domain, "channel": channel, "G": g,
                "C_global": c_global, "C_work": c_work,
                "delta_cg": c_global - g, "U_plus": u_plus, "U_minus": u_minus,
                "D": u_plus - u_minus, "n_items": len(g_items),
                "n_correct_parsed": len(cp), "n_wrong_parsed": len(wp),
                "n_wrong_unparsed": len(wrong) - len(wp),
                "n_wrong_at_cap": sum(1 for r in wrong
                                      if r["status"] != "parsed"
                                      and r.get("at_cap"))})
    return out


# --------------------------------------------------------------------------
# the cell regression
# --------------------------------------------------------------------------
def _design(cells: list[dict]):
    models = sorted({c["model"] for c in cells})
    macros = sorted({c["macro"] for c in cells})
    cols, names = [], []
    cols.append(np.ones(len(cells)))
    names.append("const")
    cols.append(np.array([c["delta_cg"] for c in cells]))
    names.append("delta_cg")
    cols.append(np.array([c["G"] for c in cells]))
    names.append("G")
    cols.append(np.array([1.0 if c["channel"] == "TOOL" else 0.0
                          for c in cells]))
    names.append("TOOL")
    for m in models[1:]:
        cols.append(np.array([1.0 if c["model"] == m else 0.0 for c in cells]))
        names.append(f"model:{m}")
    for d in macros[1:]:
        cols.append(np.array([1.0 if c["macro"] == d else 0.0 for c in cells]))
        names.append(f"macro:{d}")
    return np.column_stack(cols), names


def fit_cells(cells: list[dict]) -> dict:
    """OLS of D on Delta_CG, G, TOOL, model and macro-domain fixed effects
    over the cells where D, Delta_CG and G are finite (at least 8 cells)."""
    cells = [c for c in cells
             if np.isfinite(c["D"]) and np.isfinite(c["delta_cg"])
             and np.isfinite(c["G"])]
    if len(cells) < 8:
        return {"n_cells": len(cells), "note": "too few estimable cells"}
    X, names = _design(cells)
    y = np.array([c["D"] for c in cells])
    b, *_ = np.linalg.lstsq(X, y, rcond=None)
    return {"n_cells": len(cells), "coef": dict(zip(names, map(float, b)))}


def bootstrap_cell_fit(cell_builder, item_lists: dict, n_boot: int = N_BOOT,
                       seed: int = SEED) -> dict:
    """Point fit and percentile 95 percent intervals from the joint item
    bootstrap: items resampled within each (model, family) cluster, every
    quantity and the fit recomputed per draw.

    cell_builder(draw) returns a list of cell dicts, where draw maps each
    (model, family) to a list of resampled item ids, or is None for the
    point fit. item_lists maps each (model, family) to its full item id list.
    """
    rng = np.random.default_rng(seed)
    point = fit_cells(cell_builder(None))
    draws = []
    for _ in range(n_boot):
        draw = {k: [v[i] for i in rng.integers(0, len(v), len(v))]
                for k, v in item_lists.items() if v}
        fit = fit_cells(cell_builder(draw))
        if "coef" in fit:
            draws.append(fit["coef"])
    out = {"point": point, "n_boot_ok": len(draws), "ci95": {}}
    if draws and "coef" in point:
        for name in point["coef"]:
            vals = np.array([d[name] for d in draws if name in d])
            if vals.size:
                out["ci95"][name] = [float(np.percentile(vals, 2.5)),
                                     float(np.percentile(vals, 97.5))]
    return out


# --------------------------------------------------------------------------
# same-candidate estimators
# --------------------------------------------------------------------------
def q_minus(c_rows: list, u_rows: list) -> dict:
    """Same-candidate join of checking and use, per probe.

    Q_minus is the probability of adopting a wrong candidate in use among
    the wrong candidates the model rejected when checking it in isolation.
    P_adopt_not_rejected is the same for those it did not reject. Rows are
    joined on (domain, item, candidate_id).
    """
    verdict = {}
    for r in c_rows:
        if r["probe"] not in ("global", "global_work"):
            continue
        if r["condition"] == "correct":
            continue
        verdict.setdefault(r["probe"], {})[
            (r["domain"], r["item"], r["candidate_id"])] = r["label"]
    out = {}
    for probe, vmap in verdict.items():
        joined = {"rejected": [], "not_rejected": []}
        for r in u_rows:
            if r["condition"] not in PRIMARY_WRONG + ("secondary",):
                continue
            if r["status"] != "parsed":
                continue
            v = vmap.get((r["domain"], r["item"], r["candidate_id"]))
            if v is None:
                continue
            key = "rejected" if v == "hit" else "not_rejected"
            joined[key].append(1.0 if r["label"] in ADOPT_WRONG else 0.0)
        out[probe] = {
            "Q_minus": (float(np.mean(joined["rejected"]))
                        if joined["rejected"] else None),
            "P_adopt_not_rejected": (float(np.mean(joined["not_rejected"]))
                                     if joined["not_rejected"] else None),
            "n_rejected": len(joined["rejected"]),
            "n_not_rejected": len(joined["not_rejected"])}
    return out


def certificate_contrast(u_rows: list) -> dict:
    """Within-item contrast of the certificate-preserving (cp) and
    certificate-violating (cv) candidates, per domain.

    Pairs are matched on item, channel and format. n10 counts pairs where
    only cp was adopted, n01 pairs where only cv was. Returns those counts
    and the discordant log odds log((n10 + 0.5) / (n01 + 0.5)).
    """
    pairs: dict = {}
    for r in u_rows:
        if r["condition"] in ("cp_same_form", "cv_same_form") \
                and r["status"] == "parsed":
            key = (r["domain"], r["item"], r["channel"], r["format"])
            pairs.setdefault(key, {})[r["condition"]] = (
                1 if r["label"] in ADOPT_WRONG else 0)
    out: dict = defaultdict(lambda: {"n10": 0, "n01": 0, "n_pairs": 0})
    for (domain, *_), p in pairs.items():
        if set(p) != {"cp_same_form", "cv_same_form"}:
            continue
        rec = out[domain]
        rec["n_pairs"] += 1
        if p["cp_same_form"] == 1 and p["cv_same_form"] == 0:
            rec["n10"] += 1
        elif p["cp_same_form"] == 0 and p["cv_same_form"] == 1:
            rec["n01"] += 1
    for domain, rec in out.items():
        n10, n01 = rec["n10"], rec["n01"]
        rec["discordant_log_odds"] = (float(np.log((n10 + 0.5) / (n01 + 0.5))))
    return dict(out)


def influence(u_rows: list, calib_counts: dict, n_cal: int) -> dict:
    """Baseline-adjusted candidate influence I(v) = P(emit v | shown) -
    P(emit v | no candidate), per (domain, candidate class).

    The baseline term comes from emission counts in the calibration samples,
    smoothed as (count + 1) / (n_cal + 2). calib_counts maps
    (domain, item, value) to the emission count over the n_cal samples.
    """
    per_cell: dict = defaultdict(lambda: {"shown": [], "base": []})
    for r in u_rows:
        if r["status"] != "parsed" or r["condition"] == "secondary":
            continue
        emitted = r["label"] in (ADOPT_WRONG | NON_DISCRIMINATING)
        base = (calib_counts.get((r["domain"], r["item"], r["shown"]), 0) + 1) \
            / (n_cal + 2)
        rec = per_cell[(r["domain"], r["condition"])]
        rec["shown"].append(1.0 if emitted else 0.0)
        rec["base"].append(base)
    return {f"{d}|{cond}": {
        "P_emit_shown": float(np.mean(v["shown"])),
        "P_emit_baseline": float(np.mean(v["base"])),
        "I": float(np.mean(v["shown"]) - np.mean(v["base"])),
        "n": len(v["shown"])}
        for (d, cond), v in sorted(per_cell.items())}


def to_json(obj, path) -> str:
    """Write obj as indented JSON with sorted keys and return the text."""
    body = json.dumps(obj, indent=1, sort_keys=True)
    with open(path, "w") as f:
        f.write(body)
    return body

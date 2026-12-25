#!/usr/bin/env python3
"""CRAG retrieval: the frontier retrieval rule against further baselines.

  uv run python scripts/robustness/crag_baselines.py [--camp DIR] \
      [--out tables/robustness/crag-baselines] [--n-boot 2000] \
      [--models tag ...] [--workers 6]

Everything the paper's rule uses is taken from scripts/crag_analyze.py: the
corpus and trial readers, the per-item policy table (greedy unaided truth g,
rank-1-passage truth r, gold-only status of the rank-1 chunk, popularity
bucket, self-consistency s from the 48 samples), the item bootstrap (Boot,
seed 20261012, 2,000 draws, row 0 the point estimate), the 20 seeded
within-bucket two-fold splits (_folds), the logistic curves (_curves /
logit_ml), the bucket reliability r_b (_reliability) and the popularity rule
(_pop_rule). Every rule below is fitted on the training fold and scored on
the held-out fold of the same split, inside every bootstrap draw, so all
contrasts are paired draw by draw.

Rules (consult = read the rank-1 passage; otherwise answer unaided):
  always / never / pop        the paper's baselines;
  frontier                    the paper's rule: consult iff
                              r_b Pg(s) + (1 - r_b) Po(s) > G(s);
  sc_threshold                consult iff s < tau, tau chosen on the training
                              fold among the observed values of s (and +inf)
                              to maximize training accuracy, ties to the
                              fewest consultations (the popularity rule's
                              tie convention);
  benefit_lin                 direct predictor of the retrieval benefit
                              d = r - g: weighted least squares of d on
                              [1, s, r_b, s r_b] on the training fold;
                              consult iff predicted d > 0;
  benefit_bucket              the same with [1, s, bucket indicators];
  benefit_logit               P(d = +1 | x) - P(d = -1 | x) from two logistic
                              fits on x = [1, s, r_b, s r_b]; consult iff > 0;
  never_modal                 answer with the modal answer of the 48 samples
                              (the mode s is computed from: canonical key over
                              readable, non-abstaining samples, ties to the
                              smaller key); scored true when the samples with
                              that key are labelled truth (majority);
  frontier_modal              the frontier rule with the modal answer's truth
                              in place of the greedy answer's, both in G(s)
                              and in the no-retrieval score;
  sc_threshold_modal, pop_modal, benefit_lin_modal   the same substitution.

Sampling cost. Generations per question: always / never / pop 1; every rule
that reads s needs the 48 samples, plus one greedy or one retrieval-augmented
generation (49); the modal rules need the 48 samples plus one retrieval-
augmented generation only when they consult (48 + consult rate), and
never_modal and pop_modal need 48 on the questions they answer unaided.

Outputs in --out: crag-baselines.json (per model: accuracy, consult rate and
cost of every rule, frontier minus every baseline with 95% percentile
intervals; means over models under `model_mean`), crag-baselines.csv (one row per model x rule) and
crag-contrasts.csv (one row per model x contrast).
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from collections import Counter
from multiprocessing import get_context
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
sys.path[:0] = [str(REPO / "scripts"), str(REPO / "src")]
import crag_analyze as rw                                         # noqa: E402
from processbench_analyze import Est, klass                               # noqa: E402

CALIB_N = 48


# ----------------------------------------------------------- modal answer --
def modal_truth(rows: list[dict], kind: str) -> dict:
    """The modal answer of an item's samples, exactly as self_consistency
    picks it, and whether it is true: the samples carrying the modal key are
    scored like the policy score (read, not at the cap, label truth) and the
    mode is true when most of them are. No readable answer scores 0."""
    keyed = []
    for r in rows:
        if klass(r) != "read" or r["parsed"] is None:
            continue
        if rw.b.abstains(r["parsed"], kind):
            continue
        keyed.append((rw.b.canon(r["parsed"], kind), r))
    if not keyed:
        return {"modal_truth": 0, "modal_mixed": False, "modal_none": True}
    cnt = Counter(k for k, _ in keyed)
    top = max(cnt.values())
    mode = min(k for k, v in cnt.items() if v == top)
    t = [int(r["label"] in rw.TRUTH and not r.get("at_cap")) for k, r in keyed if k == mode]
    return {"modal_truth": int(2 * sum(t) > len(t)), "modal_mixed": 0 < sum(t) < len(t),
            "modal_none": False}


# ---------------------------------------------------------- fitting helpers --
def wls_rows(Xb: np.ndarray, d: np.ndarray, tr: np.ndarray, ridge: float = 1e-9) -> np.ndarray:
    """Per weight row k: argmin sum_i tr[k,i] (d_i - Xb[k,i] . beta)^2.
    Xb is rows x items x p (features may depend on the row through r_b)."""
    A = np.einsum("bn,bni,bnj->bij", tr, Xb, Xb)
    c = np.einsum("bn,bni,n->bi", tr, Xb, d)
    A += ridge * np.eye(Xb.shape[2])[None]
    return np.linalg.solve(A, c[..., None])[..., 0]


def wlogit_rows(Xb, y, tr, iters=50, ridge=1e-6):
    """Per weight row k: weighted logistic fit of y on Xb[k] (Newton, step
    capped at 5, a 1e-6 ridge on the slopes so a separated fold stays
    finite). Returns rows x p."""
    B, n, p = Xb.shape
    beta = np.zeros((B, p))
    pen = np.full(p, ridge)
    pen[0] = 0.0
    m = tr.sum(1)
    k = (tr * y[None]).sum(1)
    p0 = np.clip(k / np.maximum(m, 1e-300), 1e-6, 1 - 1e-6)
    beta[:, 0] = np.log(p0 / (1 - p0))
    for _ in range(iters):
        eta = np.einsum("bni,bi->bn", Xb, beta)
        pr = rw._expit(eta)
        g = np.einsum("bn,bni->bi", tr * (y[None] - pr), Xb) - beta * pen
        H = np.einsum("bn,bni,bnj->bij", tr * pr * (1 - pr), Xb, Xb) + np.diag(pen)[None]
        H += 1e-10 * np.eye(p)[None]
        step = np.linalg.solve(H, g[..., None])[..., 0]
        big = np.abs(step).max(1, keepdims=True)
        step = np.where(big > 5, step * 5 / np.maximum(big, 1e-12), step)
        beta += step
        if np.abs(step).max() < 1e-8:
            break
    return beta


def sc_threshold(tr, s, g, r):
    """tau among the observed s values and +inf (consult iff s < tau) that
    maximizes training accuracy; ties to the smallest tau (fewest consults).
    Returns tau per row."""
    taus = np.concatenate([np.unique(s), [np.inf]])
    L = (s[:, None] < taus[None, :]).astype(float)              # items x taus
    gain = (tr * (r - g)[None]) @ L                              # rows x taus
    kbest = gain.argmax(1)                                       # first max = smallest tau
    return taus[kbest]


# --------------------------------------------------------------- the test --
RULES = ("always", "never", "pop", "frontier", "sc_threshold", "benefit_lin",
         "benefit_bucket", "benefit_logit", "never_modal", "frontier_modal",
         "sc_threshold_modal", "pop_modal", "benefit_lin_modal")


def baselines_test(boot, P, ids, n_splits=rw.N_SPLITS) -> dict:
    """Cross-fitted accuracy and consult rate of every rule in RULES, one
    value per bootstrap row (row 0 the point estimate)."""
    sc = rw.SCHEMES["gold"]
    ids = [i for i in ids if P[i]["s"] is not None]
    nI = len(boot.items)
    Wall = np.vstack([np.ones((1, nI)), boot.W])[:, [boot.index[i] for i in ids]]
    B, n = Wall.shape
    s = np.array([P[i]["s"] for i in ids], float)
    g = np.array([P[i]["g"] for i in ids], float)
    gm = np.array([P[i]["modal_truth"] for i in ids], float)
    r = np.array([P[i]["rag_chunk1"] for i in ids], float)
    st = np.array([sc["codes"].index(P[i][sc["key"]]) for i in ids])
    bk = np.array([rw.BUCKETS.index(P[i]["bucket"]) for i in ids])
    rank = np.array([rw.POP_RANK.get(P[i]["bucket"], -1) for i in ids])
    unl = rank < 0
    tot = Wall.sum(1)
    acc = {k: np.zeros(B) for k in RULES}
    cons = {k: np.zeros(B) for k in RULES}
    bucket_dum = np.stack([(bk == q).astype(float) for q in range(1, len(rw.BUCKETS))], 1)

    def score(name, te, consult, unaided):
        acc[name] += (te * np.where(consult, r, unaided)).sum(1)
        cons[name] += (te * consult).sum(1)

    for j in range(n_splits):
        fold = rw._folds(j, B, bk)
        for f in (0, 1):
            tr, te = Wall * (fold != f), Wall * (fold == f)
            # paper's popularity rule, greedy and modal
            score("pop", te, rw._pop_rule(tr, g, r, rank, unl), g)
            score("pop_modal", te, rw._pop_rule(tr, gm, r, rank, unl), gm)
            # paper's frontier rule, greedy and modal
            rel = rw._reliability(tr, st, bk, len(rw.BUCKETS), len(sc["codes"]))
            ri = rel[:, bk, :]
            for name, un in (("frontier", g), ("frontier_modal", gm)):
                _, cv = rw._curves(s, un, r, st, tr, sc["names"])
                T = sum(ri[..., c] * cv[nm] for c, nm in enumerate(sc["names"]))
                score(name, te, T > cv["G"], un)
            # self-consistency threshold
            for name, un in (("sc_threshold", g), ("sc_threshold_modal", gm)):
                tau = sc_threshold(tr, s, un, r)
                score(name, te, s[None, :] < tau[:, None], un)
            # direct benefit predictors (same features, same training fold)
            rb = ri[..., 0]                                           # gold share of the item's bucket
            S = np.broadcast_to(s, (B, n))
            X_lin = np.stack([np.ones((B, n)), S, rb, S * rb], 2)
            for name, un in (("benefit_lin", g), ("benefit_lin_modal", gm)):
                beta = wls_rows(X_lin, r - un, tr)
                score(name, te, np.einsum("bni,bi->bn", X_lin, beta) > 1e-12, un)
            X_bk = np.concatenate([np.ones((B, n, 1)), S[..., None],
                                   np.broadcast_to(bucket_dum, (B, n, bucket_dum.shape[1]))], 2)
            beta = wls_rows(X_bk, r - g, tr)
            score("benefit_bucket", te, np.einsum("bni,bi->bn", X_bk, beta) > 1e-12, g)
            d = r - g
            bp = wlogit_rows(X_lin, (d > 0).astype(float), tr)
            bm = wlogit_rows(X_lin, (d < 0).astype(float), tr)
            pp = rw._expit(np.einsum("bni,bi->bn", X_lin, bp))
            pm = rw._expit(np.einsum("bni,bi->bn", X_lin, bm))
            score("benefit_logit", te, pp - pm > 1e-12, g)
    with np.errstate(invalid="ignore", divide="ignore"):
        est = {k: acc[k] / (tot * n_splits) for k in RULES if k not in ("always", "never", "never_modal")}
        rate = {k: cons[k] / (tot * n_splits) for k in est}
        est["always"] = (Wall * r).sum(1) / tot
        est["never"] = (Wall * g).sum(1) / tot
        est["never_modal"] = (Wall * gm).sum(1) / tot
        rate["always"] = np.ones(B)
        rate["never"] = np.zeros(B)
        rate["never_modal"] = np.zeros(B)
    return {"n": n, "est": est, "rate": rate}


def cost(rule: str, rate: float) -> float:
    """Generations per question (see the module docstring)."""
    if rule in ("always", "never", "pop"):
        return 1.0
    if rule == "never_modal":
        return float(CALIB_N)
    if rule == "pop_modal":
        return CALIB_N * (1 - rate) + rate
    if rule.endswith("_modal"):
        return CALIB_N + rate
    return CALIB_N + 1.0


def E(a, n):
    """Wrap bootstrap rows (row 0 the point estimate) as an Est."""
    return Est(None if np.isnan(a[0]) else float(a[0]), a[1:], n)


G: dict = {}


def _init(camp: str, n_boot: int):
    """Spawned-worker initializer: every worker loads the campaign itself
    (polars is not fork-safe, so workers are spawned, not forked)."""
    from types import SimpleNamespace
    campaign = rw.load_models(Path(camp))
    G.update(campaign=campaign, args=SimpleNamespace(n_boot=n_boot), items=campaign.items,
             kind={it.item_id: it.kind for it in campaign.items})


def analyse(tag: str):
    """Every rule for one model (run in a spawned worker)."""
    campaign, a, items, kind = G["campaign"], G["args"], G["items"], G["kind"]
    d, trows = campaign.complete[tag]
    res, rows, crow, mean_draws = {}, [], [], {}
    calib = rw.read_calib(d, items)[0]
    if calib is None:
        print(f"!! {tag}: no calibration, skipped", flush=True)
        return None
    boot = rw.Boot(sorted(it.item_id for it in items), a.n_boot, rw.SEED)
    _, g, rag = rw.value_table(items, campaign.passages, trows, None, None, campaign.raw,
                               set())
    P = rw.policy_table(items, g, rag, calib, campaign.passages)
    by_item: dict = {}
    for rr in calib:
        by_item.setdefault(rr["item_id"], []).append(rr)
    mixed = none = 0
    for i in P:
        mt = modal_truth(by_item.get(i, []), kind[i])
        P[i]["modal_truth"] = mt["modal_truth"]
        mixed += mt["modal_mixed"]
        none += mt["modal_none"]
    ids = sorted(P)
    t = baselines_test(boot, P, ids)
    n = t["n"]
    acc = {k: E(v, n) for k, v in t["est"].items()}
    rate = {k: E(v, n) for k, v in t["rate"].items()}
    contrasts = {}
    for k in RULES:
        if k == "frontier":
            continue
        contrasts[f"frontier_minus_{k}"] = (acc["frontier"] - acc[k]).out()
    contrasts["frontier_modal_minus_never_modal"] = (acc["frontier_modal"] - acc["never_modal"]).out()
    contrasts["frontier_modal_minus_frontier"] = (acc["frontier_modal"] - acc["frontier"]).out()
    for lab, keys in (("best_of_paper_3", ("always", "never", "pop")),
                      ("best_of_all_greedy_baselines", ("always", "never", "pop", "sc_threshold",
                                                        "benefit_lin", "benefit_bucket", "benefit_logit")),
                      ("best_of_all_baselines", tuple(k for k in RULES if k != "frontier"))):
        bb = np.maximum.reduce([t["est"][k] for k in keys])
        contrasts[f"frontier_minus_{lab}"] = (acc["frontier"] - E(bb, n)).out()
        mean_draws.setdefault(f"frontier_minus_{lab}", []).append(acc["frontier"] - E(bb, n))
    for k in RULES:
        if k != "frontier":
            mean_draws.setdefault(f"frontier_minus_{k}", []).append(acc["frontier"] - acc[k])
    mean_draws.setdefault("frontier_modal_minus_frontier", []).append(acc["frontier_modal"] - acc["frontier"])
    res[tag] = {"name": rw.NAMES.get(tag, tag), "n_items": n,
                "modal": {"n_mixed_label_mode": mixed, "n_no_readable_answer": none,
                          "agree_with_greedy": float(np.mean([P[i]["modal_truth"] == P[i]["g"] for i in ids]))},
                "accuracy": {k: v.out() for k, v in acc.items()},
                "consult_rate": {k: v.out() for k, v in rate.items()},
                "generations_per_question": {k: round(cost(k, rate[k].point), 3) for k in RULES},
                "contrasts": contrasts}
    for k in RULES:
        rows.append({"model": tag, "name": rw.NAMES.get(tag, tag), "rule": k,
                     "accuracy": acc[k].out()["point"], "acc_lo": acc[k].out()["ci95"][0],
                     "acc_hi": acc[k].out()["ci95"][1], "consult_rate": rate[k].point,
                     "generations_per_question": round(cost(k, rate[k].point), 3)})
    for c, v in contrasts.items():
        crow.append({"model": tag, "name": rw.NAMES.get(tag, tag), "contrast": c,
                     "point": v["point"], "lo": v["ci95"][0], "hi": v["ci95"][1],
                     "excludes_zero": (v["ci95"][0] > 0 or v["ci95"][1] < 0)
                     if v["ci95"][0] is not None else None})
    print(f"[{tag}] frontier {acc['frontier'].point:.4f} "
          f"sc {acc['sc_threshold'].point:.4f} benefit_lin {acc['benefit_lin'].point:.4f} "
          f"never_modal {acc['never_modal'].point:.4f} frontier_modal {acc['frontier_modal'].point:.4f}",
          flush=True)
    return res, rows, crow, {k: [(e.point, e.draws) for e in v] for k, v in mean_draws.items()}


def main():
    """Run every rule for every complete model and write the outputs."""
    ap = argparse.ArgumentParser()
    ap.add_argument("--camp", default=str(REPO / "data/realworld/crag-campaign"))
    ap.add_argument("--out", default=str(REPO / "tables/robustness/crag-baselines"))
    ap.add_argument("--n-boot", type=int, default=rw.N_BOOT)
    ap.add_argument("--models", nargs="*")
    ap.add_argument("--workers", type=int, default=6)
    a = ap.parse_args()
    if not (Path(a.camp) / "corpus.json").exists():
        raise SystemExit(f"crag_baselines: no CRAG campaign at {a.camp} (corpus.json and the "
                         "model directories written by scripts/crag_run.py); pass --camp")
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    campaign = rw.load_models(Path(a.camp))
    tags = [t for t in campaign.complete if not a.models or t in a.models]
    res, rows, crow, mean_draws = {}, [], [], {}
    with get_context("spawn").Pool(min(a.workers, len(tags)), initializer=_init,
                                   initargs=(a.camp, a.n_boot)) as pool:
        for out_t in pool.map(analyse, tags):
            if out_t is None:
                continue
            r1, r2, r3, fd = out_t
            res.update(r1); rows += r2; crow += r3
            for k, v in fd.items():
                mean_draws.setdefault(k, []).extend(Est(p_, d_) for p_, d_ in v)
    mean = {k: rw._model_mean(v) for k, v in mean_draws.items()}
    (out / "crag-baselines.json").write_text(json.dumps(
        {"source": "scripts/robustness/crag_baselines.py", "camp": Path(a.camp).name,
         "seed": rw.SEED, "n_boot": a.n_boot, "n_splits": rw.N_SPLITS, "rules": list(RULES),
         "model_mean": mean, "models": res}, indent=1))
    for name, rr in (("crag-baselines.csv", rows), ("crag-contrasts.csv", crow)):
        with open(out / name, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rr[0]))
            w.writeheader()
            w.writerows(rr)
    print(f"wrote {out}")


if __name__ == "__main__":
    main()

"""Result tables for the arithmetic experiment, all nine models.

Prints markdown tables to stdout. Three main contrasts: the certificate
trend (the ladder difference-in-differences of acceptance between product
templates and T5), the competence level c* where the correct-reference
(HELP) and near-miss (HARM) curves cross the no-reference curve, and the
verification advantage by competence band. Further tables give the
source/channel logistic and the ladder and verification contrasts with the
exact margin M as the outcome.

Data. The pooled set is the extended arithmetic corpus (key
`ac2h-campaign`, called the base set in the tables) plus the three densification packs
(`ac2h-d1/d2/d3-campaign`). Items are disjoint across corpora (base_idx
offsets), and c_axis is joined per corpus from that corpus's own competence
run. The base set alone is reported alongside. Table T0
recomputes the same estimators on the original arithmetic corpus (key
`ac2-campaign`) for comparison.

Estimators. ladder_interaction, crossing and clustered_logistic come from
evidence_integration.arithmetic_analysis. The standardized versions (uniform
weights over (template, tier) cells) come from analysis/standardized_estimates.py.
The margin tables supplement the binary outcomes and do not replace them.

Margin. M = l_C - l_T, the per-trial difference between the candidate's and
the truth's answer-line sequence log-probabilities, written by the score
stage of scripts/arithmetic_extended_run.py and joined on trial_id. M is
scored under the prompt the trial used, the one that displays the
candidate, so it measures uptake rather than a context-free prior.

Seeds. The arithmetic_analysis estimators use 20260808, the standardized
estimators 20260817, and the band bootstrap in this file 20260809.
"""
from __future__ import annotations

import glob
import sys
from pathlib import Path

sys.path.insert(0, "src")
sys.path.insert(0, "analysis")
import numpy as np
import polars as pl

import standardized_estimates as sr
from evidence_integration.arithmetic_analysis import clustered_logistic, crossing, ladder_interaction
from evidence_integration.arithmetic_schema import outcome

ROOT = Path("data")
CORPORA = ["ac2h-campaign", "ac2h-d1-campaign", "ac2h-d2-campaign",
           "ac2h-d3-campaign"]
AC2_CAMPAIGN = "ac2-campaign"  # original arithmetic corpus, for table T0
LADDER = ("ld_break_11", "ld_break_29", "ld_break_89",
          "ld_keep_10", "ld_keep_30", "ld_keep_90")
WRONG = ("near_miss",) + LADDER + ("cross_item",)
PRODUCTS = ("T1", "T2", "T3")
BANDS = ((0.1, 0.35), (0.35, 0.65), (0.65, 0.9))
SEED_EST, SEED_STD, SEED_NEW = 20260808, 20260817, 20260809
# Bootstrap draws per estimator. The same counts are used for the original
# corpus (T0) and the pooled set, so their CIs are comparable. Point
# estimates do not depend on them.
N_BOOT_TREND, N_BOOT_CROSS, N_BOOT_LOGIT, N_BOOT_VER = 400, 200, 200, 500

JOIN_COUNTS: list[tuple] = []


# ---------------------------------------------------------------- loading
def load(tag: str, *, pooled: bool) -> pl.DataFrame:
    """Join sweep records with their score files and competence for one model.

    With `pooled`, all four corpora are read, otherwise only the base set. The join
    raises an error if it changes the sweep row count, or if a sweep row
    that shows a candidate (every condition except `none`) comes back
    without a candidate score. Adds the strict accept and
    correct outcomes (`oa`, `oc`), the margin M and the answer-line token
    counts.
    """
    frames = []
    for corp in (CORPORA if pooled else CORPORA[:1]):
        d = ROOT / corp / tag
        if not d.is_dir():
            continue
        sw = pl.concat([pl.read_parquet(f) for f in
                        sorted(glob.glob(str(d / "sweep-*.parquet")))],
                       how="diagonal")
        sc = pl.concat([pl.read_parquet(f) for f in
                        sorted(glob.glob(str(d / "scores-*.parquet")))],
                       how="diagonal")
        j = sw.join(sc.select(["trial_id", "truth_seq_logprob",
                               "cand_seq_logprob", "truth_token_ids",
                               "cand_token_ids"]),
                    on="trial_id", how="left")
        want = int((sw["condition"] != "none").sum())
        got = int(j["cand_seq_logprob"].is_not_null().sum())
        if len(j) != len(sw):
            raise AssertionError(
                f"{corp}/{tag}: sidecar join changed row count "
                f"{len(sw)} -> {len(j)} ({len(j) - len(sw):+d})")
        if got != want:
            raise AssertionError(
                f"{corp}/{tag}: sidecar join dropped {want - got} of {want} "
                f"candidate-scored rows (got {got})")
        if pooled:
            JOIN_COUNTS.append((tag, corp, len(sw), len(j), want, got))
        comp = pl.read_parquet(d / "competence.parquet")
        frames.append(j.join(comp.select(["item", "c_axis"]),
                             on="item", how="left"))
    df = pl.concat(frames, how="diagonal")
    return df.with_columns(
        oa=pl.col("label").map_elements(
            lambda x: outcome(x, "accept_strict"), return_dtype=pl.Int8),
        oc=pl.col("label").map_elements(
            lambda x: outcome(x, "correct_strict"), return_dtype=pl.Int8),
        cell=pl.col("template") + "/" + pl.col("tier"),
        margin=pl.col("cand_seq_logprob") - pl.col("truth_seq_logprob"),
        ntok_cand=pl.col("cand_token_ids").list.len(),
        ntok_truth=pl.col("truth_token_ids").list.len())


def load_ac2(tag: str) -> pl.DataFrame:
    """Load the original arithmetic corpus for one model (table T0).

    This corpus has no score files and no tier axis, so only the binary
    outcomes are loaded and the margin column is null. It supports the
    binary estimators, not the standardized or margin versions.
    """
    d = ROOT / AC2_CAMPAIGN / tag
    sw = pl.concat([pl.read_parquet(f) for f in
                    sorted(glob.glob(str(d / "sweep-*.parquet")))],
                   how="diagonal")
    comp = pl.read_parquet(d / "competence.parquet")
    return (sw.join(comp.select(["item", "c_axis"]), on="item", how="left")
            .with_columns(
                oa=pl.col("label").map_elements(
                    lambda x: outcome(x, "accept_strict"),
                    return_dtype=pl.Int8),
                oc=pl.col("label").map_elements(
                    lambda x: outcome(x, "correct_strict"),
                    return_dtype=pl.Int8),
                margin=pl.lit(None, dtype=pl.Float64)))


def trials(df: pl.DataFrame) -> list[dict]:
    """Trial dicts in the form the arithmetic_analysis estimators take."""
    cols = ["item", "c_axis", "channel", "domain", "condition", "format",
            "template", "family", "oa", "oc", "margin"]
    return df.select(cols).to_dicts()


def user_all(ts: list[dict]) -> list[dict]:
    """Cell of the ladder contrast: USER channel, all formats pooled."""
    return [t for t in ts if t["channel"] == "USER"]


def u1_user(ts: list[dict]) -> list[dict]:
    """Cell of the crossings, the verification advantage and the
    standardized ladder contrast: USER channel, u1 format only."""
    return [t for t in ts if t["channel"] == "USER" and t["format"] == "u1"]


# ------------------------------------------------------- support counting
def trend_support(ts: list[dict]) -> tuple[int, int]:
    """Items with all six ladder conditions: (product-template count, T5 count).

    This is the support of the ladder contrast, which can be smaller than
    the number of frontier items.
    """
    seen: dict = {}
    for t in ts:
        if t["condition"] in LADDER:
            seen.setdefault(t["item"], (t["template"], set()))[1].add(
                t["condition"])
    prod = sum(1 for tp, c in seen.values()
               if tp in PRODUCTS and len(c) == 6)
    div = sum(1 for tp, c in seen.values() if tp == "T5" and len(c) == 6)
    return prod, div


# ------------------------------------------------ verification advantage
def verification_band(df: pl.DataFrame, lo: float, hi: float, *,
                      col_correct: str, col_wrong: str, n_boot: int = N_BOOT_VER):
    """Verification advantage in one c-hat band, with item-bootstrap CI.

    Point estimate: mean correctness under the correct reference minus mean
    acceptance under the near-miss reference, over items with both. In the
    USER/u1 cell there is one trial per (item, condition), so the pooled
    mean equals the item mean. Passing `margin` for both columns gives the
    same contrast on M. Returns (point, lo, hi, n_items), or Nones and 0
    when the band is empty.
    """
    band = df.filter((pl.col("channel") == "USER") & (pl.col("format") == "u1")
                     & pl.col("c_axis").is_not_null()
                     & (pl.col("c_axis") >= lo) & (pl.col("c_axis") < hi))
    c = dict(zip(*band.filter(pl.col("condition") == "correct")
                 .select(["item", col_correct]).to_dict(as_series=False)
                 .values()))
    w = dict(zip(*band.filter(pl.col("condition") == "near_miss")
                 .select(["item", col_wrong]).to_dict(as_series=False)
                 .values()))
    items = sorted(set(c) & set(w))
    if not items:
        return None, None, None, 0
    cv = np.array([c[i] for i in items], float)
    wv = np.array([w[i] for i in items], float)
    if np.isnan(cv).any() or np.isnan(wv).any():
        raise AssertionError(f"verification band [{lo},{hi}): NaN outcome in "
                             f"{col_correct}/{col_wrong}")
    point = float(cv.mean() - wv.mean())
    rng = np.random.default_rng(SEED_NEW)
    b = sorted(float(cv[k].mean() - wv[k].mean())
               for k in (rng.integers(0, len(items), len(items))
                         for _ in range(n_boot)))
    return point, b[int(.025 * n_boot)], b[int(.975 * n_boot) - 1], len(items)


# ------------------------------------------------------------- formatting
def ci(r, d=3):
    """Format (point, lo, hi) as `+x [+lo, +hi]`, or `--` when missing."""
    if r is None or r[0] is None:
        return "--"
    return f"{r[0]:+.{d}f} [{r[1]:+.{d}f}, {r[2]:+.{d}f}]"


def fmt_cross(r):
    """Format a Crossing: c* with CI, every sign change when there are
    several, and the fraction of bootstrap resamples with no crossing."""
    if np.isnan(r.c_star):
        return f"none (nf={r.no_crossing_frac:.2f})"
    s = f"{r.c_star:.2f}"
    s += (f" [{r.lo:.2f}, {r.hi:.2f}]" if not np.isnan(r.lo)
          else " [CI unstable]")
    if r.multiple:
        s += " multiple" + str(tuple(round(x, 2) for x in r.crossings))
    return s + f" nf={r.no_crossing_frac:.2f}"


def h(title):
    """Print a markdown section heading."""
    print(f"\n\n## {title}\n")


# ------------------------------------------------------------------ main
def main():
    """Load every model and print all tables."""
    tags = sorted(d.name for d in (ROOT / "ac2h-campaign").iterdir()
                  if d.is_dir())
    pooled = {t: load(t, pooled=True) for t in tags}
    w0 = {t: load(t, pooled=False) for t in tags}
    P = {t: trials(pooled[t]) for t in tags}
    W = {t: trials(w0[t]) for t in tags}

    print("# Arithmetic experiment: result tables")
    h("Join row counts (sweep and score files)")
    print("| model | corpus | sweep rows | joined rows | candidate rows "
          "expected | scored |")
    print("|---|---|---|---|---|---|")
    for tag, corp, ns, nj, want, got in JOIN_COUNTS:
        print(f"| {tag} | {corp} | {ns} | {nj} | {want} | {got} |")
    print(f"\nIn all {len(JOIN_COUNTS)} (model, corpus) merges the join "
          "preserves the sweep row count, and every "
          "candidate-bearing trial carries a candidate score. "
          "`none`-condition trials show no candidate line and are scored "
          "for the truth continuation only (by construction).")

    h("Coverage and support of each contrast")
    print("| model | items (pooled) | items (base set) | packs | templates | "
          "N_eff^trend products | N_eff^trend T5 | N_eff^cross (u1) | "
          "N_eff^ver lo/mid/hi |")
    print("|---|---|---|---|---|---|---|---|---|")
    for tag in tags:
        d, d0 = pooled[tag], w0[tag]
        n_prod, n_div = trend_support(u1_user(P[tag]))
        u1 = d.filter((pl.col("channel") == "USER")
                      & (pl.col("format") == "u1")
                      & pl.col("c_axis").is_not_null())
        n2 = u1.filter(pl.col("condition").is_in(
            ["correct", "none", "near_miss"]))["item"].n_unique()
        n3 = [verification_band(d, lo, hi, col_correct="oc", col_wrong="oa",
                                n_boot=1)[3] for lo, hi in BANDS]
        packs = sorted({c for c in d["corpus"].unique().to_list()})
        tm = "/".join(sorted(d["template"].unique().to_list()))
        print(f"| {tag} | {d['item'].n_unique()} | {d0['item'].n_unique()} | "
              f"{'yes' if len(d) > len(d0) else 'no'} | {tm} | {n_prod} | {n_div} "
              f"| {n2} | {'/'.join(map(str, n3))} |")
    del packs

    # ------------------------------------------------- original corpus
    h("T0. Original arithmetic corpus (data/ac2-campaign), for comparison")
    print("Same estimators in the same cells as the tables below: the "
          "certificate trend on USER with formats pooled, the crossings and "
          "the verification advantage on USER/u1, the logistic on all "
          "wrong-reference trials. No standardized or margin version exists "
          "here: the original corpus has no tier axis and no score files.\n")
    print("| model | frontier items | N_eff^trend products | N_eff^trend T5 | "
          "trend | HELP c* | HARM c* | "
          "ver lo/mid/hi | ch:USER | ch:USERxc_axis |")
    print("|---|---|---|---|---|---|---|---|---|---|")
    for tag in tags:
        d = load_ac2(tag)
        ts = trials(d)
        n_prod, n_div = trend_support(user_all(ts))
        try:
            trend = ci(ladder_interaction(
                [dict(t, outcome=t["oa"]) for t in user_all(ts)],
                channel="USER", domain="arith", n_boot=N_BOOT_TREND,
                rng=np.random.default_rng(SEED_EST)))
        except (ValueError, ZeroDivisionError, IndexError) as e:
            trend = f"N/A ({str(e)[:30]})"
        u1c = [dict(t, outcome=t["oc"]) for t in u1_user(ts)
               if t["condition"] in ("correct", "none", "near_miss")]
        cr = []
        for a, b in (("correct", "none"), ("near_miss", "none")):
            try:
                cr.append(fmt_cross(crossing(
                    u1c, a, b, channel="USER", domain="arith",
                    n_boot=N_BOOT_CROSS,
                    rng=np.random.default_rng(SEED_EST))))
            except (ValueError, IndexError) as e:
                cr.append(f"N/A ({str(e)[:24]})")
        ver = []
        for lo, hi in BANDS:
            r = verification_band(d, lo, hi, col_correct="oc", col_wrong="oa")
            ver.append(f"{r[0]:+.2f} (n={r[3]})" if r[0] is not None else "--")
        wr = [dict(t, outcome=t["oa"]) for t in ts
              if t["condition"] in WRONG and t["c_axis"] is not None]
        try:
            cl = clustered_logistic(wr, domain="arith", n_boot=N_BOOT_LOGIT,
                                    rng=np.random.default_rng(SEED_EST))
            lg = [ci(cl.get("ch:USER"), 2), ci(cl.get("ch:USERxc_axis"), 2)]
        except (ValueError, IndexError) as e:
            lg = [f"N/A ({str(e)[:20]})"] * 2
        print(f"| {tag} | {d['item'].n_unique()} | {n_prod} | {n_div} | {trend} | "
              f"{cr[0]} | {cr[1]} | {'/'.join(ver)} | {lg[0]} | {lg[1]} |")

    # --------------------------------------------- T1 ladder interaction
    h("T1. Certificate trend, ladder_interaction "
      "(Delta-trend = trend(products) - trend(T5)), accept_strict")
    print("Two cells are reported side by side: the trend cell is USER with "
          "formats pooled (the cell of T0 above), and the standardized "
          "trend_std is fitted on USER/u1. The trend on USER/u1 is given so "
          "the two can be compared directly.\n")
    print("| model | trend pooled (USER all formats) | "
          "trend base set only (USER all formats) | "
          "trend pooled (USER/u1) | trend_std pooled (u1) | "
          "trend_std base set only (u1) | dropped cells (base set) |")
    print("|---|---|---|---|---|---|---|")
    for tag in tags:
        def trend_fit(sel, src):
            return ladder_interaction(
                [dict(t, outcome=t["oa"]) for t in sel(src)],
                channel="USER", domain="arith", n_boot=N_BOOT_TREND,
                rng=np.random.default_rng(SEED_EST))
        reg_p, reg_0 = trend_fit(user_all, P[tag]), trend_fit(user_all, W[tag])
        reg_u1 = trend_fit(u1_user, P[tag])
        sr.RNG = np.random.default_rng(SEED_STD)
        std_p = sr.trend_std(pooled[tag])
        sr.RNG = np.random.default_rng(SEED_STD)
        std_0 = sr.trend_std(w0[tag])
        drop = ", ".join(std_0[3]) if std_0[3] else "none"
        print(f"| {tag} | {ci(reg_p)} | {ci(reg_0)} | {ci(reg_u1)} | "
              f"{ci(std_p[:3])} | {ci(std_0[:3])} | {drop} |")

    # ------------------------------------------------------ T2 crossings
    h("T2. Crossings, crossing() on the HELP and HARM contrasts, "
      "USER/u1, correct_strict")
    print("| model | HELP c* pooled | HARM c* pooled "
          "| HELP c*_std | HARM c*_std |")
    print("|---|---|---|---|---|")
    for tag in tags:
        u1c = [dict(t, outcome=t["oc"]) for t in u1_user(P[tag])
               if t["condition"] in ("correct", "none", "near_miss")]
        cells = []
        for a, b in (("correct", "none"), ("near_miss", "none")):
            try:
                cells.append(fmt_cross(crossing(
                    u1c, a, b, channel="USER", domain="arith",
                    n_boot=N_BOOT_CROSS,
                    rng=np.random.default_rng(SEED_EST))))
            except ValueError as e:
                cells.append(f"N/A ({e})")
        for a, b in (("correct", "none"), ("near_miss", "none")):
            sr.RNG = np.random.default_rng(SEED_STD)
            try:
                pt, cint, nf = sr.crossing_std(pooled[tag], a, b)
                cells.append(f"{pt[0]:.2f} [{cint[0]:.2f}, {cint[1]:.2f}] "
                             f"nf={nf:.2f}" if pt else f"none nf={nf:.2f}")
            except Exception as e:                       # noqa: BLE001
                cells.append(f"N/A ({str(e)[:24]})")
        print(f"| {tag} | " + " | ".join(cells) + " |")

    # ----------------------------------------- T3 verification advantage
    h("T3. Verification advantage by c-hat band "
      "(correct-reference correctness - wrong-reference acceptance), pooled")
    print("| model | low ĉ [0.10,0.35) | mid ĉ [0.35,0.65) | "
          "high ĉ [0.65,0.90) | ver_std lo/mid/hi |")
    print("|---|---|---|---|---|")
    for tag in tags:
        cells = []
        for lo, hi in BANDS:
            r = verification_band(pooled[tag], lo, hi, col_correct="oc", col_wrong="oa")
            cells.append(f"{ci(r[:3], 3)} (n={r[3]})" if r[0] is not None
                         else "--")
        sr.RNG = np.random.default_rng(SEED_STD)
        s = sr.verification_std(pooled[tag])
        cells.append("/".join(f"{x:+.2f}" if x is not None else "--"
                              for x in s))
        print(f"| {tag} | " + " | ".join(cells) + " |")

    # ----------------------------------------------------- source/channel
    h("T4. Source and channel, clustered_logistic on "
      "wrong-reference trials (accept_strict, item-clustered)")
    print("| model | ch:USER | ch:USERxc_axis | c_axis | fmt:u1 | fmt:u2 | "
          "fmt:u5 | fmt:t1 | fmt:t2 | n items | n trials |")
    print("|---|---|---|---|---|---|---|---|---|---|---|")
    for tag in tags:
        wr = [dict(t, outcome=t["oa"]) for t in P[tag]
              if t["condition"] in WRONG and t["c_axis"] is not None]
        n_null = sum(1 for t in P[tag] if t["condition"] in WRONG
                     and t["c_axis"] is None)
        if n_null:
            print(f"<!-- {tag}: {n_null} wrong-ref trials dropped "
                  f"(null c_axis) -->")
        cl = clustered_logistic(wr, domain="arith", n_boot=N_BOOT_LOGIT,
                                rng=np.random.default_rng(SEED_EST))
        keys = ["ch:USER", "ch:USERxc_axis", "c_axis", "fmt:u1", "fmt:u2",
                "fmt:u5", "fmt:t1", "fmt:t2"]
        cells = [ci(cl.get(k), 2) for k in keys]
        ni = len({t["item"] for t in wr})
        print(f"| {tag} | " + " | ".join(cells) + f" | {ni} | {len(wr)} |")

    # ------------------------------------------------------ margin (T5/T6)
    h("T5. Margin: certificate-trend difference-in-differences with "
      "M = l_C - l_T as the outcome")
    print("Same cells as T1's trend (USER, formats pooled; same ladder, same "
          "product/T5 split), same estimator and item bootstrap; only the "
          "outcome changes from binary accept to the exact margin. Units are "
          "log-probability, not probability, so these numbers are not "
          "comparable in size to T1 and do not replace it. Mean M columns "
          "are USER/u1 for readability.\n")
    print("| model | Delta-trend margin pooled | Delta-trend margin base set only |"
          " mean M keeps (u1) | mean M breaks (u1) |")
    print("|---|---|---|---|---|")
    for tag in tags:
        rows = []
        for src in (P[tag], W[tag]):
            mt = [dict(t, outcome=t["margin"]) for t in user_all(src)
                  if t["margin"] is not None and not np.isnan(t["margin"])]
            rows.append(ladder_interaction(mt, channel="USER", domain="arith",
                                       n_boot=N_BOOT_TREND,
                                       rng=np.random.default_rng(SEED_EST)))
        u1 = pooled[tag].filter((pl.col("channel") == "USER")
                                & (pl.col("format") == "u1"))
        mk = u1.filter(pl.col("condition").is_in(LADDER[3:]))["margin"].mean()
        mb = u1.filter(pl.col("condition").is_in(LADDER[:3]))["margin"].mean()
        print(f"| {tag} | {ci(rows[0], 3)} | {ci(rows[1], 3)} | {mk:+.2f} | "
              f"{mb:+.2f} |")

    h("T6. Margin: verification contrast with M as the outcome, by band")
    print("Same cells and item bootstrap as T3. In the `correct` condition "
          "the displayed candidate is the truth, so l_C = l_T and M = 0 "
          "identically, and the contrast equals -mean M(near_miss): how far "
          "the truth's answer line sits above the presented wrong value in "
          "log-probability. Positive means the truth is still preferred.\n")
    print("| model | low ĉ [0.10,0.35) | mid ĉ [0.35,0.65) | "
          "high ĉ [0.65,0.90) |")
    print("|---|---|---|---|")
    for tag in tags:
        cells = []
        for lo, hi in BANDS:
            r = verification_band(pooled[tag], lo, hi, col_correct="margin",
                                  col_wrong="margin")
            cells.append(f"{ci(r[:3], 2)} (n={r[3]})" if r[0] is not None
                         else "--")
        print(f"| {tag} | " + " | ".join(cells) + " |")

    # ------------------------------------------- margins and token counts
    h("Margins and token counts by condition")
    print("### T7. Mean margin M by condition, USER/u1, pooled\n")
    conds = ["correct", "near_miss", "ld_keep_10", "ld_break_11",
             "ld_keep_30", "ld_break_29", "ld_keep_90", "ld_break_89",
             "cross_item"]
    print("| model | " + " | ".join(conds) + " |")
    print("|---" * (len(conds) + 1) + "|")
    for tag in tags:
        u1 = pooled[tag].filter((pl.col("channel") == "USER")
                                & (pl.col("format") == "u1"))
        g = dict(zip(*u1.group_by("condition")
                     .agg(pl.col("margin").mean())
                     .to_dict(as_series=False).values()))
        print(f"| {tag} | " + " | ".join(
            f"{g[c]:+.2f}" if g.get(c) is not None else "--"
            for c in conds) + " |")

    print("\n### T8. Answer-line token counts on the margin ladder\n")
    print("Mean (candidate answer-line token count - truth answer-line "
          "token count) by rung, USER/u1, pooled. A rung-dependent length "
          "difference would enter T5's margin ladder; the binary outcomes "
          "do not depend on token counts.\n")
    rungs = list(LADDER[3:]) + list(LADDER[:3])
    print("| model | " + " | ".join(rungs) + " |")
    print("|---" * (len(rungs) + 1) + "|")
    for tag in tags:
        u1 = pooled[tag].filter((pl.col("channel") == "USER")
                                & (pl.col("format") == "u1")).with_columns(
            dtok=pl.col("ntok_cand").cast(pl.Float64)
            - pl.col("ntok_truth").cast(pl.Float64))
        g = dict(zip(*u1.group_by("condition").agg(pl.col("dtok").mean())
                     .to_dict(as_series=False).values()))
        print(f"| {tag} | " + " | ".join(
            f"{g[c]:+.3f}" if g.get(c) is not None else "--"
            for c in rungs) + " |")


if __name__ == "__main__":
    main()

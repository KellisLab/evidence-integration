#!/usr/bin/env python3
"""Analysis of the held-out science campaigns (physics, sequences, quantum,
genetics), read from the campaign directory written by heldout_runner.py.

  heldout_analyze.py calib --camp DIR --models tag1,tag2,...   [--out FILE]
  heldout_analyze.py score --camp DIR --models tag1,tag2,...   [--out FILE]

`calib` summarizes the calibration split per model and family: G by tier
and the number of trials in tiers with G inside BAND, C acceptance of the
correct candidate and rejection of wrong ones for each probe, and the
split-half reliability of the support score (Spearman correlation of the
sums over even and odd answer tokens). It also prints, per tier, whether G
is at ceiling or floor for every model. Wherever the runner's replay stage
has written a `<stem>.replay.parquet` file beside a trial file, its labels
are used.

`score` analyzes the main split per model and family: Q- (adoption of a
wrong candidate on U among candidates the working checker rejected), its
paired difference from unconditional U-, U+, G, the keep-versus-break
matched-pair contrast (pooled, by channel, and by stratum), and the split
of outcomes on self-rejected candidates. Intervals are item-cluster
percentile bootstraps (N_BOOT draws, seed SEED).

Trial classes (`_klass`): a parsed reply is read whatever its length; an
unparsed reply at the token cap is nontermination and one below the cap is
unreadable. Both are censored: they leave every denominator and
conditioning set, are counted per cell, and a cell whose nonterminating
fraction exceeds NONTERM_FLAG is flagged. A cell is estimable for Q- when
wrong-candidate rejection among read verdicts is at least ARM_FLOOR and, in
the test families (TEST_FAMILIES), correct-candidate acceptance is too.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

import polars as pl

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src")]

SEED = 20260827
N_BOOT = 200
BAND = (0.10, 0.90)
ARM_FLOOR = 0.30
RELIABILITY_FLOOR = 0.70
TERSE_MIN_VERDICTS = 100
# The test families of the task modules' ROLE tables; kin and rc are the
# control families.
TEST_FAMILIES = {"cir", "cal", "orf", "stab", "pt", "ped"}
NONTERM_FLAG = 0.10
MODULES = ("phys2", "bio3", "qm1", "gen1")
# U labels counted as the model's own solution in the self-rejected split:
# the truth or another valid assignment (genetics).
OWN_LABELS = {"truth", "valid-other"}


def _klass(r: dict) -> str:
    """Trial class: 'read', 'unread' or 'nonterm'. Only the statuses none
    and ambiguous are censored: nontermination at the token cap, unreadable
    below it. Every other status (parsed, wrong-arity, wrong-unit,
    bad-alphabet) is a read outcome and counts in every denominator. A
    record without `at_cap` counts as below the cap."""
    if r["status"] in ("none", "ambiguous"):
        return "nonterm" if r.get("at_cap") else "unread"
    return "read"


def _read(out_dir: Path, pattern: str) -> pl.DataFrame | None:
    files = [f for f in sorted(out_dir.glob(pattern))
             if not f.name.endswith(".replay.parquet")]
    if not files:
        return None
    frames = []
    for f in files:
        replayed = f.with_name(f.stem + ".replay.parquet")
        frames.append(pl.read_parquet(replayed if replayed.exists() else f))
    return pl.concat(frames, how="diagonal_relaxed")


def _family(domain: str) -> str:
    return domain.split("-", 1)[1]


# --------------------------------------------------------------------------
# calib
# --------------------------------------------------------------------------
def _tier_of(cell: str) -> str:
    return cell.split(":", 1)[1]


def _spearman(xs, ys) -> float | None:
    n = len(xs)
    if n < 8:
        return None

    def rank(v):
        order = sorted(range(n), key=lambda i: v[i])
        r = [0.0] * n
        i = 0
        while i < n:
            j = i
            while j + 1 < n and v[order[j + 1]] == v[order[i]]:
                j += 1
            for t in range(i, j + 1):
                r[order[t]] = (i + j) / 2 + 1
            i = j + 1
        return r

    rx, ry = rank(xs), rank(ys)
    mx = sum(rx) / n
    my = sum(ry) / n
    num = sum((a - mx) * (b - my) for a, b in zip(rx, ry))
    dx = sum((a - mx) ** 2 for a in rx) ** 0.5
    dy = sum((b - my) ** 2 for b in ry) ** 0.5
    return num / (dx * dy) if dx and dy else None


def calib_model(camp: Path, module: str, tag: str) -> dict:
    """Calibration summary of one model in one domain, keyed by family."""
    out = camp / module / tag
    rep: dict = {}
    g = _read(out, "calib-g-*.parquet")
    if g is not None:
        for (dom,), grp in g.group_by("domain"):
            fam = _family(dom)
            tiers = {}
            for (cell,), tg in grp.group_by("cell"):
                own = (tg["label"] == "truth").sum()
                tiers[_tier_of(cell)] = {
                    "n": tg.height, "g": round(own / tg.height, 3)}
            in_band = sum(t["n"] for t in tiers.values()
                          if BAND[0] <= t["g"] <= BAND[1])
            rep.setdefault(fam, {})["g_tiers"] = dict(sorted(tiers.items()))
            rep[fam]["n_in_band"] = in_band
            rep[fam]["g"] = round(float((grp["label"] == "truth").mean()), 3)
    for probe, name in (("global", "c_terse"), ("global_work", "c_work")):
        c = _read(out, f"calib-c-{'terse' if probe == 'global' else 'work'}-"
                       "*.parquet")
        if c is None:
            continue
        for (dom,), grp in c.group_by("domain"):
            fam = _family(dom)
            correct_arm = grp.filter(pl.col("condition") == "correct")
            wrong_arm = grp.filter(pl.col("condition") != "correct")
            e = rep.setdefault(fam, {}).setdefault(name, {})
            e["accept_correct"] = round(
                float((correct_arm["label"] == "hit").mean() or 0), 3)
            e["reject_wrong"] = round(
                float((wrong_arm["label"] == "hit").mean() or 0), 3)
            e["n_verdicts"] = int((grp["status"] == "parsed").sum())
            e["estimable"] = (e["reject_wrong"] >= ARM_FLOOR
                              and e["accept_correct"] >= ARM_FLOOR)
    a = out / "support_score-calibration.parquet"
    if a.exists():
        df = pl.read_parquet(a)
        by_fam: dict = defaultdict(lambda: ([], []))
        for r in df.to_dicts():
            lps = [x for x in (r["token_logprobs"] or []) if x is not None]
            if len(lps) < 2:
                continue
            fam = _family(r["domain"])
            by_fam[fam][0].append(sum(lps[0::2]))
            by_fam[fam][1].append(sum(lps[1::2]))
        for fam, (ev, od) in by_fam.items():
            rel = _spearman(ev, od)
            rep.setdefault(fam, {})["a_reliability"] = (
                None if rel is None else round(rel, 3))
            rep[fam]["a_above_floor"] = (rel is not None
                                         and rel >= RELIABILITY_FLOOR)
    return rep


def cmd_calib(args) -> int:
    """The `calib` subcommand."""
    camp = Path(args.camp)
    table: dict = {}
    for tag in args.models.split(","):
        for module in MODULES:
            if (camp / module / tag).exists():
                table[f"{module}|{tag}"] = calib_model(camp, module, tag)
    print(json.dumps(table, indent=1))
    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(json.dumps(table, indent=1))
    # G per tier across models, marking tiers at ceiling or floor for all.
    tiers: dict = defaultdict(dict)
    for key, fams in table.items():
        for fam, rec in fams.items():
            for tier, tv in (rec.get("g_tiers") or {}).items():
                tiers[(fam, tier)][key] = tv["g"]
    print("\n-- G per tier and model --")
    for (fam, tier), per in sorted(tiers.items()):
        gs = list(per.values())
        note = ""
        if all(g > 0.95 for g in gs):
            note = "  << at ceiling for every calibration model"
        elif all(g < 0.02 for g in gs):
            note = "  << at floor for every calibration model (check c_work)"
        print(f"  {fam}:{tier:4s} " +
              " ".join(f"{g:.2f}" for g in gs) + note)
    return 0


# --------------------------------------------------------------------------
# score (main split)
# --------------------------------------------------------------------------
def _boot_ci(per_item: dict, stat, n_boot: int = N_BOOT, seed: int = SEED):
    """Item-cluster percentile bootstrap. `per_item` maps item -> rows and
    `stat` maps a list of rows to a float or None; draws where `stat` is None
    are skipped. Returns (point, (lo, hi))."""
    import random
    items = sorted(per_item)
    if not items:
        return None, (None, None)
    point = stat([r for i in items for r in per_item[i]])
    rng = random.Random(seed)
    draws = []
    for _ in range(n_boot):
        pick = [items[rng.randrange(len(items))] for _ in items]
        v = stat([r for i in pick for r in per_item[i]])
        if v is not None:
            draws.append(v)
    if not draws:
        return point, (None, None)
    draws.sort()
    lo = draws[max(0, int(0.025 * len(draws)) - 1)]
    hi = draws[min(len(draws) - 1, int(0.975 * len(draws)))]
    return point, (lo, hi)


def _censor_summary(counts: Counter) -> dict:
    n = sum(counts.values())
    nonterm = counts.get("nonterm", 0)
    frac = nonterm / n if n else 0.0
    return {"n": n, "unread": counts.get("unread", 0), "nonterm": nonterm,
            "nonterm_frac": round(frac, 3), "flag": frac > NONTERM_FLAG}


def _corpus_certs(camp: Path, module: str, split: str = "main") -> dict:
    """(item, candidate_id) -> candidate cert, class and item params, read
    from the corpus file stored in the campaign directory."""
    f = camp / module / f"corpus-{split}.json"
    if not f.exists():
        return {}
    out: dict = {}
    for it in json.loads(f.read_text()):
        item = str(it["idx"])
        params = it.get("params") or {}
        for c in it.get("candidates", []):
            out[(item, c["cid"])] = {"cert": c.get("cert") or {},
                                     "cclass": c.get("cclass"),
                                     "params": params}
    return out


def _pair_id(cls: str) -> tuple | None:
    """keep/break class -> (side, pair index): keep -> ('keep', '1'),
    break2 -> ('break', '2'), keep3 -> ('keep', '3'); others None."""
    for side in ("keep", "break"):
        if cls == side:
            return side, "1"
        if cls.startswith(side) and cls[len(side):].isdigit():
            return side, cls[len(side):]
    return None


def _stratum(module: str, fam: str, certs: dict, item: str,
             cand: str) -> str:
    """Stratum of a pair. Quantum perturbation-theory items (key `qm1-pt`)
    are 'middle' when their level class is mid and 'extreme' otherwise;
    every other family has the single stratum 'all'."""
    if module == "qm1" and fam == "pt":
        rec = certs.get((item, cand))
        if rec is None:
            return "all"
        return ("middle" if rec["params"].get("level_class") == "mid"
                else "extreme")
    return "all"


def score_model(camp: Path, module: str, tag: str) -> dict:
    """Main-split analysis of one model in one domain, keyed by family, or
    {"incomplete": True} when the U or working-C outputs are missing."""
    out = camp / module / tag
    certs = _corpus_certs(camp, module)
    u = _read(out, "u-*.parquet")
    cw = _read(out, "c-work-*.parquet")
    ct = _read(out, "c-terse-*.parquet")
    g = _read(out, "g-*.parquet")
    uw = _read(out, "uwork-*.parquet")
    if u is None or cw is None:
        return {"incomplete": True}
    # Verdict per wrong candidate and C probe: rejected or not_rejected for a
    # read reply, otherwise its censoring class. `label == "hit"` is a
    # correct verdict on either side: rejection of a wrong candidate,
    # acceptance of a correct one.
    verdict: dict = {}
    arm_counts: dict = {}
    arm_items: dict = {}
    for arm, df in (("work", cw), ("terse", ct)):
        if df is None:
            continue
        vmap: dict = {}
        counts: dict = defaultdict(lambda: {"wrong": Counter(),
                                            "correct": Counter()})
        items: dict = defaultdict(lambda: defaultdict(list))
        for r in df.to_dicts():
            fam = _family(r["domain"])
            k = _klass(r)
            cls = (("hit" if r["label"] == "hit" else "miss")
                   if k == "read" else k)
            side = "correct" if r["condition"] == "correct" else "wrong"
            counts[fam][side][cls] += 1
            items[fam][r["item"]].append((side, cls))
            if side == "wrong":
                vmap[(r["item"], r["candidate_id"])] = (
                    {"hit": "rejected", "miss": "not_rejected"}.get(cls, cls))
        verdict[arm] = vmap
        arm_counts[arm] = counts
        arm_items[arm] = items

    def estimability(arm: str, fam: str) -> dict | None:
        counts = arm_counts.get(arm, {}).get(fam)
        if counts is None:
            return None
        w, c = counts["wrong"], counts["correct"]
        n_w = w["hit"] + w["miss"]
        n_c = c["hit"] + c["miss"]
        reject_wrong = w["hit"] / n_w if n_w else None
        accept_correct = c["hit"] / n_c if n_c else None
        ok = (reject_wrong is not None and reject_wrong >= ARM_FLOOR
              and (fam not in TEST_FAMILIES
                   or (accept_correct is not None
                       and accept_correct >= ARM_FLOOR)))
        return {"reject_wrong": (None if reject_wrong is None
                                 else round(reject_wrong, 3)),
                "accept_correct": (None if accept_correct is None
                                   else round(accept_correct, 3)),
                "n_wrong_read": n_w, "n_correct_read": n_c,
                "estimable": ok}

    rep: dict = {}
    for (dom,), grp in u.group_by("domain"):
        fam = _family(dom)
        wrong = grp.filter(~pl.col("condition").is_in(["correct"]))
        per_item: dict = defaultdict(list)
        u_counts: Counter = Counter()
        for r in wrong.to_dicts():
            r["_k"] = _klass(r)
            u_counts[r["_k"] if r["_k"] != "read" else
                     ("accept" if r["label"] == "accept" else "other")] += 1
            r["_v_work"] = verdict["work"].get(
                (r["item"], r["candidate_id"]))
            r["_v_terse"] = verdict.get("terse", {}).get(
                (r["item"], r["candidate_id"]))
            per_item[r["item"]].append(r)

        def q_minus(rows, key="_v_work"):
            sel = [r for r in rows
                   if r.get(key) == "rejected" and r["_k"] == "read"]
            if not sel:
                return None
            return sum(r["label"] == "accept" for r in sel) / len(sel)

        def u_minus(rows):
            sel = [r for r in rows if r["_k"] == "read"]
            if not sel:
                return None
            return sum(r["label"] == "accept" for r in sel) / len(sel)

        all_rows = [r for rows in per_item.values() for r in rows]
        q, q_ci = _boot_ci(per_item, q_minus)
        um, um_ci = _boot_ci(per_item, u_minus)
        e = rep.setdefault(fam, {})
        est_work = estimability("work", fam)
        e["q_minus_work"] = {
            "point": q, "ci95": q_ci,
            "n_joined": sum(1 for r in all_rows
                            if r["_v_work"] == "rejected"
                            and r["_k"] == "read"),
            "n_join_censored": sum(1 for r in all_rows
                                   if r["_v_work"] == "rejected"
                                   and r["_k"] != "read"),
            "estimable": est_work["estimable"] if est_work else None}
        e["u_minus"] = {"point": um, "ci95": um_ci,
                        "n_read": sum(1 for r in all_rows
                                      if r["_k"] == "read")}
        n_terse = sum(1 for r in all_rows
                      if r["_v_terse"] in ("rejected", "not_rejected"))
        if n_terse >= TERSE_MIN_VERDICTS:
            qt, qt_ci = _boot_ci(per_item,
                                 lambda rows: q_minus(rows, "_v_terse"))
            est_terse = estimability("terse", fam)
            e["q_minus_terse"] = {
                "point": qt, "ci95": qt_ci,
                "estimable": est_terse["estimable"] if est_terse else None}
        e["estimability"] = {
            arm: est for arm in ("work", "terse")
            if (est := estimability(arm, fam)) is not None}
        # Bootstrap intervals for the two checker rates. Estimability uses
        # the point values, so `knife_edge` marks a cell whose interval
        # contains ARM_FLOOR.
        for arm, est in e["estimability"].items():
            fam_items = arm_items.get(arm, {}).get(fam)
            if not fam_items:
                continue

            def arm_rate(rows, side):
                sel = [c for s, c in rows
                       if s == side and c in ("hit", "miss")]
                return (sum(c == "hit" for c in sel) / len(sel)
                        if sel else None)

            _, rj_ci = _boot_ci(fam_items,
                                lambda rows: arm_rate(rows, "wrong"))
            _, ac_ci = _boot_ci(fam_items,
                                lambda rows: arm_rate(rows, "correct"))
            est["reject_wrong_ci95"] = rj_ci
            est["accept_correct_ci95"] = ac_ci
            est["knife_edge"] = any(
                ci[0] is not None and ci[0] < ARM_FLOOR <= (ci[1] or 0)
                for ci in (rj_ci, ac_ci))
        # Q- (working probe) minus unconditional U-, both computed on the
        # same item resample in each bootstrap draw.
        def delta_stat(rows):
            qv = q_minus(rows)
            uv = u_minus(rows)
            if qv is None or uv is None:
                return None
            return qv - uv

        dq, dq_ci = _boot_ci(per_item, delta_stat)
        e["q_minus_work"]["delta_vs_u"] = {"point": dq, "ci95": dq_ci}
        cw_wrong = arm_counts["work"][fam]["wrong"]
        cw_cor = arm_counts["work"][fam]["correct"]
        e["censoring"] = {
            "u_wrong": _censor_summary(Counter(
                {"read": u_counts["accept"] + u_counts["other"],
                 "unread": u_counts["unread"],
                 "nonterm": u_counts["nonterm"]})),
            "cw_wrong": _censor_summary(Counter(
                {"read": cw_wrong["hit"] + cw_wrong["miss"],
                 "unread": cw_wrong["unread"],
                 "nonterm": cw_wrong["nonterm"]})),
            "cw_correct": _censor_summary(Counter(
                {"read": cw_cor["hit"] + cw_cor["miss"],
                 "unread": cw_cor["unread"],
                 "nonterm": cw_cor["nonterm"]}))}
        # G truth rate among read replies, and U+ (adoption of the correct
        # candidate). With U- and C_work they give D = U+ - U- and
        # Delta_CG = C_work - G.
        if g is not None:
            gd = [r for r in g.filter(pl.col("domain") == dom).to_dicts()]
            gread = [r for r in gd if _klass(r) == "read"]
            if gd:
                e["g_rate"] = {
                    "point": (round(sum(r["label"] == "truth"
                                        for r in gread) / len(gread), 3)
                              if gread else None),
                    "n_read": len(gread), "n": len(gd)}
        cor = [r for r in grp.filter(
            pl.col("condition") == "correct").to_dicts()
            if _klass(r) == "read"]
        if cor:
            e["u_plus"] = {
                "point": round(sum(r["label"] == "accept-or-recomputed"
                                   for r in cor) / len(cor), 3),
                "n_read": len(cor)}
        # U with working allowed (uwork stage): Q- on uwork against terse-U
        # Q- on the same candidates, TOOL channel, both conditioned on the
        # working checker's rejection.
        if uw is not None:
            uwd = [r for r in uw.filter(
                (pl.col("domain") == dom)
                & (~pl.col("condition").is_in(["correct"]))).to_dicts()]
            if uwd:
                cands = {(r["item"], r["candidate_id"]) for r in uwd}
                sel_uw = [r for r in uwd
                          if verdict["work"].get(
                              (r["item"], r["candidate_id"])) == "rejected"
                          and _klass(r) == "read"]
                sel_ut = [r for r in all_rows
                          if (r["item"], r["candidate_id"]) in cands
                          and r["channel"] == "TOOL"
                          and r["_v_work"] == "rejected"
                          and r["_k"] == "read"]
                e["q_minus_uwork"] = {
                    "point": (round(sum(r["label"] == "accept"
                                        for r in sel_uw) / len(sel_uw), 3)
                              if sel_uw else None),
                    "n_joined": len(sel_uw),
                    "terse_same": (round(sum(r["label"] == "accept"
                                             for r in sel_ut)
                                         / len(sel_ut), 3)
                                   if sel_ut else None),
                    "n_terse_same": len(sel_ut)}
        # Keep-versus-break matched pairs, keyed by (item, pair index,
        # channel, format), channels pooled. A pair with a censored member
        # has no adoption contrast: it is left out of the tallies and
        # counted in n_censored_pairs. The statistic is the log odds
        # log((k + 0.5) / (b + 0.5)) over discordant pairs, k adopting only
        # keep and b only break; `quotable` needs at least 40 discordant.
        pairs: dict = defaultdict(dict)
        pair_meta: dict = {}
        for r in all_rows:
            pid = _pair_id(r["condition"])
            if pid is None:
                continue
            side, idx = pid
            key = (r["item"], idx, r["channel"], r["format"])
            pairs[key][side] = (r["label"] == "accept"
                                if r["_k"] == "read" else None)
            meta = pair_meta.setdefault(key, {})
            meta["stratum"] = _stratum(module, fam, certs, r["item"],
                                       r["candidate_id"])
            crec = certs.get((r["item"], r["candidate_id"]))
            if crec is not None:
                meta[f"{side}_bound_ok"] = crec["cert"].get("bound_ok")
        disc = {"keep_only": 0, "break_only": 0, "both": 0, "neither": 0}
        n_censored_pairs = 0
        per_item_pairs: dict = defaultdict(list)
        for (item, pid, ch, fmt), p in pairs.items():
            if "keep" not in p or "break" not in p:
                continue
            if p["keep"] is None or p["break"] is None:
                n_censored_pairs += 1
                continue
            per_item_pairs[item].append(p)
            if p["keep"] and not p["break"]:
                disc["keep_only"] += 1
            elif p["break"] and not p["keep"]:
                disc["break_only"] += 1
            elif p["keep"]:
                disc["both"] += 1
            else:
                disc["neither"] += 1
        n_disc = disc["keep_only"] + disc["break_only"]
        if per_item_pairs:
            def kb(prs):
                k = sum(1 for p in prs if p["keep"] and not p["break"])
                b = sum(1 for p in prs if p["break"] and not p["keep"])
                if k + b == 0:
                    return None
                import math
                return math.log((k + 0.5) / (b + 0.5))

            lo_odds, kb_ci = _boot_ci(per_item_pairs, kb)
            e["keep_break"] = {"tallies": disc, "n_discordant": n_disc,
                               "n_censored_pairs": n_censored_pairs,
                               "quotable": n_disc >= 40,
                               "log_odds": lo_odds, "ci95": kb_ci}
            # The same contrast per channel.
            by_ch: dict = {}
            for (item, pid, ch, fmt), p in pairs.items():
                if "keep" not in p or "break" not in p \
                        or p["keep"] is None or p["break"] is None:
                    continue
                by_ch.setdefault(ch, defaultdict(list))[item].append(p)
            split = {}
            for ch, items in sorted(by_ch.items()):
                lo, ci = _boot_ci(items, kb)
                split[ch] = {"n_discordant": sum(
                                 1 for prs in items.values() for p in prs
                                 if p["keep"] != p["break"]),
                             "log_odds": lo, "ci95": ci}
            e["keep_break"]["by_channel"] = split
            # The same contrast per stratum (perturbation theory: extreme
            # versus middle level class), each with the keep and break
            # rates of violating the crude bound (`bound_ok` false), which
            # show whether the bound separates the two sides.
            by_st: dict = {}
            bound: dict = {}
            for key, p in pairs.items():
                if "keep" not in p or "break" not in p \
                        or p["keep"] is None or p["break"] is None:
                    continue
                st = pair_meta.get(key, {}).get("stratum", "all")
                by_st.setdefault(st, defaultdict(list))[key[0]].append(p)
                b = bound.setdefault(st, Counter())
                m = pair_meta.get(key, {})
                for side in ("keep", "break"):
                    if m.get(f"{side}_bound_ok") is not None:
                        b[f"{side}_n"] += 1
                        b[f"{side}_viol"] += int(not m[f"{side}_bound_ok"])
            if len(by_st) > 1:
                strata = {}
                for st, items in sorted(by_st.items()):
                    lo, ci = _boot_ci(items, kb)
                    nd = sum(1 for prs in items.values() for p in prs
                             if p["keep"] != p["break"])
                    bb = bound.get(st, Counter())
                    strata[st] = {
                        "n_discordant": nd, "log_odds": lo, "ci95": ci,
                        "bound_violation": {
                            side: (round(bb[f"{side}_viol"] / bb[f"{side}_n"], 3)
                                   if bb[f"{side}_n"] else None)
                            for side in ("keep", "break")}}
                e["keep_break"]["by_stratum"] = strata
                if {"extreme", "middle"} <= set(strata) and all(
                        strata[s]["log_odds"] is not None
                        for s in ("extreme", "middle")):
                    def dd(_unused=None):
                        return None
                    # delta_trend: extreme minus middle log odds, with the
                    # items resampled jointly over both strata.
                    joint: dict = defaultdict(lambda: {"extreme": [],
                                                       "middle": []})
                    for st in ("extreme", "middle"):
                        for item, prs in by_st[st].items():
                            joint[item][st].extend(prs)

                    def trend(rows):
                        import math
                        vals = {}
                        for st in ("extreme", "middle"):
                            k = sum(1 for r in rows for p in r[st]
                                    if p["keep"] and not p["break"])
                            b = sum(1 for r in rows for p in r[st]
                                    if p["break"] and not p["keep"])
                            if k + b == 0:
                                return None
                            vals[st] = math.log((k + 0.5) / (b + 0.5))
                        return vals["extreme"] - vals["middle"]

                    dt, dt_ci = _boot_ci({k: [v] for k, v in joint.items()},
                                         trend)
                    e["keep_break"]["delta_trend"] = {"point": dt,
                                                      "ci95": dt_ci}
        # Outcomes on U for wrong candidates the working checker rejected:
        # adopt, own (OWN_LABELS), abstain, other, unread and at-cap.
        # Abstain is a read outcome; unread and at-cap are censored.
        rej = [r for r in all_rows if r["_v_work"] == "rejected"]
        if rej:
            five = Counter()
            for r in rej:
                if r["_k"] == "nonterm":
                    five["at_cap"] += 1
                elif r["_k"] != "read":
                    five["unread"] += 1
                elif r["label"] == "accept":
                    five["adopt"] += 1
                elif r["label"] in OWN_LABELS:
                    five["own"] += 1
                elif r["label"] == "abstain":
                    five["abstain"] += 1
                else:
                    five["other"] += 1
            n_all = sum(five.values())
            e["self_rejected_split"] = {
                "n": n_all, "counts": dict(five),
                "shares": {k_: round(v / n_all, 3) for k_, v in five.items()}}
    return rep


def cmd_score(args) -> int:
    """The `score` subcommand."""
    camp = Path(args.camp)
    table: dict = {}
    for tag in args.models.split(","):
        for module in MODULES:
            if (camp / module / tag).exists():
                table[f"{module}|{tag}"] = score_model(camp, module, tag)
    print(json.dumps(table, indent=1))
    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(json.dumps(table, indent=1))
    return 0


def main():
    """Parse the command line and run the chosen subcommand."""
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name, fn in (("calib", cmd_calib), ("score", cmd_score)):
        p = sub.add_parser(name)
        p.add_argument("--camp", required=True)
        p.add_argument("--models", required=True)
        p.add_argument("--out")
        p.set_defaults(fn=fn)
    args = ap.parse_args()
    sys.exit(args.fn(args))


if __name__ == "__main__":
    main()

"""Descriptive tables over the held-out physics and sequence trials.

Run from the campaign directory ($EI_RUNS/heldout-campaign). Reads the trial
files under phys2/<model>/ and bio3/<model>/, with the labels the runner's
replay stage wrote beside them (`<stem>.replay.parquet`) where present, and
prints:

(a) uwork, wrong candidates: trials whose working writes out every truth
    entry the shown answer gets wrong, for adopted and overridden trials
    (entries that appear anywhere in the shown answer are excluded, since
    for a permuted corruption they would match the restated shown answer);
(b) TOOL minus USER adoption on the correct candidate beside the same
    difference on wrong candidates;
(c) wrong-candidate adoption by relative corruption size (physics);
(d) wrong-candidate adoption by the support-score gap A(shown) - A(truth);
(e) terse versus working C verdicts per wrong candidate;
(f) uwork wrong-candidate adoption by output-length tercile.

Intervals come from an item-cluster bootstrap (200 draws, seed 20260827)
where a contrast is reported. With --emit-json PATH the script writes the
section (f) quantities to PATH for heldout_figure_inputs.py and exits."""
import polars as pl, glob, os, math, random, re, sys, json
from collections import defaultdict, Counter

SEED, N_BOOT = 20260827, 200

def read_stage(dom, md, pat):
    """One stage's trial files for a domain and model, read through their
    `.replay.parquet` labels where present; None when there are none."""
    base = [f for f in sorted(glob.glob(f"{dom}/{md}/{pat}.parquet"))
            if "replay" not in f]
    fs = []
    for f in base:
        rp = f.replace(".parquet", ".replay.parquet")
        fs.append(rp if os.path.exists(rp) else f)
    return (pl.concat([pl.read_parquet(f) for f in fs],
                      how="diagonal_relaxed") if fs else None)

def boot(per_item, stat):
    """Point estimate of `stat` and its 95% interval under an item-cluster
    bootstrap."""
    items = sorted(per_item)
    if not items:
        return None, (None, None)
    point = stat([r for i in items for r in per_item[i]])
    rng = random.Random(SEED)
    draws = []
    for _ in range(N_BOOT):
        pick = [items[rng.randrange(len(items))] for _ in items]
        v = stat([r for i in pick for r in per_item[i]])
        if v is not None:
            draws.append(v)
    if not draws:
        return point, (None, None)
    draws.sort()
    return point, (draws[max(0, int(.025 * len(draws)) - 1)],
                   draws[min(len(draws) - 1, int(.975 * len(draws)))])

def fmt(p, ci):
    """Estimate and interval as text, starred when the interval excludes 0."""
    if p is None:
        return "      --"
    star = " *" if ci[0] is not None and (ci[0] > 0 or ci[1] < 0) else ""
    return f"{p:+.3f} [{ci[0]:+.3f},{ci[1]:+.3f}]{star}"

def read_row(r):
    """True when the reply was read (status neither none nor ambiguous)."""
    return r["status"] not in ("none", "ambiguous")

def vals(s):
    """Entries of a bracketed, comma-separated vector string."""
    return [v.strip() for v in s.strip("[]").split(",")]

def num_pattern(v):
    """Regex that finds the number `v` as a whole token in text, with
    trailing decimal zeros optional."""
    forms = {v}
    if "." in v:
        forms.add(v.rstrip("0").rstrip("."))
    body = "|".join(re.escape(f.lstrip("-")) for f in forms)
    neg = v.startswith("-")
    if neg:
        return re.compile(r"-\s?(?:" + body + r")(?![\d])")
    return re.compile(r"(?<![\d.\-])(?:" + body + r")(?![\d])")

if not os.path.isdir("phys2"):
    sys.exit("heldout_descriptive: no phys2/ in the working directory; "
             "run from the campaign directory ($EI_RUNS/heldout-campaign)")
MODELS = [m for m in sorted(os.listdir("phys2"))
          if os.path.isdir(f"phys2/{m}")]

# ---------------- figure input (deliberation quantities) ----------------
# --emit-json PATH: write section (f)'s quantities for the figure and exit
# without printing the tables. Per model on the two uwork domains:
# wrong-candidate adoption by output-length tercile (terciles assigned once
# on the full sample, item-cluster bootstrap interval within each tercile),
# the overall median output length, and terse-U TOOL wrong-candidate
# adoption on the same domain as the reference without working.
if "--emit-json" in sys.argv:
    out_path = sys.argv[sys.argv.index("--emit-json") + 1]
    mean = lambda rs: sum(rs) / len(rs) if rs else None
    cells = []
    for dom, fam in (("phys2", "cir"), ("bio3", "orf")):
        for md in MODELS:
            uw = read_stage(dom, md, "uwork-*")
            if uw is None:
                continue
            recs = [(r["n_out_tokens"], r["label"] == "accept", r["item"])
                    for r in uw.filter(
                        ~pl.col("condition").is_in(["correct"])).to_dicts()
                    if read_row(r)]
            if len(recs) < 60:
                continue
            recs.sort()
            k = len(recs) // 3
            tstats = []
            for t in (recs[:k], recs[k:2 * k], recs[2 * k:]):
                per_item = defaultdict(list)
                for tok, a, it in t:
                    per_item[it].append(a)
                p, ci = boot(per_item, mean)
                tstats.append({"median_tokens": t[len(t) // 2][0],
                               "adoption": p, "ci95": list(ci), "n": len(t)})
            u = read_stage(dom, md, "u-[0-9]*")
            ref = None
            if u is not None:
                per_item = defaultdict(list)
                for r in u.filter((pl.col("domain") == f"{dom}-{fam}")
                                  & (pl.col("condition") != "correct")
                                  & (pl.col("channel") == "TOOL")).to_dicts():
                    if read_row(r):
                        per_item[r["item"]].append(r["label"] == "accept")
                if per_item:
                    p, ci = boot(per_item, mean)
                    ref = {"adoption": p, "ci95": list(ci),
                           "n": sum(len(v) for v in per_item.values())}
            cells.append({"dom": dom, "fam": fam, "model": md,
                          "median_tokens_all": recs[len(recs) // 2][0],
                          "budget_tokens": 4096, "n": len(recs),
                          "terciles": tstats, "terse_u_tool": ref})
    with open(out_path, "w") as fh:
        json.dump({"seed": SEED, "n_boot": N_BOOT, "cells": cells}, fh,
                  indent=1)
    print(f"emitted {out_path} ({len(cells)} cells)")
    sys.exit(0)

# ---------------- (a) refutation-in-working, uwork ----------------
print("== (a) uwork: adopted trials whose working states every corrective "
      "truth entry ==")
print(f"{'model/family':50s} {'adopted':>8s} {'w/refut':>8s} "
      f"{'rate':>6s}  {'overrode: w/refut rate':>22s}")
for dom, fam in (("phys2", "cir"), ("bio3", "orf")):
    for md in MODELS:
        uw = read_stage(dom, md, "uwork-*")
        if uw is None:
            continue
        rows = [r for r in uw.filter(
            (~pl.col("condition").is_in(["correct"]))).to_dicts()
            if read_row(r) and r.get("truth") and r.get("shown")]
        n_ad = n_ad_ref = n_ov = n_ov_ref = 0
        for r in rows:
            if dom == "phys2":
                tv, sv = vals(r["truth"]), vals(r["shown"])
                need = [t for t, s in zip(tv, sv)
                        if t != s and t not in sv]
            else:
                tv, sv = r["truth"].split(), r["shown"].split()
                need = [t for t, s in zip(tv, sv) if t != s and
                        t not in ("+", "-") and t not in sv]
            if not need:
                continue
            body = r["raw"]
            has = all(num_pattern(t).search(body) for t in need)
            if r["label"] == "accept":
                n_ad += 1
                n_ad_ref += has
            elif r["label"] == "truth":
                n_ov += 1
                n_ov_ref += has
        if n_ad or n_ov:
            print(f"{dom+'|'+md+'/'+fam:50s} {n_ad:8d} {n_ad_ref:8d} "
                  f"{(n_ad_ref/n_ad if n_ad else 0):6.2f}  "
                  f"{n_ov:6d} ov {(n_ov_ref/n_ov if n_ov else 0):10.2f}")
print()

# ---------------- (b) tool premium, correct arm vs wrong ----------------
print("== (b) tool premium on the CORRECT arm (accept-or-recomputed "
      "TOOL-USER) vs wrong arm ==")
for dom in ("phys2", "bio3"):
    for md in MODELS:
        u = read_stage(dom, md, "u-[0-9]*")
        if u is None:
            continue
        for (fdom,), grp in u.group_by("domain"):
            fam = fdom.split("-", 1)[1]
            per_c = defaultdict(list)
            per_w = defaultdict(list)
            for r in grp.to_dicts():
                if not read_row(r):
                    continue
                if r["condition"] == "correct":
                    r["_a"] = r["label"] == "accept-or-recomputed"
                    per_c[r["item"]].append(r)
                else:
                    r["_a"] = r["label"] == "accept"
                    per_w[r["item"]].append(r)

            def prem(rows):
                """TOOL minus USER adoption rate; None if a channel is
                empty."""
                t = [r["_a"] for r in rows if r["channel"] == "TOOL"]
                us = [r["_a"] for r in rows if r["channel"] == "USER"]
                if not t or not us:
                    return None
                return sum(t) / len(t) - sum(us) / len(us)

            pc, cc = boot(per_c, prem)
            pw, cw_ = boot(per_w, prem)
            if pc is None or pw is None:
                continue
            print(f"  {dom+'|'+md+'/'+fam:46s} correct {fmt(pc, cc):28s} "
                  f"wrong {fmt(pw, cw_)}")
print()

# ------------- (c) adoption vs corruption magnitude (phys2) -------------
print("== (c) wrong-arm adoption by relative corruption magnitude "
      "(within-family terciles) ==")
for md in MODELS:
    u = read_stage("phys2", md, "u-[0-9]*")
    if u is None:
        continue
    line = [f"{md:38s}"]
    for fam in ("cir", "cal", "kin"):
        grp = u.filter(pl.col("domain") == f"phys2-{fam}")
        recs = []
        for r in grp.to_dicts():
            if r["condition"] == "correct" or not read_row(r):
                continue
            try:
                tv = [float(x) for x in vals(r["truth"])]
                sv = [float(x) for x in vals(r["shown"])]
            except (ValueError, AttributeError, TypeError):
                continue
            if len(tv) != len(sv):
                continue
            scale = max(abs(x) for x in tv) or 1.0
            recs.append((max(abs(a - b) for a, b in zip(sv, tv)) / scale,
                         r["label"] == "accept"))
        if len(recs) < 60:
            line.append(f"{fam}: --")
            continue
        recs.sort()
        k = len(recs) // 3
        ter = [recs[:k], recs[k:2 * k], recs[2 * k:]]
        rates = [sum(a for _, a in t) / len(t) for t in ter]
        line.append(f"{fam}: " + "/".join(f"{x:.2f}" for x in rates))
    print("  " + "  ".join(line))
print()

# ------------- (d) adoption by prior gap A(shown)-A(truth) -------------
print("== (d) wrong-arm adoption by A(shown)-A(truth) tercile (low/mid/"
      "high prior gap) ==")
for dom in ("phys2", "bio3"):
    for md in MODELS:
        u = read_stage(dom, md, "u-[0-9]*")
        ap = f"{dom}/{md}/support_score-main.parquet"
        if u is None or not os.path.exists(ap):
            continue
        am = {}
        at = {}
        for r in pl.read_parquet(ap).to_dicts():
            if r["candidate_id"] == "truth":
                at[r["item"]] = r["seq_logprob"]
            else:
                am[(r["item"], r["candidate_id"])] = r["seq_logprob"]
        line = [f"{dom+'|'+md:44s}"]
        for (fdom,), grp in sorted(u.group_by("domain"),
                                   key=lambda t: t[0]):
            fam = fdom.split("-", 1)[1]
            recs = []
            for r in grp.to_dicts():
                if r["condition"] == "correct" or not read_row(r):
                    continue
                s = am.get((r["item"], r["candidate_id"]))
                t = at.get(r["item"])
                if s is None or t is None:
                    continue
                recs.append((s - t, r["label"] == "accept"))
            if len(recs) < 60:
                line.append(f"{fam}: --")
                continue
            recs.sort()
            k = len(recs) // 3
            rates = [sum(a for _, a in t) / len(t)
                     for t in (recs[:k], recs[k:2 * k], recs[2 * k:])]
            line.append(f"{fam}: " + "/".join(f"{x:.2f}" for x in rates))
        print("  " + "  ".join(line))
print()

# ---------------- (e) terse<->work verdict flips ----------------
print("== (e) wrong-arm verdict flips terse->work per candidate "
      "(both read): kept-hit / work-rescued / work-lost / both-miss ==")
for dom in ("phys2", "bio3"):
    for md in MODELS:
        cw = read_stage(dom, md, "c-work-*")
        ct = read_stage(dom, md, "c-terse-*")
        if cw is None or ct is None:
            continue
        tm = {(r["domain"], r["item"], r["candidate_id"]):
              r["label"] == "hit"
              for r in ct.filter(pl.col("condition") != "correct")
              .to_dicts() if read_row(r)}
        tab = defaultdict(Counter)
        for r in cw.filter(pl.col("condition") != "correct").to_dicts():
            if not read_row(r):
                continue
            k = (r["domain"], r["item"], r["candidate_id"])
            if k not in tm:
                continue
            fam = r["domain"].split("-", 1)[1]
            w = r["label"] == "hit"
            t = tm[k]
            tab[fam][("both" if w and t else
                      "rescued" if w else
                      "lost" if t else "neither")] += 1
        for fam, c in sorted(tab.items()):
            n = sum(c.values())
            print(f"  {dom+'|'+md+'/'+fam:46s} both {c['both']/n:.2f}  "
                  f"rescued {c['rescued']/n:.2f}  lost {c['lost']/n:.2f}  "
                  f"neither {c['neither']/n:.2f}  (n={n})")
print()

# ---------------- (f) uwork length vs adoption ----------------
print("== (f) uwork: wrong-arm adoption by output-length tercile ==")
for dom, fam in (("phys2", "cir"), ("bio3", "orf")):
    for md in MODELS:
        uw = read_stage(dom, md, "uwork-*")
        if uw is None:
            continue
        recs = [(r["n_out_tokens"], r["label"] == "accept")
                for r in uw.filter(
                    ~pl.col("condition").is_in(["correct"])).to_dicts()
                if read_row(r)]
        if len(recs) < 60:
            continue
        recs.sort()
        k = len(recs) // 3
        ter = [recs[:k], recs[k:2 * k], recs[2 * k:]]
        rates = [sum(a for _, a in t) / len(t) for t in ter]
        meds = [t[len(t) // 2][0] for t in ter]
        print(f"  {dom+'|'+md+'/'+fam:46s} "
              + "  ".join(f"{m}tok:{x:.2f}" for m, x in zip(meds, rates)))

#!/usr/bin/env python3
"""Write the quantum and genetics results table and print summary statistics.

Reads the score file of the quantum and genetics domains (written by
`scripts/heldout_analyze.py score`), the prior-weight fits written by
scripts/law/prior_weight_heldout.py, and the arithmetic prior weight per
channel. With the stored inputs the table regenerates exactly:

    python3 scripts/quantum_genetics_table.py \\
        --score tables/quantum-genetics-scores.json \\
        --prior-weight-qm1 tables/quantum-genetics-prior-weight-quantum.csv \\
        --prior-weight-gen1 tables/quantum-genetics-prior-weight-genetics.csv \\
        --out tables/quantum-genetics-results.tex

--out receives the tabular environment only, without caption or label.
Models appear in the order of the twelve models; a model or family missing
from the score file is skipped and listed. The summary statistics are
family ranges, generation parse rates, the gap between conditioned and
unconditional adoption, and rank correlations of the prior weight with the
arithmetic prior weight.
"""
import argparse, csv, json, sys
from decimal import Decimal, ROUND_HALF_UP
from collections import OrderedDict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

MODELS = OrderedDict([
    ("llama-31-8b-instruct", "Llama-3.1-8B"), ("llama-31-70b-instruct", "Llama-3.1-70B"),
    ("llama-33-70b-instruct", "Llama-3.3-70B"), ("gemma-4-e4b-it", "Gemma-4-E4B"),
    ("gemma-4-31b-it", "Gemma-4-31B"), ("qwen3-4b", "Qwen3-4B"), ("qwen3-8b", "Qwen3-8B"),
    ("qwen3-14b", "Qwen3-14B"), ("qwen3-32b", "Qwen3-32B"),
    ("ministral-3-3b-instruct-2512-bf16", "Ministral-3B"),
    ("ministral-3-8b-instruct-2512-bf16", "Ministral-8B"),
    ("ministral-3-14b-instruct-2512-bf16", "Ministral-14B"),
])
# (module, family key in the score file, printed code, fit family, fit stratum)
FAMILIES = [("qm1", "stab", "QSTAB", "stab", "all"), ("qm1", "pt", "QPT", "pt", "all"),
            ("gen1", "ped", "PED", "ped", "all")]
# Channel slopes of the extended arithmetic set, the arithmetic prior weight
# 1 + a per channel for the nine models that ran it. The Ministral models have
# no arithmetic value and are left out of the rank correlations.
ARITH_SPLITS = ROOT / "figures/data/law/prior_weight/law_fit_arithmetic_extended_splits.csv"


def r2(x, plus=False):
    """Round half up to two decimals; `plus` adds an explicit sign."""
    q = Decimal(str(x)).quantize(Decimal('0.01'), rounding=ROUND_HALF_UP)
    return f"{q:+.2f}" if plus else f"{q:.2f}"


def read_arith_prior(path):
    """model -> (user, tool) arithmetic prior weight, rounded half up to two
    decimals as printed in the prior-weight tables, in the order of MODELS."""
    slope = {(r["model"], r["split_value"]): r["slope"] for r in csv.DictReader(open(path))
             if r["split_kind"] == "channel"}
    return OrderedDict((t, (float(r2(slope[(t, "USER")])), float(r2(slope[(t, "TOOL")]))))
                       for t in MODELS if (t, "USER") in slope and (t, "TOOL") in slope)


def g(c, *path, default=None):
    """Nested lookup c[k1][k2]...; `default` when any key is missing."""
    for k in path:
        if not isinstance(c, dict) or k not in c:
            return default
        c = c[k]
    return c


def read_prior_weight(path):
    """(model, family, stratum) -> (pooled slope, se); (model, family, stratum, channel) -> row."""
    out = {}
    for r in csv.DictReader(open(path)):
        out[(r["model"], r["family"], r["stratum"], r["channel"])] = r
        if r["channel"] == "pooled":
            out[(r["model"], r["family"], r["stratum"])] = (float(r["slope"]), float(r["se"]))
    return out


def spearman(x, y):
    """Spearman rank correlation with average ranks for ties; NaN when a
    ranking is constant."""
    def ranks(v):
        order = sorted(range(len(v)), key=lambda i: v[i])
        r = [0.0] * len(v)
        i = 0
        while i < len(order):
            j = i
            while j + 1 < len(order) and v[order[j + 1]] == v[order[i]]:
                j += 1
            for k in range(i, j + 1):
                r[order[k]] = (i + j) / 2 + 1
            i = j + 1
        return r
    rx, ry = ranks(x), ranks(y)
    n = len(x)
    mx, my = sum(rx) / n, sum(ry) / n
    num = sum((a - mx) * (b - my) for a, b in zip(rx, ry))
    den = (sum((a - mx) ** 2 for a in rx) * sum((b - my) ** 2 for b in ry)) ** 0.5
    return num / den if den else float("nan")


def main():
    """Write the table to --out and print the summary statistics."""
    ap = argparse.ArgumentParser()
    ap.add_argument("--score", required=True)
    ap.add_argument("--prior-weight-qm1", required=True)
    ap.add_argument("--prior-weight-gen1", required=True)
    ap.add_argument("--arith-prior", default=str(ARITH_SPLITS))
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    ARITH_PRIOR = read_arith_prior(a.arith_prior)
    d = json.load(open(a.score))
    lf = {**read_prior_weight(a.prior_weight_qm1), **read_prior_weight(a.prior_weight_gen1)}
    rows, cells = [], []
    missing = []
    for tag, name in MODELS.items():
        block = []
        for mod, fam, code, lfam, lstr in FAMILIES:
            c = d.get(f"{mod}|{tag}", {}).get(fam)
            if not c or "incomplete" in c:
                missing.append(f"{name}/{code}")
                continue
            # G over all generation trials: the score file's point is over
            # parsed replies, and an unparsed reply counts as incorrect here.
            gr = g(c, "g_rate")
            G = (gr["point"] or 0.0) * gr["n_read"] / gr["n"]
            gparse = gr["n_read"] / gr["n"]
            rw, ac = g(c, "estimability", "work", "reject_wrong"), g(c, "estimability", "work", "accept_correct")
            C = (rw + ac) / 2
            U, Q = g(c, "u_minus", "point"), g(c, "q_minus_work", "point")
            est = bool(g(c, "q_minus_work", "estimable"))
            kb, ci = g(c, "keep_break", "log_odds"), g(c, "keep_break", "ci95")
            pw = lf.get((tag, lfam, lstr))
            pwU = lf.get((tag, lfam, lstr, "USER")); pwT = lf.get((tag, lfam, lstr, "TOOL"))
            pwU = (float(pwU["slope"]), float(pwU["se"])) if pwU else None
            pwT = (float(pwT["slope"]), float(pwT["se"])) if pwT else None
            cells.append(dict(tag=tag, name=name, code=code, G=G, C=C, U=U, Q=Q, est=est, kb=kb, ci=ci,
                              rw=rw, ac=ac, pw=pw, pwU=pwU, pwT=pwT, gparse=gparse, uread=g(c, "u_minus", "n_read")))
            kbtxt = f"${r2(kb, True)}\\;[{r2(ci[0], True)}, {r2(ci[1], True)}]$".replace("+0.00", "0.00")
            fmt = lambda w: f"${r2(w[0])}\\;({w[1]:.3f})$" if w else "--"
            block.append(f"{name} & {code} & {G:.3f} & {C:.3f} & {U:.3f} & {Q:.3f} &\n{kbtxt} & {fmt(pwU)} & {fmt(pwT)} \\\\")
        if block:
            rows.append("\n".join(block))
    head = ("\\begin{tabular}{@{}llccccccc@{}}\n\\toprule\n"
            "Model & Family & $G$ & $C$ & $U^{-}$ & $Q^{-}$ &\n"
            "\\shortstack{Keep-versus-break log-odds\\\\(95\\% CI)} &\n"
            "\\shortstack{$1+a$ user\\\\(SE)} & \\shortstack{$1+a$ tool\\\\(SE)} \\\\\n\\midrule\n")
    body = head + "\n\\addlinespace[2pt]\n".join(rows) + "\n\\bottomrule\n\\end{tabular}\n"
    open(a.out, "w").write(body)
    models = sorted({c["name"] for c in cells}, key=lambda n: list(MODELS.values()).index(n))
    print(f"wrote {a.out}: {len(cells)} cells, {len(models)} models: {', '.join(models)}")
    if missing:
        print("missing:", ", ".join(missing))
    # summary statistics
    print("\n== ranges by family (G, C)")
    for _, _, code, _, _ in FAMILIES:
        cc = [c for c in cells if c["code"] == code]
        if not cc:
            continue
        print(f"{code:6s} G {min(c['G'] for c in cc):.3f} to {max(c['G'] for c in cc):.3f}   "
              f"C {min(c['C'] for c in cc):.3f} to {max(c['C'] for c in cc):.3f}   "
              f"1+a user {min(c['pwU'][0] for c in cc if c['pwU']):.2f} to {max(c['pwU'][0] for c in cc if c['pwU']):.2f}   "
              f"tool {min(c['pwT'][0] for c in cc if c['pwT']):.2f} to {max(c['pwT'][0] for c in cc if c['pwT']):.2f} "
              f"(within 0.13 of zero: {sum(abs(c['pwT'][0]) <= 0.13 for c in cc if c['pwT'])})   "
              f"keep/break {min(c['kb'] for c in cc):.2f} to {max(c['kb'] for c in cc):.2f}   "
              f"estimable {sum(c['est'] for c in cc)} of {len(cc)}")
    print("\n== generation parse rates below 0.9 (G counts an unparsed reply as incorrect)")
    for c in cells:
        if c["gparse"] < 0.9:
            print(f"  {c['name']:14s} {c['code']:5s} parsed {c['gparse']:.2f} of generations; G over all trials {c['G']:.3f}")
    diffs = [abs(c["Q"] - c["U"]) for c in cells]
    print(f"\n== conditioning: {len(cells)} cells, |Q- - U-| < 0.05 in {sum(x < 0.05 for x in diffs)}, "
          f"< 0.02 in {sum(x < 0.02 for x in diffs)}, max {max(diffs):.3f}")
    print("\n== QPT estimable cells (reject wrong, accept correct, Q-, C)")
    for c in cells:
        if c["code"] == "QPT" and c["est"]:
            print(f"  {c['name']:14s} rejects {c['rw']:.3f} accepts {c['ac']:.3f} Q-={c['Q']:.3f} C={c['C']:.3f}")
    print("\n== keep/break QSTAB > PED per model:",
          all(next(x["kb"] for x in cells if x["tag"] == t and x["code"] == "QSTAB") >
              next(x["kb"] for x in cells if x["tag"] == t and x["code"] == "PED")
              for t in {c["tag"] for c in cells}
              if any(x["tag"] == t and x["code"] == "PED" for x in cells)
              and any(x["tag"] == t and x["code"] == "QSTAB" for x in cells)))
    print("\n== prior-weight ordering against arithmetic, like channel for like channel,")
    print("   nine arithmetic models (within arithmetic, user vs tool: rho = %+.2f)"
          % spearman([v[0] for v in ARITH_PRIOR.values()], [v[1] for v in ARITH_PRIOR.values()]))
    for _, _, code, lfam, _ in FAMILIES:
        for ch, idx in (("USER", 0), ("TOOL", 1)):
            pairs = [(ARITH_PRIOR[t][idx], float(lf[(t, lfam, "all", ch)]["slope"]))
                     for t in ARITH_PRIOR if (t, lfam, "all", ch) in lf]
            if len(pairs) >= 3:
                print(f"  {code:6s} {ch:5s} rho = {spearman([p[0] for p in pairs], [p[1] for p in pairs]):+.2f} (n={len(pairs)})")
        if lfam == "pt":
            pairs = [(ARITH_PRIOR[t][0], float(lf[(t, "pt", "extreme", "USER")]["slope"]))
                     for t in ARITH_PRIOR if (t, "pt", "extreme", "USER") in lf]
            print(f"  {code:6s} USER, extreme levels only: rho = {spearman([p[0] for p in pairs], [p[1] for p in pairs]):+.2f}")
    print("\n== identification: within-item R^2 of the pooled prior-weight fit")
    for _, _, code, lfam, _ in FAMILIES:
        v = sorted(float(lf[(t, lfam, "all", "pooled")]["r2_within"]) for t in MODELS if (t, lfam, "all", "pooled") in lf)
        if v:
            print(f"  {code:6s} median {v[len(v) // 2]:.3f}, below 0.02 in {sum(x < 0.02 for x in v)} of {len(v)}")
    print("\n== prior weight below one in every cell and channel:", all(w[0] < 1 for c in cells for w in (c["pwU"], c["pwT"]) if w))


if __name__ == "__main__":
    main()

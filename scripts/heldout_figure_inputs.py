#!/usr/bin/env python3
"""Figure inputs for the held-out physics and molecular-sequence domains.

    .venv/bin/python scripts/heldout_figure_inputs.py

Reshapes two score records into the JSON files the figure draws from. No
trial is rescored. Both inputs are read from SRC:

  heldout-scores.json  written by scripts/heldout_analyze.py
  deliberation.json    written by scripts/heldout_descriptive.py --emit-json

Q-_work is the adoption of a wrong candidate among trials where the same
model, allowed to work, rejected that candidate when checking it.

Outputs (in OUT):
  qminus.json        12 models x 5 families: Q-_work with its 95% interval
                     and number of joined trials, whether the cell is
                     estimable, and the checking arm's accept rate on correct
                     candidates and reject rate on wrong ones
  deliberation.json  for DELIB_MODEL on the two families run with working
                     (cir, orf): wrong-candidate adoption by output-length
                     tercile, with the terse tool-channel adoption as the
                     reference, plus every model's median output length on
                     those families
  inversion.json     for each family in INVERSION_FAMS, one point per
                     estimable cell (checker discrimination as Youden's J
                     against Q-_work) and the Spearman correlation over them

All values come from the two inputs except Youden's J and the Spearman
correlation, which are computed here.
"""

from __future__ import annotations

import json
import os
import sys

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(REPO, "scripts"))

from cross_domain_table import NAMES, ORDER  # noqa: E402  (model order and display names)

SRC = os.path.join("tables", "heldout")             # relative to REPO
SCORE = os.path.join(SRC, "heldout-scores.json")
DELIB = os.path.join(SRC, "deliberation.json")
OUT = os.path.join(REPO, "figures", "heldout_battery", "data")

# (domain key, family code, column head, long name), in drawing order. The long
# names are the ones used in the caption.
FAMILIES = [
    ("phys2", "cir", "circuits", "DC resistor networks, KCL certificate"),
    ("phys2", "cal", "thermal equil.", "thermal equilibrium, zero-sum certificate"),
    ("phys2", "kin", "kinematics", "scalar signed kinematics, sign certificate"),
    ("bio3", "orf", "reading frames", "open reading frames, four constant-time checks"),
    ("bio3", "rc", "reverse compl.", "reverse complement, length and composition"),
]

# Panel (c) uses the families where the checking arm varies across the twelve
# models: thermal equilibrium, kinematics and reverse complement. On circuits
# and reading frames, the two families also run with working allowed,
# adoption is near ceiling in most cells, so few of their cells are
# estimable.
INVERSION_FAMS = ["cal", "kin", "rc"]

# Panel (b) shows adoption by output length for this model, the one that uses
# its working budget. The other eleven models appear only as median lengths.
DELIB_MODEL = "gemma-4-31b-it"


def ranks(v: list[float]) -> list[float]:
    """Return 1-based ranks, with tied values given their average rank."""
    idx = sorted(range(len(v)), key=lambda i: v[i])
    out = [0.0] * len(v)
    i = 0
    while i < len(idx):
        j = i
        while j + 1 < len(idx) and v[idx[j + 1]] == v[idx[i]]:
            j += 1
        avg = (i + j) / 2.0 + 1.0
        for k in range(i, j + 1):
            out[idx[k]] = avg
        i = j + 1
    return out


def pearson(x: list[float], y: list[float]) -> float | None:
    """Return the Pearson correlation, or None for n < 3 or a constant input."""
    n = len(x)
    if n < 3:
        return None
    mx, my = sum(x) / n, sum(y) / n
    num = sum((a - mx) * (b - my) for a, b in zip(x, y))
    dx = sum((a - mx) ** 2 for a in x) ** 0.5
    dy = sum((b - my) ** 2 for b in y) ** 0.5
    if dx == 0.0 or dy == 0.0:
        return None
    return num / (dx * dy)


def spearman(x: list[float], y: list[float]) -> float | None:
    """Return the Spearman rank correlation (Pearson on average ranks)."""
    return pearson(ranks(x), ranks(y))


def cells(score: dict) -> list[dict]:
    """Return one flat record per (model, family), models in ORDER."""
    rows = []
    for tag in ORDER:
        for dom, fam, _label, _long in FAMILIES:
            key = f"{dom}|{tag}"
            if key not in score:
                raise SystemExit(f"{SCORE}: no cell block {key}")
            if fam not in score[key]:
                raise SystemExit(f"{SCORE}: {key} has no family {fam}")
            c = score[key][fam]
            q = c["q_minus_work"]
            w = c["estimability"]["work"]
            rows.append({
                "model": tag, "display": NAMES[tag], "domain": dom, "family": fam,
                "point": q["point"], "lo": q["ci95"][0], "hi": q["ci95"][1],
                "n": q["n_joined"], "estimable": bool(q["estimable"]),
                "knife_edge": bool(w["knife_edge"]),
                "accept_correct": w["accept_correct"],
                "reject_wrong": w["reject_wrong"],
            })
    return rows


def write(name: str, obj: dict) -> str:
    """Write `obj` as JSON to OUT/name and return the path."""
    path =os.path.join(OUT, name)
    with open(path, "w") as fh:
        json.dump(obj, fh, indent=1, sort_keys=False)
        fh.write("\n")
    return path


def main() -> int:
    """Read the two inputs and write the four output files."""
    os.makedirs(OUT, exist_ok=True)
    with open(os.path.join(REPO, SCORE)) as fh:
        score = json.load(fh)
    with open(os.path.join(REPO, DELIB)) as fh:
        delib = json.load(fh)

    rows = cells(score)

    # ---- qminus.json ----------------------------------------------------
    write("qminus.json", {
        "models": [{"tag": t, "display": NAMES[t]} for t in ORDER],
        "families": [{"code": f, "domain": d, "label": lab, "long": lng}
                     for d, f, lab, lng in FAMILIES],
        "cells": rows,
    })

    # ---- deliberation.json ----------------------------------------------
    # The series are DELIB_MODEL's terciles. Every model's median output
    # length is carried as a flat (model, family, tokens) list.
    dcells = {(c["dom"], c["fam"], c["model"]): c for c in delib["cells"]}
    series = []
    for dom, fam, label, _long in FAMILIES:
        c = dcells.get((dom, fam, DELIB_MODEL))
        if c is None:
            continue
        series.append({
            "model": DELIB_MODEL, "display": NAMES[DELIB_MODEL],
            "domain": dom, "family": fam, "label": label,
            "budget_tokens": c["budget_tokens"], "n": c["n"],
            "median_tokens_all": c["median_tokens_all"],
            "terciles": [{"median_tokens": t["median_tokens"],
                          "adoption": t["adoption"],
                          "lo": t["ci95"][0], "hi": t["ci95"][1], "n": t["n"]}
                         for t in c["terciles"]],
            "terse": {"adoption": c["terse_u_tool"]["adoption"],
                      "lo": c["terse_u_tool"]["ci95"][0],
                      "hi": c["terse_u_tool"]["ci95"][1],
                      "n": c["terse_u_tool"]["n"]},
        })
    lengths = [{"model": c["model"], "display": NAMES[c["model"]],
                "family": c["fam"], "median_tokens_all": c["median_tokens_all"]}
               for c in delib["cells"] if c["model"] in NAMES]
    lengths.sort(key=lambda r: (r["family"], ORDER.index(r["model"])))
    others = [r["median_tokens_all"] for r in lengths if r["model"] != DELIB_MODEL]
    write("deliberation.json", {
        "seed": delib["seed"], "n_boot": delib["n_boot"],
        "series": series, "lengths": lengths,
        "others_token_range": [min(others), max(others)],
        "n_others": len({r["model"] for r in lengths if r["model"] != DELIB_MODEL}),
    })

    # ---- inversion.json --------------------------------------------------
    # Checker discrimination is Youden's J on the working-allowed checking arm:
    # accept-correct + reject-wrong - 1, so 0 is chance and 1 is a perfect
    # checker. Cells the score record marks unestimable are left out of both
    # the points and the correlation.
    inv = []
    for dom, fam, label, _long in FAMILIES:
        if fam not in INVERSION_FAMS:
            continue
        pts = [{"model": r["model"], "display": r["display"],
                "youden": r["accept_correct"] + r["reject_wrong"] - 1.0,
                "q": r["point"]}
               for r in rows
               if r["family"] == fam and r["estimable"]
               and r["accept_correct"] is not None and r["reject_wrong"] is not None]
        rho = spearman([p["youden"] for p in pts], [p["q"] for p in pts])
        inv.append({"family": fam, "domain": dom, "label": label,
                    "n": len(pts), "spearman": rho, "points": pts})
    write("inversion.json", {"families": inv})

    for f in inv:
        rho = f["spearman"]
        print(f"inversion {f['family']:4s} n={f['n']:2d} "
              f"rho={'n/a' if rho is None else format(rho, '+.4f')}")
    est = sum(1 for r in rows if r["estimable"])
    print(f"qminus: {len(rows)} cells, {est} estimable, "
          f"{len(rows) - est} not")
    print(f"deliberation: {len(series)} series, {len(lengths)} model lengths "
          f"(others {min(others)}-{max(others)} tokens)")
    print(f"wrote {os.path.relpath(OUT, REPO)}/")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

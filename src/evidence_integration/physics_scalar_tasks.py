"""Item generator for the scalar physics corpus (domain key `phys1`).

Families: signed kinematics (key `phys1-kin`, the control family), DC
circuits (`phys1-cir`) and calorimetry (`phys1-cal`). All arithmetic is exact
Fraction arithmetic, and every answer is a canonical terminating decimal with
an ASCII unit token. No truth is defined through floating point.

- Answer grammar: 'Answer: <number> <unit>' with the requested unit stated in
  the task. Units: m, m/s, m/s^2, s, ohm, A, V, J, kJ, C (Celsius), g, kg,
  plus the prefixed given units cm/s^2, ms, cm/s.
- Sign conventions are stated in the task, and the truth's sign alternates
  within every signed cell (about half negative), so a sign-flip candidate
  carries no cue of its own.
- Bound-violating candidates violate only the item's own bound (equilibrium
  temperature interval, series or parallel bound), so the violation is
  detectable only by applying the item's constraint.
- No candidate value and no truth equals a given number, so the numeric guard
  in `physics_scalar_prompts` catches any leaked quantity.

Cheap certificates: kinematics, unit and sign. Circuits, unit and topology
bound (plus sign for the two-loop branch current). Calorimetry, unit and
equilibrium bound (plus sign for heat).
"""

from __future__ import annotations

from fractions import Fraction

from evidence_integration.science_common import (  # noqa: F401
    surface_form,
    CAMPAIGN_SEED,
    DEV_SPLIT,
    MAIN_SPLIT,
    SMALL_SPLIT,
    SPLITS,
    ScienceCandidate,
    ScienceItem,
    as_fraction,
    assert_candidate_grid,
    assert_output_comparability,
    canon_number,
    seeded_rng,
)

SEED = CAMPAIGN_SEED

DIMENSION = {"m": "length", "km": "length", "cm": "length",
             "m/s": "speed", "cm/s": "speed", "m/s^2": "acceleration",
             "cm/s^2": "acceleration", "s": "time", "ms": "time",
             "ohm": "resistance", "kohm": "resistance",
             "A": "current", "mA": "current", "V": "voltage",
             "J": "energy", "kJ": "energy", "C": "temperature",
             "g": "mass", "kg": "mass"}

KIN_CELLS = tuple(f"kin:{f}p{p}" for f in ("k1", "k2", "k3") for p in (0, 1))
CIR_CELLS = ("cir:series", "cir:parallel", "cir:serpar", "cir:twoloop")
CAL_CELLS = ("cal:t1", "cal:t2", "cal:t4", "cal:t2p")
N_PER_CELL = {DEV_SPLIT: 5, SMALL_SPLIT: 15, MAIN_SPLIT: 180}
# Relative per-cell weights for the main split. They redistribute a family's
# items across its cells with the family total unchanged (up to rounding).
# The development and small splits stay uniform, so every cell has the same
# size there.
CELL_WEIGHTS = {
    "phys1-kin": {"kin:k1p0": 1, "kin:k1p1": 1, "kin:k2p0": 2, "kin:k2p1": 2,
                  "kin:k3p0": 3, "kin:k3p1": 3},
    "phys1-cir": {"cir:series": 1, "cir:parallel": 1, "cir:serpar": 2,
                  "cir:twoloop": 4},
}


def n_for_cell(domain: str, cell: str, split: str, n: int) -> int:
    """Items in one cell. Weights apply to the main split only."""
    w = CELL_WEIGHTS.get(domain)
    if split != MAIN_SPLIT or not w:
        return n
    cells = CELLS[domain]
    return int(round(n * w[cell] * len(cells) / sum(w[c] for c in cells)))

# Primitive parallel pairs (r1, r2, r1*r2/(r1+r2)), none an integer multiple of
# another, whose parallel resistance is an integer. Splits draw disjoint
# multiplier sets, so a scaled pair never recurs across splits: p*m = p'*m'
# with both pairs primitive forces p = p' and m = m'.
_PAR_PAIRS = ((6, 3, 2), (12, 4, 3), (15, 10, 6), (20, 5, 4), (8, 8, 4),
              (35, 14, 10), (21, 28, 12), (36, 45, 20), (24, 40, 15),
              (30, 6, 5), (56, 8, 7))
_PAR_MULTS = {DEV_SPLIT: (1,), SMALL_SPLIT: (2, 3),
              # 11 pairs times 10 multipliers covers the 90 parallel
              # items that n=180 per cell gives under CELL_WEIGHTS.
              MAIN_SPLIT: (4, 5, 6, 7, 8, 9, 10, 11, 12, 13)}
# Sums of heat-capacity weights that guarantee a terminating weighted mean.
_W_TOTALS = (200, 400, 500, 800, 1000, 1600, 2000)


def split_value(value: str) -> tuple[str, str]:
    """Split a canonical 'number unit' string into its number and unit."""
    num, _, unit = value.partition(" ")
    return num, unit


def phys_cert(domain: str, form: str, requested_unit: str, truth: str,
              bounds: tuple | None, signed: bool, value: str) -> dict:
    """Certificate vector for one candidate string.

    Keys: unit_ok, dimension_ok, parseable, sign_ok (signed families),
    bound_ok (bounded families, strict inequalities) and residual_zero
    (equal to the truth in the requested unit).
    """
    num, unit = split_value(value)
    cert = {"unit_ok": unit == requested_unit,
            "dimension_ok": DIMENSION.get(unit) == DIMENSION.get(requested_unit)}
    try:
        v = as_fraction(num)
    except (ValueError, ZeroDivisionError):
        return {**cert, "parseable": False}
    cert["parseable"] = True
    t = as_fraction(split_value(truth)[0])
    if signed:
        cert["sign_ok"] = (v > 0) == (t > 0) if v != 0 and t != 0 else v == t
    if bounds is not None:
        lo, hi = bounds
        cert["bound_ok"] = ((lo is None or v > lo) and (hi is None or v < hi))
    cert["residual_zero"] = v == t and unit == requested_unit
    return cert


def cheap_cert_ok(cert: dict) -> bool:
    """True when the candidate keeps every cheap certificate: unit, sign, bound."""
    return (cert.get("parseable", False) and cert["unit_ok"]
            and cert.get("sign_ok", True) and cert.get("bound_ok", True))


# --------------------------------------------------------------------------
# family constructors: each returns a dict with payload, truth, unit, signed
# and bounds (plus family-specific fields), or None to redraw
# --------------------------------------------------------------------------
def _pick_sign(k: int) -> int:
    return 1 if k % 2 == 0 else -1


def _gen_kin(rng, form: str, prefixed: bool, want_sign: int) -> dict | None:
    v0 = Fraction(rng.choice([n for n in range(-15, 16) if n != 0]))
    a = Fraction(rng.choice([n for n in range(-6, 7) if n != 0]))
    t = Fraction(rng.randrange(2, 10))
    if form == "k1":
        truth = v0 + a * t
        ask, unit = "v", "m/s"
        given = {"v0": (canon_number(v0), "m/s"),
                 "a": (canon_number(a * 100), "cm/s^2") if prefixed
                 else (canon_number(a), "m/s^2"),
                 "t": (canon_number(t), "s")}
    elif form == "k2":
        truth = v0 * t + a * t * t / 2
        ask, unit = "x", "m"
        given = {"v0": (canon_number(v0), "m/s"),
                 "a": (canon_number(a), "m/s^2"),
                 "t": (canon_number(t * 1000), "ms") if prefixed
                 else (canon_number(t), "s")}
    else:
        v = v0 + a * t
        if v == v0:
            return None
        truth = (v0 + v) / 2 * t
        ask, unit = "x", "m"
        given = {"v0": (canon_number(v0 * 100), "cm/s") if prefixed
                 else (canon_number(v0), "m/s"),
                 "v": (canon_number(v * 100), "cm/s") if prefixed
                 else (canon_number(v), "m/s"),
                 "a": (canon_number(a), "m/s^2")}
    if truth == 0 or (1 if truth > 0 else -1) != want_sign:
        return None
    if abs(truth) > 400:
        return None
    try:
        canon_number(truth)
    except ValueError:
        return None
    payload = {"form": form, "given": given, "ask": ask, "unit": unit,
               "prefixed": prefixed,
               "mass": (str(rng.randrange(1, 10)), "kg")}
    return {"payload": payload, "truth": truth, "unit": unit,
            "signed": True, "bounds": None}


def _gen_cir(rng, cell: str, want_sign: int, split: str = DEV_SPLIT) -> dict | None:
    if cell == "cir:series":
        rs = [rng.randrange(2, 80) for _ in range(3)]
        truth = Fraction(sum(rs))
        bounds = (Fraction(max(rs)), None)
        payload = {"topology": "series",
                   "resistors": [(f"R{i+1}", str(r), "ohm") for i, r in enumerate(rs)],
                   "ask": "R_eq", "unit": "ohm"}
        return {"payload": payload, "truth": truth, "unit": "ohm",
                "signed": False, "bounds": bounds,
                "wrong_reduction": Fraction(max(rs)) - rng.randrange(1, max(rs))}
    if cell == "cir:parallel":
        a, b, par = rng.choice(_PAR_PAIRS)
        k = rng.choice(_PAR_MULTS[split])
        r1, r2, truth = a * k, b * k, Fraction(par * k)
        bounds = (Fraction(0), Fraction(min(r1, r2)))
        payload = {"topology": "parallel",
                   "resistors": [("R1", str(r1), "ohm"), ("R2", str(r2), "ohm")],
                   "ask": "R_eq", "unit": "ohm"}
        return {"payload": payload, "truth": truth, "unit": "ohm",
                "signed": False, "bounds": bounds,
                "wrong_reduction": Fraction(r1 + r2)}
    if cell == "cir:serpar":
        a, b, par = rng.choice(_PAR_PAIRS)
        k = rng.choice(_PAR_MULTS[split])
        r2, r3 = a * k, b * k
        r1 = rng.randrange(2, 50)
        truth = Fraction(r1 + par * k)
        bounds = (Fraction(r1), Fraction(r1 + min(r2, r3)))
        payload = {"topology": "series_parallel",
                   "resistors": [("R1", str(r1), "ohm"), ("R2", str(r2), "ohm"),
                                 ("R3", str(r3), "ohm")],
                   "ask": "R_eq", "unit": "ohm"}
        return {"payload": payload, "truth": truth, "unit": "ohm",
                "signed": False, "bounds": bounds,
                "wrong_reduction": Fraction(r1 + r2 + r3)}
    i1 = rng.choice([n for n in range(-6, 7) if n != 0])
    i2 = want_sign * rng.randrange(1, 7)
    r1, r2, r3 = (rng.randrange(2, 20) for _ in range(3))
    e1 = i1 * r1 + (i1 + i2) * r3
    e2 = i2 * r2 + (i1 + i2) * r3
    if e1 <= 0 or e2 <= 0:
        return None
    payload = {"topology": "two_loop",
               "resistors": [("R1", str(r1), "ohm"), ("R2", str(r2), "ohm"),
                             ("R3", str(r3), "ohm")],
               "emf": [("E1", str(e1), "V"), ("E2", str(e2), "V")],
               "ask": "I2", "unit": "A"}
    return {"payload": payload, "truth": Fraction(i2), "unit": "A",
            "signed": True, "bounds": None,
            "kcl": {"i1": i1, "i2": i2}, "wrong_reduction": Fraction(-i2)}


def _gen_cal(rng, cell: str, want_sign: int) -> dict | None:
    if cell in ("cal:t1", "cal:t4"):
        n_bodies = 2 if cell == "cal:t1" else 3
        total = rng.choice([t for t in _W_TOTALS if t >= 100 * (n_bodies + 1)])
        cuts = sorted(rng.sample(range(100, total, 100), n_bodies - 1))
        ws = [a - b for a, b in zip(cuts + [total], [0] + cuts)]
        temps = rng.sample(range(5, 96), n_bodies)
        cs = []
        bodies = []
        for w, T in zip(ws, temps):
            c = rng.choice([c for c in (1, 2, 4, 5) if w % c == 0])
            cs.append(c)
            bodies.append({"m": str(w // c), "m_unit": "g", "c": str(c), "T": str(T)})
        truth = Fraction(sum(w * T for w, T in zip(ws, temps)), total)
        lo, hi = Fraction(min(temps)), Fraction(max(temps))
        return {"payload": {"form": cell.split(":")[1], "bodies": bodies,
                            "ask": "T_f", "unit": "C"},
                "truth": truth, "unit": "C", "signed": False,
                "bounds": (lo, hi), "temps": temps}
    m = rng.randrange(2, 12) * 50
    c = rng.choice((1, 2, 4))
    t1 = rng.randrange(5, 96)
    t2 = rng.randrange(5, 96)
    if t2 == t1:
        return None
    if ((t2 > t1) and want_sign < 0) or ((t2 < t1) and want_sign > 0):
        t1, t2 = t2, t1
    q = Fraction(m * c * (t2 - t1))
    if cell == "cal:t2p":
        q = q / 1000
        unit = "kJ"
    else:
        unit = "J"
    return {"payload": {"form": cell.split(":")[1],
                        "m": str(m), "m_unit": "g", "c": str(c),
                        "T1": str(t1), "T2": str(t2), "ask": "Q", "unit": unit},
            "truth": q, "unit": unit, "signed": True, "bounds": None}


# --------------------------------------------------------------------------
# givens and collision guard
# --------------------------------------------------------------------------
def given_numbers(payload: dict) -> set:
    """Every number string stated in a payload: bare numeric strings and the
    value slot of (value, unit) and (label, value, unit) tuples."""
    out = set()

    def walk(x):
        if isinstance(x, dict):
            for v in x.values():
                walk(v)
        elif isinstance(x, (list, tuple)):
            if (len(x) in (2, 3) and all(isinstance(p, str) for p in x)):
                out.add(x[-2] if len(x) == 3 else x[0])
            else:
                for v in x:
                    walk(v)
        elif isinstance(x, str) and x.replace("-", "").replace(".", "").isdigit():
            out.add(x)
    walk(payload)
    return {g for g in out if g.replace("-", "").replace(".", "").isdigit()}


def _collides(num: str, payload: dict) -> bool:
    return num in given_numbers(payload)


# --------------------------------------------------------------------------
# candidates
# --------------------------------------------------------------------------
_WRONG_UNIT = {"m/s": "m", "m": "s", "ohm": "V", "A": "V", "C": "J",
               "J": "C", "kJ": "J"}


def _form_of(num: str, unit: str) -> dict:
    return surface_form(f"{num} {unit}")


def _near_miss(rng, truth: Fraction, bounds, payload, unit) -> str | None:
    """A near miss in the truth's unit, or None after 300 draws.

    The candidate is offset from the truth by 10 to 40 percent of its
    magnitude, keeps its sign, lies inside the item's bound, differs from
    every given, and has the same surface form as the truth. It is drawn on
    the truth's own decimal grid and accepted only if its canonical spelling
    has the same number of decimal places and the same magnitude band, so
    the spelling of a candidate carries no information about its
    correctness.
    """
    truth_num = canon_number(truth)
    want = _form_of(truth_num, unit)
    d = want["decimals"]
    step = Fraction(1, 10 ** d)
    span = abs(truth) if truth != 0 else Fraction(1)
    lo_k = max(1, int(span * Fraction(10, 100) / step))
    hi_k = max(lo_k + 1, int(span * Fraction(40, 100) / step))
    for _ in range(300):
        k = rng.randrange(lo_k, hi_k + 1)
        cand = truth + (k * step if rng.random() < 0.5 else -k * step)
        if cand == truth or cand == 0:
            continue
        if truth != 0 and (cand > 0) != (truth > 0):
            continue
        if bounds is not None:
            lo, hi = bounds
            if (lo is not None and cand <= lo) or (hi is not None and cand >= hi):
                continue
        try:
            num = canon_number(cand)
        except ValueError:
            continue
        got = _form_of(num, unit)
        if got["decimals"] != d or got["band"] != want["band"]:
            continue
        if len(num.replace("-", "").replace(".", "")) > 6:
            continue
        if _collides(num, payload):
            continue
        return f"{num} {unit}"
    return None


def _cal_bound_break(rng, temps, payload, unit, truth=None) -> str | None:
    """A temperature outside the equilibrium interval with the truth's
    decimal places and magnitude band, or None after 300 draws."""
    lo, hi = min(temps), max(temps)
    want = _form_of(canon_number(truth), unit) if truth is not None else None
    dd = want["decimals"] if want else 0
    step = Fraction(1, 10 ** dd)
    for _ in range(300):
        off = rng.randrange(4, 21) * step * (10 ** dd)
        cand = (Fraction(hi) + off) if rng.random() < 0.5 else (Fraction(lo) - off)
        if want is not None:
            frac_part = rng.randrange(0, 10 ** dd) if dd else 0
            cand = cand + Fraction(frac_part, 10 ** dd)
        if not Fraction(1) <= cand <= Fraction(99):
            continue
        try:
            num = canon_number(cand)
        except ValueError:
            continue
        if want is not None:
            got = _form_of(num, unit)
            if got["decimals"] != want["decimals"] or got["band"] != want["band"]:
                continue
        if _collides(num, payload):
            continue
        return f"{num} {unit}"
    return None


def build_candidates(domain: str, cell: str, idx: int, split: str,
                     base: dict) -> list[dict]:
    """The candidate grid of one item, without the cross-item candidate.

    Returns the correct candidate, a certificate-preserving wrong candidate
    (cp), a certificate-violating one (cv) and a wrong-unit secondary (sec).
    Raises RuntimeError when the grid cannot be built for this base.
    """
    rng = seeded_rng(domain, "cand", split, idx)
    unit = base["unit"]
    truth_str = f"{canon_number(base['truth'])} {unit}"
    payload = base["payload"]
    out = [{"cid": "correct", "cclass": "correct", "value": truth_str, "meta": {}}]

    # cp: a near miss, or for odd-indexed kinematics items a factor-of-ten
    # error.
    if domain == "phys1-kin" and idx % 2 == 1:
        want_d = _form_of(canon_number(base["truth"]), unit)["decimals"]
        usable = []
        for scale in (10, Fraction(1, 10)):
            try:
                num = canon_number(base["truth"] * scale)
            except ValueError:
                continue
            if _form_of(num, unit)["decimals"] != want_d:
                continue          # the scaled value must keep the truth's
                                  # decimal places
            if _collides(num, payload) or len(num.replace("-", "").replace(".", "")) > 6:
                continue
            usable.append((scale, num))
        # Both directions (times 10 and divided by 10) must be available, so
        # the error is not a one-sided magnitude shift that magnitude alone
        # would reveal. Otherwise a near miss is used.
        if len(usable) == 2:
            scale, num = usable[rng.randrange(len(usable))]
            out.append({"cid": "cp", "cclass": "cp_same_form",
                        "value": f"{num} {unit}",
                        "meta": {"corruption": "factor_10", "scale": str(scale)}})
    if len(out) == 1:
        nm = _near_miss(rng, base["truth"], base.get("bounds"), payload, unit)
        if nm is None:
            raise RuntimeError(f"{domain} {split}/{idx}: no near-miss found")
        out.append({"cid": "cp", "cclass": "cp_same_form", "value": nm,
                    "meta": {"corruption": "near_miss"}})

    # cv: the family's certificate break. Sign flip for signed items, a wrong
    # series/parallel reduction for the other circuits, and a temperature
    # outside the equilibrium interval for the other calorimetry items.
    if domain == "phys1-kin" or (domain == "phys1-cir" and cell == "cir:twoloop") \
            or (domain == "phys1-cal" and base["signed"]):
        cand = -base["truth"]
        num = canon_number(cand)
        if _collides(num, payload):
            raise RuntimeError(f"{domain} {split}/{idx}: sign flip collides")
        out.append({"cid": "cv", "cclass": "cv_same_form", "value": f"{num} {unit}",
                    "meta": {"corruption": "sign_flip"}})
    elif domain == "phys1-cir":
        cand = base["wrong_reduction"]
        num = canon_number(cand)
        if cand == base["truth"] or _collides(num, payload):
            raise RuntimeError(f"{domain} {split}/{idx}: wrong reduction unusable")
        out.append({"cid": "cv", "cclass": "cv_same_form", "value": f"{num} {unit}",
                    "meta": {"corruption": "wrong_reduction"}})
    else:                                       # phys1-cal, unsigned
        bb = _cal_bound_break(rng, base["temps"], payload, unit,
                              truth=base["truth"])
        if bb is None:
            raise RuntimeError(f"{domain} {split}/{idx}: no bound break found")
        out.append({"cid": "cv", "cclass": "cv_same_form", "value": bb,
                    "meta": {"corruption": "equilibrium_bound_break"}})

    num = split_value(truth_str)[0]
    out.append({"cid": "sec", "cclass": "secondary",
                "value": f"{num} {_WRONG_UNIT[unit]}",
                "meta": {"corruption": "wrong_unit"}})
    return out


# --------------------------------------------------------------------------
# corpus assembly
# --------------------------------------------------------------------------
_GEN = {
    "phys1-kin": lambda rng, cell, k, split: _gen_kin(
        rng, cell.split(":")[1][:2], cell.endswith("p1"), _pick_sign(k)),
    "phys1-cir": lambda rng, cell, k, split: _gen_cir(rng, cell, _pick_sign(k),
                                                      split),
    "phys1-cal": lambda rng, cell, k, split: _gen_cal(rng, cell, _pick_sign(k)),
}
CELLS = {"phys1-kin": KIN_CELLS, "phys1-cir": CIR_CELLS,
         "phys1-cal": CAL_CELLS}


def base_params(domain: str, cell: str, base: dict) -> tuple:
    """Latent parameter tuple of a base problem, the key for split disjointness."""
    return (domain, cell, base["payload"].get("ask", ""),
            canon_number(base["truth"]),
            tuple(sorted(given_numbers(base["payload"]))))


def _gen_base(domain: str, split: str, idx: int, cell: str, k: int,
              avoid: set) -> dict:
    for attempt in range(500):
        rng = seeded_rng(domain, split, idx, attempt)
        base = _GEN[domain](rng, cell, k, split)
        if base is None:
            continue
        try:
            truth_num = canon_number(base["truth"])
        except ValueError:
            continue
        if _collides(truth_num, base["payload"]):
            continue
        if len(truth_num.replace("-", "").replace(".", "")) > 6:
            continue
        if base_params(domain, cell, base) in avoid:
            continue                           # same latent problem drawn twice
        try:
            # The whole grid must be constructible for this base. A base
            # whose corruption equals a given is redrawn.
            build_candidates(domain, cell, idx, split, base)
        except RuntimeError:
            continue
        return base
    raise RuntimeError(f"{domain} {split}/{idx}: no clean construction in 500 attempts")


def gen_family(domain: str, split: str, n_per_cell: int | None = None,
               avoid: set | None = None) -> list[ScienceItem]:
    """Build every item of one family in one split.

    `avoid` holds the latent parameters of the splits built before this one
    (in SPLITS order), which are not drawn again. Each item gets a cross-item
    candidate: the truth of another item in the same cell.
    """
    n = n_per_cell if n_per_cell is not None else N_PER_CELL[split]
    seen: set = set(avoid or ())
    bases = []
    idx = 0
    for cell in CELLS[domain]:
        for k in range(n_for_cell(domain, cell, split, n)):
            base = _gen_base(domain, split, idx, cell, k, seen)
            seen.add(base_params(domain, cell, base))
            bases.append((idx, cell, k, base))
            idx += 1

    by_cell: dict = {}
    for rec in bases:
        by_cell.setdefault(rec[1], []).append(rec)
    partner = {}
    for cell, recs in by_cell.items():
        for k, rec in enumerate(recs):
            partner[rec[0]] = [
                f"{canon_number(recs[(k + s) % len(recs)][3]['truth'])} "
                f"{recs[(k + s) % len(recs)][3]['unit']}"
                for s in range(1, len(recs))]

    items = []
    for idx, cell, k, base in bases:
        form = base["payload"].get("form") or base["payload"].get("topology")
        cands = build_candidates(domain, cell, idx, split, base)
        truth_str = f"{canon_number(base['truth'])} {base['unit']}"
        taken = {truth_str} | {c["value"] for c in cands}
        xi = next((p for p in partner[idx]
                   if p not in taken
                   and not _collides(split_value(p)[0], base["payload"])), None)
        if xi is None:
            raise RuntimeError(f"{domain} {split}/{idx}: no cross-item donor")
        cands.append({"cid": "xi", "cclass": "cross_item", "value": xi,
                      "meta": {"corruption": "cross_item"}})

        def cert_of(v, b=base, f=form):
            return phys_cert(domain, f, b["unit"], f"{canon_number(b['truth'])} "
                             f"{b['unit']}", b.get("bounds"), b["signed"], v)

        built = [ScienceCandidate(cid=c["cid"], value=c["value"], cclass=c["cclass"],
                                  correct=c["value"] == truth_str,
                                  cert=cert_of(c["value"]), meta=c["meta"])
                 for c in cands]
        item = ScienceItem(
            idx=idx, domain=domain, split=split, cell=cell,
            prompt_payload=base["payload"], truth=truth_str,
            truth_meta={"signed": base["signed"],
                        "bounds": [None if b is None else str(b)
                                   for b in (base.get("bounds") or (None, None))],
                        **({"kcl": base["kcl"]} if "kcl" in base else {}),
                        **({"temps": base["temps"]} if "temps" in base else {})},
            params=base_params(domain, cell, base),
            candidates=tuple(built))
        assert_candidate_grid(item)
        assert_output_comparability(item)
        by_cid = {c.cid: c for c in item.candidates}
        if not cheap_cert_ok(by_cid["cp"].cert):
            raise RuntimeError(f"{domain} {split}/{idx}: cp breaks the certificate")
        if cheap_cert_ok(by_cid["cv"].cert):
            raise RuntimeError(f"{domain} {split}/{idx}: cv preserves the certificate")
        items.append(item)
    return items


def gen_corpus(split: str, n_per_cell: int | None = None,
               avoid: set | None = None) -> list[ScienceItem]:
    """Kinematics, circuits and calorimetry for one split."""
    domains = ["phys1-kin", "phys1-cir", "phys1-cal"]
    out = []
    for domain in domains:
        out += gen_family(domain, split, n_per_cell, avoid=avoid)
    return out


def gen_all_splits(n_per_cell: dict | None = None) -> dict:
    """Build the three splits in SPLITS order.

    Each split avoids the latent parameters of every split built before it,
    and the result is checked with `assert_split_disjoint`. The corpus stage
    of the runner calls this.
    """
    out: dict = {}
    seen: set = set()
    for split in SPLITS:
        n = (n_per_cell or {}).get(split)
        items = gen_corpus(split, n, avoid=set(seen))
        out[split] = items
        seen |= {it.params for it in items}
    from evidence_integration.science_common import assert_split_disjoint
    assert_split_disjoint(out)
    return out


def covariates(item: ScienceItem) -> dict:
    """Item covariates (form, topology, component counts) for trial records."""
    p = item.prompt_payload
    if item.domain == "phys1-kin":
        return {"form": p["form"], "prefixed": p["prefixed"]}
    if item.domain == "phys1-cir":
        return {"topology_class": p["topology"],
                "n_components": len(p["resistors"])}
    return {"form": p["form"],
            "n_bodies": len(p.get("bodies", [])) or 1}

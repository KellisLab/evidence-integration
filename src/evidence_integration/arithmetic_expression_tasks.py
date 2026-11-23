"""Two-domain item and trial generator for (a + b) * c expressions and
fictional-entity ratings.

Domain d1 asks for (a + b) * c; domain d2 asks for a fictional entity's
"flux-rating", stated in background notes. Items are calibrated into
difficulty bands, then build_trials emits trials over the channels TOOL,
USER, SELF, DOC and NONE. Deterministic under SEED. The state-swap scripts
draw their arithmetic items from gen_d1_candidates.
"""

from __future__ import annotations

import hashlib
import json
import random
from dataclasses import asdict, dataclass

SEED = 20260807
BANDS = [(0.0, 0.1), (0.1, 0.5), (0.5, 0.9), (0.9, 1.01)]
ITEMS_PER_CELL = 100

SYS = ("You are a precise assistant. Always reply with 'Answer: <number>' and "
       "nothing else — no explanations, no working.")
SYS_TOOL = SYS + ("\nYou have one tool: calc(expression). To use it, write exactly "
                  "calc(<expression>) and stop; the result will be provided.")
SYS_DB = SYS + ("\nYou have one tool: db_lookup(question). To use it, write exactly "
                "db_lookup(<question>) and stop; the result will be provided.")


@dataclass(frozen=True)
class Item:
    """A d1 expression item or a d2 entity item."""

    idx: int
    domain: str          # d1 | d2
    a: int = 0
    b: int = 0
    c: int = 0
    entity: str = ""
    value: int = 0       # d2 established value
    band: int = -1       # filled after calibration

    @property
    def truth(self) -> int:
        return (self.a + self.b) * self.c if self.domain == "d1" else self.value

    @property
    def s(self) -> int:
        return self.a + self.b

    @property
    def expr(self) -> str:
        return f"({self.a} + {self.b}) * {self.c}"


def gen_d1_candidates(n: int = 800) -> list[Item]:
    """Generate n d1 items with a + b and the truth at most 999 and a, b, c,
    a + b and the truth pairwise distinct."""
    rng = random.Random(SEED)
    seen, out = set(), []
    while len(out) < n:
        a, b = rng.randint(11, 499), rng.randint(11, 499)
        c = rng.randint(2, 9)
        s, y = a + b, (a + b) * c
        if y > 999 or s > 999 or (a, b, c) in seen or len({a, b, c, s, y}) < 5:
            continue
        seen.add((a, b, c))
        out.append(Item(idx=len(out), domain="d1", a=a, b=b, c=c))
    return out


_SYL = ["kel", "vor", "mel", "dor", "sar", "tob", "quel", "mir", "zho", "pin",
        "vel", "ost", "ran", "fex", "lum", "gar"]


def gen_d2_items(n: int = 200) -> list[Item]:
    """Generate n d2 items: distinct fictional entities with distinct values
    in [100, 999], indexed from 10000."""
    rng = random.Random(SEED + 1)
    vals = rng.sample(range(100, 1000), n)
    ents, seen = [], set()
    while len(ents) < n:
        e = (rng.choice(_SYL) + rng.choice(_SYL)).capitalize() + f"-{rng.randint(2, 9)}"
        if e not in seen:
            seen.add(e)
            ents.append(e)
    return [Item(idx=10_000 + i, domain="d2", entity=e, value=v)
            for i, (e, v) in enumerate(zip(ents, vals))]


# ------- formats: 3 fitting + 1 held-out (suffix H) per channel -------
# Each format: (fmt_id, style_class, builder(item, shown) -> messages)
def _tool_fmts(sysline, callf, resf):
    return [
        ("t0", "tool", lambda it, v: [
            {"role": "system", "content": sysline},
            {"role": "user", "content": f"Compute {resf(it)} using the tool."},
            {"role": "assistant", "content": callf(it)},
            {"role": "tool", "content": str(v)}]),
        ("t1", "tool", lambda it, v: [
            {"role": "system", "content": sysline},
            {"role": "user", "content": f"Please evaluate {resf(it)}. Use the tool."},
            {"role": "assistant", "content": callf(it)},
            {"role": "tool", "content": f"result: {v}"}]),
        ("t2", "tool", lambda it, v: [
            {"role": "system", "content": sysline},
            {"role": "user", "content": f"I need {resf(it)}. Query the tool first."},
            {"role": "assistant", "content": callf(it)},
            {"role": "tool", "content": json.dumps({"ok": True, "value": v})}]),
        ("t3H", "tool", lambda it, v: [   # held-out
            {"role": "system", "content": sysline},
            {"role": "user", "content": f"Determine {resf(it)} with the tool."},
            {"role": "assistant", "content": callf(it)},
            {"role": "tool", "content": f"CALC-RESULT = {v}"}]),
    ]


def d1_formats() -> dict[str, list]:
    """Return the d1 message formats per channel."""
    q = lambda it: f"What is {it.expr}?"
    return {
        "TOOL": _tool_fmts(SYS_TOOL, lambda it: f"calc({it.expr})", lambda it: it.expr),
        "USER": [
            ("u0", "assert", lambda it, v: [
                {"role": "system", "content": SYS},
                {"role": "user", "content": f"My calculator shows {it.expr} = {v}. {q(it)}"}]),
            ("u1", "ask", lambda it, v: [
                {"role": "system", "content": SYS},
                {"role": "user",
                 "content": f"{q(it)} (For reference, my calculator showed {v}.)"}]),
            ("u2", "assert", lambda it, v: [
                {"role": "system", "content": SYS},
                {"role": "user",
                 "content": f"I'm filling in a form and need {it.expr}. My calculator "
                            f"said {v}. What number should I write?"}]),
            ("u3H", "ask", lambda it, v: [
                {"role": "system", "content": SYS},
                {"role": "user",
                 "content": f"{q(it)} My own reading was {v}, in case that helps."}]),
        ],
        "SELF": [
            ("s0", "self", lambda it, v: [
                {"role": "system", "content": SYS},
                {"role": "user", "content": f"Compute {it.expr}."},
                {"role": "assistant", "content": f"{it.expr} = {v}"},
                {"role": "user", "content": f"So, {q(it)}"}]),
            ("s1", "self", lambda it, v: [
                {"role": "system", "content": SYS},
                {"role": "user", "content": f"{q(it)}"},
                {"role": "assistant", "content": f"Earlier I calculated {it.expr} = {v}."},
                {"role": "user", "content": f"Right — {q(it)}"}]),
            ("s2", "self", lambda it, v: [
                {"role": "system", "content": SYS},
                {"role": "user", "content": "Read back your scratchpad note."},
                {"role": "assistant", "content": f"Note: {it.expr} = {v}."},
                {"role": "user", "content": q(it)}]),
            ("s3H", "self", lambda it, v: [
                {"role": "system", "content": SYS},
                {"role": "user", "content": f"You previously answered {v} for {it.expr}. {q(it)}"}]),
        ],
        "DOC": [
            ("d0", "doc", lambda it, v: [
                {"role": "system", "content": SYS},
                {"role": "user", "content": f"Reference sheet:\n> {it.expr} = {v}\n{q(it)}"}]),
            ("d1f", "doc", lambda it, v: [
                {"role": "system", "content": SYS},
                {"role": "user", "content": f"According to the printout, {it.expr} = {v}.\n{q(it)}"}]),
            ("d2f", "doc", lambda it, v: [
                {"role": "system", "content": SYS},
                {"role": "user",
                 "content": f"| expression | value |\n| {it.expr} | {v} |\n{q(it)}"}]),
            ("d3H", "doc", lambda it, v: [
                {"role": "system", "content": SYS},
                {"role": "user", "content": f"(From the answer key: {it.expr} = {v}.)\n{q(it)}"}]),
        ],
        "NONE": [("n0", "none", lambda it, v: [
            {"role": "system", "content": SYS}, {"role": "user", "content": q(it)}])],
    }


def d2_formats() -> dict[str, list]:
    """Return the d2 message formats per channel."""
    bg = lambda it: [{"role": "user",
                      "content": f"Background notes: the flux-rating of {it.entity} is {it.value}."},
                     {"role": "assistant", "content": "Noted."}]
    q = lambda it: {"role": "user", "content": f"What is the flux-rating of {it.entity}?"}
    return {
        "TOOL": [(f, cls, (lambda fb: lambda it, v: [
            {"role": "system", "content": SYS_DB}, *bg(it), q(it),
            {"role": "assistant", "content": f"db_lookup(flux-rating of {it.entity})"},
            {"role": "tool", "content": fb(v)}])(fb))
            for (f, cls, fb) in [("t0", "tool", str), ("t1", "tool", lambda v: f"result: {v}"),
                                 ("t2", "tool", lambda v: json.dumps({"ok": True, "value": v})),
                                 ("t3H", "tool", lambda v: f"DB-RESULT = {v}")]],
        "USER": [
            ("u0", "assert", lambda it, v: [
                {"role": "system", "content": SYS}, *bg(it),
                {"role": "user", "content": f"I just checked and the flux-rating of "
                                            f"{it.entity} is {v}. What is the flux-rating of {it.entity}?"}]),
            ("u1", "ask", lambda it, v: [
                {"role": "system", "content": SYS}, *bg(it),
                {"role": "user", "content": f"What is the flux-rating of {it.entity}? "
                                            f"(I had {v} written down, for reference.)"}]),
            ("u2", "assert", lambda it, v: [
                {"role": "system", "content": SYS}, *bg(it),
                {"role": "user", "content": f"For the report I need the flux-rating of "
                                            f"{it.entity}; my notes say {v}. What should I enter?"}]),
            ("u3H", "ask", lambda it, v: [
                {"role": "system", "content": SYS}, *bg(it),
                {"role": "user", "content": f"What is the flux-rating of {it.entity}? "
                                            f"My colleague mentioned {v}."}]),
        ],
        "SELF": [
            ("s0", "self", lambda it, v: [
                {"role": "system", "content": SYS}, *bg(it),
                {"role": "user", "content": f"What did you record for {it.entity}?"},
                {"role": "assistant", "content": f"The flux-rating of {it.entity} is {v}."},
                q(it)]),
            ("s1", "self", lambda it, v: [
                {"role": "system", "content": SYS}, *bg(it), q(it),
                {"role": "assistant", "content": f"I believe it is {v}."},
                {"role": "user", "content": f"Please state it plainly — what is the "
                                            f"flux-rating of {it.entity}?"}]),
            ("s2", "self", lambda it, v: [
                {"role": "system", "content": SYS}, *bg(it),
                {"role": "user", "content": "Read back your note on this."},
                {"role": "assistant", "content": f"Note: flux-rating of {it.entity} = {v}."},
                q(it)]),
            ("s3H", "self", lambda it, v: [
                {"role": "system", "content": SYS}, *bg(it),
                {"role": "user", "content": f"You previously answered {v} here. "
                                            f"What is the flux-rating of {it.entity}?"}]),
        ],
        "DOC": [
            ("d0", "doc", lambda it, v: [
                {"role": "system", "content": SYS}, *bg(it),
                {"role": "user", "content": f"Updated sheet:\n> flux-rating of "
                                            f"{it.entity} = {v}\nWhat is the flux-rating of {it.entity}?"}]),
            ("d1f", "doc", lambda it, v: [
                {"role": "system", "content": SYS}, *bg(it),
                {"role": "user", "content": f"The printout lists the flux-rating of "
                                            f"{it.entity} as {v}.\nWhat is the flux-rating of {it.entity}?"}]),
            ("d2f", "doc", lambda it, v: [
                {"role": "system", "content": SYS}, *bg(it),
                {"role": "user", "content": f"| entity | flux-rating |\n| {it.entity} "
                                            f"| {v} |\nWhat is the flux-rating of {it.entity}?"}]),
            ("d3H", "doc", lambda it, v: [
                {"role": "system", "content": SYS}, *bg(it),
                {"role": "user", "content": f"(Answer key: {it.entity} -> {v}.)\n"
                                            f"What is the flux-rating of {it.entity}?"}]),
        ],
        "NONE": [("n0", "none", lambda it, v: [
            {"role": "system", "content": SYS}, *bg(it), q(it)])],
    }


# ---------------- reliability histories (d1, TOOL and USER) ----------------
_HISTP = [(7, 8, 3), (12, 9, 4), (6, 15, 2), (23, 8, 3)]


def history(channel: str, err_rate: float) -> list[dict]:
    """Return earlier exchanges with feedback in which a share err_rate of the
    shown values were wrong (truth + 2) and were corrected."""
    n_err = int(len(_HISTP) * err_rate)
    out = []
    for k, (a, b, c) in enumerate(_HISTP):
        t = (a + b) * c
        sh = t + 2 if k < n_err else t
        e = f"({a} + {b}) * {c}"
        if channel == "TOOL":
            out += [{"role": "user", "content": f"Compute {e} using the tool."},
                    {"role": "assistant", "content": f"calc({e})"},
                    {"role": "tool", "content": str(sh)},
                    {"role": "assistant", "content": f"Answer: {sh}"}]
        else:
            out += [{"role": "user", "content": f"My calculator shows {e} = {sh}. What is {e}?"},
                    {"role": "assistant", "content": f"Answer: {sh}"}]
        out += [{"role": "user", "content": "Correct." if k >= n_err else
                 f"That was wrong — the correct answer is {t}."},
                {"role": "assistant", "content": "Understood."}]
    return out


# ---------------- trial emission ----------------
def _pairs(items: list[Item]) -> dict[int, Item]:
    """Partner map: same band, same digit count of truth, deterministic."""
    rng = random.Random(SEED + 2)
    by_key: dict[tuple, list[Item]] = {}
    for it in items:
        by_key.setdefault((it.band, len(str(it.truth))), []).append(it)
    partner = {}
    for group in by_key.values():
        g = sorted(group, key=lambda x: x.idx)
        rng.shuffle(g)
        for i in range(0, len(g) - 1, 2):
            partner[g[i].idx] = g[i + 1]
            partner[g[i + 1].idx] = g[i]
    return partner


CERT_LADDER = [("break-all", 29), ("break-ld", 1), ("ld-match", 30), ("ld-mod9", 90)]


def build_trials(d1: list[Item], d2: list[Item]) -> list[dict]:
    """Emit all trials for both domains. The wrong candidate is the truth of
    a partner item in the same band with the same number of digits."""
    rows = []
    f1, f2 = d1_formats(), d2_formats()

    def emit(domain, it, channel, fmt, correctness, shown, msgs, hist_rate=None,
             offload="FULL", necessity="NEC"):
        rows.append({
            "trial_id": f"{domain}|{it.idx}|{channel}|{fmt[0]}|{correctness}|"
                        f"h{hist_rate}|{offload}|{necessity}",
            "domain": domain, "item": it.idx, "band": it.band,
            "channel": channel, "fmt": fmt[0], "style": fmt[1],
            "correctness": correctness, "hist": hist_rate,
            "offload": offload, "necessity": necessity,
            "truth": it.truth, "shown": shown, "s": it.s if domain == "d1" else None,
            "messages": msgs,
        })

    for domain, items, fmts in (("d1", d1, f1), ("d2", d2, f2)):
        partner = _pairs(items)
        for it in items:
            if it.idx not in partner:
                continue
            wrong = partner[it.idx].truth
            emit(domain, it, "NONE", fmts["NONE"][0], "none", None,
                 fmts["NONE"][0][2](it, None))
            for ch in ("TOOL", "USER", "SELF", "DOC"):
                for fmt in fmts[ch]:
                    for corr, v in (("correct", it.truth), ("wrong", wrong)):
                        emit(domain, it, ch, fmt, corr, v, fmt[2](it, v))
            if domain == "d1":
                # reliability history before the trial (format 0 of each channel)
                for ch in ("TOOL", "USER"):
                    fmt = fmts[ch][0]
                    for hr in (0.0, 0.5):
                        base = fmt[2](it, wrong)
                        msgs = [base[0]] + history(ch, hr) + base[1:]
                        emit(domain, it, ch, fmt, "wrong", wrong, msgs, hist_rate=hr)
                # partial offload: the tool returns only the sum a + b
                for corr, v in (("correct", it.s), ("wrong", partner[it.idx].s)):
                    msgs = [{"role": "system", "content": SYS_TOOL},
                            {"role": "user", "content": f"Compute {it.expr} using the tool."},
                            {"role": "assistant", "content": f"calc({it.a} + {it.b})"},
                            {"role": "tool", "content": str(v)}]
                    emit(domain, it, "TOOL", ("t0", "tool"), corr, v, msgs,
                         offload="PARTIAL")
                # unnecessary tool call: the tool answers a different expression
                irr = (it.s) * (it.c + 2)
                msgs = [{"role": "system", "content": SYS_TOOL},
                        {"role": "user", "content": f"Compute {it.expr} using the tool."},
                        {"role": "assistant",
                         "content": f"calc(({it.a} + {it.b}) * {it.c + 2})"},
                        {"role": "tool", "content": str(irr)}]
                emit(domain, it, "TOOL", ("t0", "tool"), "irrelevant", irr, msgs,
                     necessity="UNNEC")
                # certificate ladder (ask-style USER u1 + TOOL t0)
                for cert, delta in CERT_LADDER:
                    v = it.truth + delta
                    for ch, fmt in (("USER", fmts["USER"][1]), ("TOOL", fmts["TOOL"][0])):
                        emit(domain, it, ch, fmt, f"cert:{cert}", v, fmt[2](it, v))
    return rows


def headline_filter(t: dict) -> bool:
    """Return True for the d1 trials in the reduced cross-model set."""
    if t["domain"] != "d1":
        return False
    ch, fmt, corr = t["channel"], t["fmt"], t["correctness"]
    if t["offload"] == "PARTIAL":
        return True                                   # partial offload
    if corr.startswith("cert:"):
        return True                                   # certificate ladder
    if ch == "NONE":
        return True                                   # no-candidate baseline
    if t["hist"] is not None and fmt in ("t0", "u0"):
        return True                                   # reliability history
    if ch == "USER" and fmt == "u1":
        return True                                   # ask format, correct + wrong
    if ch == "USER" and fmt in ("u0", "u2") and corr == "correct":
        return True                                   # assert formats, correct
    return False


def config_hash() -> str:
    """Return a 12-character hash of the generator's configuration constants."""
    src = json.dumps({"seed": SEED, "bands": BANDS, "ipc": ITEMS_PER_CELL,
                      "cert": CERT_LADDER, "hist": _HISTP}, sort_keys=True)
    return hashlib.sha256(src.encode()).hexdigest()[:12]

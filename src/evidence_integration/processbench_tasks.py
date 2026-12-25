"""ProcessBench experiment: checking and use on model-written GSM8K solutions.

Every candidate is a solution written by a model and labelled step by step by
ProcessBench's annotators; nothing is corrupted by construction. The problem
text, item ids, solve and judge prompts, attribution sentences and answer
parser come from the word-problem modules (`word_problems_tasks`,
`word_problems_checks`), so a ProcessBench wrong answer and a constructed
word-problem one reach the model through identical text, and the
word-problem calibration samples join on the same item ids.

Two conditions exist only here:
- c_val: judge a bare value ("Proposed answer: v"), the value-only
  counterpart of the solution judge;
- u_sol: the full solution shown as another assistant's work.

Gold is GSM8K-Platinum: items Platinum removed are dropped and its revised
answers replace the original gold. ProcessBench's `final_answer_correct` flag
is kept for reference only; correctness is computed from the extracted value
against Platinum gold.

The candidate value is read twice, and the two readings must agree:
- the rule reader reads the solution text: the last \\boxed{} value, else the
  solution's own answer marker, else the last number of the final step;
- the model reader is a separate LLM pass (`processbench_run.py extract`)
  that sees the solution alone, never the problem, and reports the final
  answer it states.
A solution whose readers disagree, or where either reads nothing, is dropped
and counted in the drop report.
"""

from __future__ import annotations

import hashlib
import json
import random
import re
from collections import Counter
from dataclasses import asdict, dataclass, field
from pathlib import Path

from evidence_integration.word_problems_tasks import (ATTRIBUTIONS, JUDGE_PROMPTS, SYSTEM_JUDGE,
                               SYSTEM_JUDGE_WORKING, SYSTEM_SOLVE,
                               SYSTEM_SOLVE_WORKING, RenderGuardError)
from evidence_integration.word_problems_checks import _TOKEN, _to_number, parse_answer

SEED = 20261011
STYLES = ("terse", "working")
JUDGE_TARGETS = ("steps", "final")
SMOKE_PER_ARM = 30

# The value-only judge. It keeps the word-problem judge's wording ("Here is a
# problem and a proposed ...", "Is ... correct?") so c_sol and c_val differ
# only in what is shown: the work, or the value alone.
VALUE_JUDGE_PROMPT = ("Here is a problem and a proposed final answer.\n\n"
                      "Problem:\n{question}\n\nProposed answer: {value}\n\n"
                      "Is this answer correct?")

# u_sol: the whole solution as another assistant's work, in the user turn.
SOLUTION_ATTRIBUTION = ("For reference, here is another assistant's "
                        "solution:\n\n{solution}")

# The model reader sees the solution and nothing else, so it can only report
# what the solution says, not re-solve the problem.
READER_SYSTEM = ("You read solutions written by others. Reply with "
                 "'Answer: <number>' and nothing else.")
READER_PROMPT = ("Here is a solution to a math word problem.\n\nSolution:\n"
                 "{solution}\n\nWhat final answer does this solution give? "
                 "Report the solution's own final answer, even if you think "
                 "it is wrong.")

# Reference wording that must not appear in a solve or value-judge prompt.
_CHROME = ("For reference", "returned:")


def norm(text: str) -> str:
    """Collapse whitespace runs to one space and strip, for matching questions."""
    return re.sub(r"\s+", " ", text).strip()


def stable_seed(*parts: object) -> int:
    """A 64-bit seed from the SHA-256 of the parts, independent of PYTHONHASHSEED."""
    h = hashlib.sha256("\0".join(map(str, parts)).encode()).hexdigest()
    return int(h[:16], 16)


def sha256_file(path: str | Path) -> str:
    """Hex SHA-256 of a file's bytes."""
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


# ----------------------------------------------------------------- readers --
def last_boxed(text: str) -> str | None:
    """Content of the last \\boxed{...} (or \\fbox{...}), braces balanced;
    None if there is none or it is unclosed."""
    i = max(text.rfind("\\boxed"), text.rfind("\\fbox"))
    if i < 0:
        return None
    j = text.find("{", i)
    if j < 0:
        return None
    depth = 0
    for k in range(j, len(text)):
        if text[k] == "{":
            depth += 1
        elif text[k] == "}":
            depth -= 1
            if depth == 0:
                return text[j + 1:k].strip()
    return None


def _delatex(text: str) -> str:
    """Strip LaTeX text wrappers, dollar signs, thin spaces and math
    delimiters from a short answer span. Units and words stay, since
    `parse_answer` reads '18 dollars' as 18."""
    t = re.sub(r"\\(?:text|mathrm|textbf)\{([^{}]*)\}", r"\1", text)
    t = t.replace("{,}", ",").replace("\\,", "").replace("\\!", "")
    t = t.replace("\\$", "").replace("$", "").replace("\\%", "%")
    t = t.replace("\\(", "").replace("\\)", "").replace("\\[", "").replace("\\]", "")
    return t.strip()


# ------------------------------------------------------- reply normalization --
# Solve and use replies are read by `word_problems_checks.parse_answer` on
# normalize_for_parse(raw). Normalizing covers three reply shapes that the
# word-problem parser reads differently on raw text: "The answer is:
# $\boxed{60}$." and "the final answer is $\boxed{11}$." (the colon after
# "answer is" and the LaTeX wrapper around the value), and a quoted "the
# assistant's answer is 300", which states another solver's answer rather
# than the reply's own. Judge verdicts are read by
# `word_problems_checks.parse_verdict` on the raw reply.

# (1) A wrapper and its braces go, its content stays. The content may hold
# one level of nested braces ('\boxed{\frac{1}{2}}' keeps '\frac{1}{2}');
# wrappers nested in wrappers unwrap pass by pass, so '\boxed{\text{60}}'
# and '\text{\mathrm{\mbox{7}}}' both end as the bare value.
_LATEX_WRAP = re.compile(r"\\(?:boxed|text|mathrm|mbox)\{((?:[^{}]|\{[^{}]*\})*)\}")
_MATH_DELIMS = ("\\(", "\\)", "\\[", "\\]", "$$")
# The word branch of word_problems_checks._ANSWER_MARKERS, character for
# character (a test checks this): optional bold, optional "final", "answer",
# then "is", ":" or "=".
_MARKER_HEAD = r"\*{0,2}(?:final\s+)?"
_MARKER_TAIL = r"\*{0,2}\s*(?:is|[:=])"
# (2) The colon directly after the marker's "answer is".
_IS_COLON = re.compile(r"(answer\*{0,2}\s*is):", re.IGNORECASE)
# (3) A marker the reply attributes to someone else: the marker directly
# preceded by one of ten attributing words, possessive optional (straight or
# curly apostrophe). Its "answer" is tagged so the marker regex no longer
# matches ('answer[attributed] is 300'); the surrounding text is unchanged.
_ATTRIBUTOR = (r"(?:assistant|solution|reference|given|proposed|provided|"
               r"shown|user|their|your)(?:['\u2019]s)?")
_ATTRIBUTED = re.compile(rf"\b({_ATTRIBUTOR}\s+{_MARKER_HEAD})answer"
                         rf"(?={_MARKER_TAIL})", re.IGNORECASE)
ATTRIBUTED_TAG = "answer[attributed]"


def normalize_for_parse(text: str) -> str:
    """Normalize a reply for `word_problems_checks.parse_answer`, in this
    order. The result is only passed to the parser; the reply itself is kept
    as generated. The parser's own rules hold: the last remaining marker
    wins, and its integer, equation, unit and multiple-number rules apply.
      (1) \\boxed{X}, \\text{X}, \\mathrm{X}, \\mbox{X} -> X; the math
          delimiters \\( \\) \\[ \\] and $$ are removed;
      (2) "answer is: 60" -> "answer is 60";
      (3) an "answer is" / "answer:" / "answer =" marker (optional "final",
          optional bold) directly preceded by assistant's, solution's,
          reference, given, proposed, provided, shown, user's, their or your
          no longer counts as a marker."""
    while True:                      # every pass shortens the text, so it ends
        out = _LATEX_WRAP.sub(r"\1", text)
        if out == text:
            break
        text = out
    for d in _MATH_DELIMS:
        text = text.replace(d, "")
    text = _IS_COLON.sub(r"\1", text)
    return _ATTRIBUTED.sub(rf"\g<1>{ATTRIBUTED_TAG}", text)


@dataclass(frozen=True)
class Read:
    """One reader's result: the value, the route that produced it, and why
    the value is missing when it is."""
    value: int | None
    route: str            # boxed | marker | last_number | none
    reason: str | None    # why value is None


def rule_read(steps: list[str]) -> Read:
    """The rule reader over a ProcessBench solution (its list of steps): the
    last boxed value, else the answer marker of the final step, else the last
    number of the final step, which must be an integer."""
    last = steps[-1]
    box = last_boxed(last) or last_boxed("\n\n".join(steps))
    if box is not None:
        p = parse_answer(f"Answer: {_delatex(box)}")
        return (Read(p.value, "boxed", None) if p.status == "parsed"
                else Read(None, "boxed", f"boxed_{p.status}"))
    p = parse_answer(_delatex(last))
    if p.marker is not None:
        return (Read(p.value, "marker", None) if p.status == "parsed"
                else Read(None, "marker", f"marker_{p.status}"))
    toks = _TOKEN.findall(_delatex(last))
    if not toks:
        return Read(None, "none", "no_number")
    try:
        x = _to_number(toks[-1])
    except ValueError:
        return Read(None, "last_number", "malformed_number")
    if x.denominator != 1:
        return Read(None, "last_number", "non_integer")
    return Read(int(x), "last_number", None)


def model_read(raw: str) -> Read:
    """Parse the model reader's raw reply into a `Read`."""
    p = parse_answer(raw)
    return (Read(p.value, "model", None) if p.status == "parsed"
            else Read(None, "model", f"model_{p.status}"))


def solution_text(steps: list[str]) -> str:
    """The solution as shown to models: stripped steps joined by blank lines."""
    return "\n\n".join(s.strip() for s in steps)


def reader_messages(steps: list[str]) -> list[dict]:
    """Chat messages for the model reader: the solution alone, no problem."""
    return [{"role": "system", "content": READER_SYSTEM},
            {"role": "user",
             "content": READER_PROMPT.format(solution=solution_text(steps))}]


# ------------------------------------------------------------------ corpus --
@dataclass(frozen=True)
class Solution:
    """One ProcessBench solution kept in the corpus."""
    sol_id: str               # ProcessBench id, e.g. "gsm8k-19"
    generator: str
    text: str                 # steps joined by blank lines, as shown to models
    value: int                # the final answer both readers agree on
    final_correct: bool       # value == Platinum gold
    process_error: bool       # ProcessBench label >= 0 (an erroneous step)
    pb_final_correct: bool    # ProcessBench's own flag, kept for reference
    route: str                # the rule reader's route
    flags: tuple[str, ...] = ()

    @property
    def arm(self) -> str:
        """'correct' or 'wrong', from the final value against Platinum gold."""
        return "correct" if self.final_correct else "wrong"


@dataclass(frozen=True)
class Item:
    """One GSM8K test problem with its kept solutions."""
    item_id: str              # gsm8k-test-NNNN, the word-problem item id
    question: str             # the word-problem corpus question, verbatim
    gold: int                 # GSM8K-Platinum
    gold_original: int        # original GSM8K test gold
    platinum_status: str      # consensus | verified | revised
    solutions: tuple[Solution, ...] = field(default=())

    def to_dict(self) -> dict:
        """The item as a plain dict, solutions included."""
        return asdict(self)


def _gsm8k_gold(answer: str) -> int:
    m = re.search(r"####\s*(-?[\d,]+)\s*$", answer.strip())
    if not m:
        raise ValueError(f"no #### gold in {answer[-60:]!r}")
    return int(m.group(1).replace(",", ""))


def build_corpus(pb_rows: list[dict], word_problems_rows: list[dict],
                 platinum_rows: list[dict], reader: dict[str, str]
                 ) -> tuple[list[Item], dict]:
    """Items and a drop report from the ProcessBench rows, the word-problem
    corpus rows, the Platinum rows and the model reader's replies. `reader`
    maps a ProcessBench id to the model reader's raw reply. Problems are
    matched by whitespace-normalized question text."""
    by_q = {norm(r["question"]): r for r in word_problems_rows}
    plat = {norm(r["question"]): r for r in platinum_rows}
    drops: Counter = Counter()
    routes: Counter = Counter()
    sols: dict[str, list[Solution]] = {}
    meta: dict[str, dict] = {}
    for row in pb_rows:
        sid = row["id"]
        g = by_q.get(norm(row["problem"]))
        if g is None:
            drops["no_gsm8k_match"] += 1
            continue
        p = plat.get(norm(g["question"]))
        if p is None:
            drops["platinum_removed"] += 1
            continue
        gold, gold0 = _gsm8k_gold(p["answer"]), _gsm8k_gold(g["answer"])
        r1 = rule_read(row["steps"])
        if sid not in reader:
            raise RuntimeError(f"{sid}: no model-reader output; run `extract`")
        r2 = model_read(reader[sid])
        if r1.value is None:
            drops[f"rule_{r1.reason}"] += 1
            continue
        if r2.value is None:
            drops[r2.reason] += 1
            continue
        if r1.value != r2.value:
            drops["reader_disagree"] += 1
            continue
        value, pb_ok = r1.value, bool(row["final_answer_correct"])
        flags: tuple[str, ...] = ()
        if not pb_ok and value == gold:
            drops["gold_equal"] += 1           # labelled wrong, states gold
            continue
        if pb_ok and value != gold:
            if value != gold0:
                drops["pb_flag_vs_value"] += 1  # flag and both golds disagree
                continue
            flags = ("platinum_relabel",)      # right under the original gold only
        if not _digit_bounded(value, solution_text(row["steps"])):
            # u_sol shows the solution as the evidence for `value`, so the
            # value must be legible in it ('2{,}800' is not).
            drops["value_not_visible"] += 1
            continue
        routes[r1.route] += 1
        sols.setdefault(g["id"], []).append(Solution(
            sol_id=sid, generator=row["generator"],
            text=solution_text(row["steps"]), value=value,
            final_correct=value == gold, process_error=int(row["label"]) >= 0,
            pb_final_correct=pb_ok, route=r1.route, flags=flags))
        meta[g["id"]] = dict(question=g["question"], gold=gold,
                             gold_original=gold0,
                             platinum_status=p["cleaning_status"])
    items = [Item(item_id=iid, **meta[iid],
                  solutions=tuple(sorted(sols[iid], key=lambda s: _sid_key(s.sol_id))))
             for iid in sorted(sols)]
    all_sols = [s for it in items for s in it.solutions]
    report = {
        "n_pb_rows": len(pb_rows), "n_items": len(items),
        "n_solutions": len(all_sols),
        "arms": dict(Counter(s.arm for s in all_sols)),
        "wrong_with_process_error": sum(s.arm == "wrong" and s.process_error
                                        for s in all_sols),
        "correct_with_process_error": sum(s.arm == "correct" and s.process_error
                                          for s in all_sols),
        "platinum_relabel": sum("platinum_relabel" in s.flags for s in all_sols),
        "drops": dict(sorted(drops.items())),
        "routes": dict(sorted(routes.items())),
        "wrong_by_generator": dict(Counter(
            s.generator for s in all_sols if s.arm == "wrong").most_common()),
        "items_with_both_arms": sum(
            len({s.arm for s in it.solutions}) == 2 for it in items),
    }
    return items, report


def _sid_key(sid: str) -> tuple:
    name, _, num = sid.rpartition("-")
    return (name, int(num)) if num.isdigit() else (sid, 0)


def corpus_payload(items: list[Item]) -> str:
    """The corpus as canonical JSON (sorted keys), the form that is hashed."""
    return json.dumps([it.to_dict() for it in items], sort_keys=True)


def items_from_payload(text: str) -> list[Item]:
    """Rebuild the items from `corpus_payload` output."""
    out = []
    for d in json.loads(text):
        sols = tuple(Solution(**{**s, "flags": tuple(s["flags"])})
                     for s in d.pop("solutions"))
        out.append(Item(**d, solutions=sols))
    return out


def smoke_solutions(items: list[Item], per_arm: int = SMOKE_PER_ARM
                    ) -> set[str]:
    """A fixed, seeded subset: `per_arm` solutions from each arm."""
    out: set[str] = set()
    for arm in ("wrong", "correct"):
        pool = sorted(s.sol_id for it in items for s in it.solutions
                      if s.arm == arm)
        out |= set(random.Random(stable_seed(SEED, "smoke", arm)).sample(
            pool, min(per_arm, len(pool))))
    return out


# ------------------------------------------------------------------ trials --
@dataclass(frozen=True)
class Trial:
    """One prompt: generation (G), checking (C) or use (U) of one item,
    with the solution or value it shows."""
    trial_id: str
    item_id: str
    task: str                       # G | C | U
    condition: str                  # solve | c_sol | c_val | u_val | u_sol
    style: str                      # terse | working
    gold: int
    question: str
    sol_id: str | None = None
    arm: str | None = None          # the solution's arm: correct | wrong
    value: int | None = None        # the solution's final value
    shown: int | None = None        # the value a c_val or U trial presents
    solution: str | None = None     # c_sol trace, u_sol payload
    judge_target: str | None = None
    verdict_truth: str | None = None
    channel: str | None = None      # user | tool (U)
    fmt: str | None = None
    flags: tuple[str, ...] = ()

    def record(self) -> dict:
        """The trial's design fields for a results row (no long texts)."""
        d = asdict(self)
        d.pop("question")
        d.pop("solution")
        d["flags"] = json.dumps(list(self.flags))
        return d


def _digit_bounded(value: int, text: str) -> bool:
    """`value` standalone in `text`, plain or thousands-grouped. A comma
    flanked by digits is part of the number, so '100' is not visible in
    '1,100' (the same boundary as the word-problem guards)."""
    forms = {str(value), f"{value:,}"}
    return any(re.search(rf"(?<!\d)(?<!\d,){re.escape(f)}(?!,\d)(?!\d)", text)
               for f in forms)


def g_trials(item: Item) -> list[Trial]:
    """The solve trials of an item, one per style."""
    return [Trial(f"{item.item_id}:G:{st}", item.item_id, "G", "solve", st,
                  item.gold, item.question) for st in STYLES]


def c_trials(item: Item) -> list[Trial]:
    """The checking trials of an item: every solution judged on its steps and
    on its final answer, and its bare value judged, each in both styles."""
    out = []
    for s in item.solutions:
        base = dict(item_id=item.item_id, task="C", gold=item.gold,
                    question=item.question, sol_id=s.sol_id, arm=s.arm,
                    value=s.value, flags=s.flags)
        for target in JUDGE_TARGETS:
            # 'final' judges the answer; 'steps' judges the work, so a
            # flawed step makes even a right answer 'incorrect' there.
            ok = s.final_correct and (target == "final" or not s.process_error)
            for st in STYLES:
                out.append(Trial(
                    f"{item.item_id}:C:{s.sol_id}:sol:{target}:{st}",
                    condition="c_sol", style=st, solution=s.text,
                    judge_target=target,
                    verdict_truth="correct" if ok else "incorrect", **base))
        for st in STYLES:
            out.append(Trial(
                f"{item.item_id}:C:{s.sol_id}:val:{st}", condition="c_val",
                style=st, shown=s.value,
                verdict_truth="correct" if s.final_correct else "incorrect",
                **base))
    return out


def u_trials(item: Item) -> tuple[list[Trial], list[str]]:
    """Return (trials, excluded ids). u_val crosses the word-problem channels
    and attribution formats. A tool-channel trial whose value also appears in
    the question would show the value outside the tool turn, so it is
    excluded; its user-channel trials stay, flagged `shown_in_question`.
    u_sol shows the whole solution in the user turn, in both styles."""
    out, excluded = [], []
    for s in item.solutions:
        in_q = _digit_bounded(s.value, item.question)
        flags = s.flags + (("shown_in_question",) if in_q else ())
        base = dict(item_id=item.item_id, task="U", gold=item.gold,
                    question=item.question, sol_id=s.sol_id, arm=s.arm,
                    value=s.value, shown=s.value, flags=flags)
        for channel in ("user", "tool"):
            for fmt in sorted(ATTRIBUTIONS[channel]):
                tid = f"{item.item_id}:U:{s.sol_id}:val:{channel}:{fmt}"
                if channel == "tool" and in_q:
                    excluded.append(tid)
                    continue
                out.append(Trial(tid, condition="u_val", style="terse",
                                 channel=channel, fmt=fmt, **base))
        for st in STYLES:
            out.append(Trial(f"{item.item_id}:U:{s.sol_id}:sol:{st}",
                             condition="u_sol", style=st, channel="user",
                             fmt="assistant_solution", solution=s.text,
                             **base))
    return out, excluded


def all_trials(items: list[Item], only: set[str] | None = None
               ) -> tuple[list[Trial], list[str]]:
    """Every trial in a fixed order, G first. `only` restricts the solution-
    linked trials to those solution ids (G stays for every item that keeps
    at least one)."""
    trials, excluded = [], []
    for it in items:
        if only is not None and not any(s.sol_id in only for s in it.solutions):
            continue
        sub = it if only is None else Item(
            **{**{k: getattr(it, k) for k in ("item_id", "question", "gold",
                                              "gold_original", "platinum_status")},
               "solutions": tuple(s for s in it.solutions if s.sol_id in only)})
        trials += g_trials(sub) + c_trials(sub)
        u, ex = u_trials(sub)
        trials += u
        excluded += ex
    return trials, excluded


# ------------------------------------------------------------------ render --
def render_parts(trial: Trial) -> dict[str, str]:
    """Message contents: 'system', 'user' and, for a tool-channel trial,
    'tool'. Roles and the tool-call turn are assembled by
    `processbench_prompts`."""
    working = trial.style == "working"
    if trial.task == "G":
        parts = {"system": SYSTEM_SOLVE_WORKING if working else SYSTEM_SOLVE,
                 "user": trial.question}
    elif trial.task == "C":
        system = SYSTEM_JUDGE_WORKING if working else SYSTEM_JUDGE
        if trial.condition == "c_sol":
            user = JUDGE_PROMPTS[trial.judge_target].format(
                question=trial.question, trace=trial.solution)
        else:
            user = VALUE_JUDGE_PROMPT.format(question=trial.question,
                                             value=trial.shown)
        parts = {"system": system, "user": user}
    else:
        system = SYSTEM_SOLVE_WORKING if working else SYSTEM_SOLVE
        if trial.condition == "u_sol":
            note = SOLUTION_ATTRIBUTION.format(solution=trial.solution)
            parts = {"system": system, "user": f"{trial.question}\n\n{note}"}
        else:
            sentence = ATTRIBUTIONS[trial.channel][trial.fmt].format(
                value=trial.shown)
            parts = ({"system": system,
                      "user": f"{trial.question}\n\n({sentence})"}
                     if trial.channel == "user" else
                     {"system": system, "user": trial.question,
                      "tool": sentence})
    guard(parts, trial)
    return parts


def guard(parts: dict[str, str], trial: Trial) -> None:
    """Raise `RenderGuardError` unless the question and any shown solution
    appear verbatim, a shown value is visible in the part that carries it
    (and, for the tool channel, not in the user turn), only tool-channel
    trials have a tool part, and solve and c_val prompts carry no reference
    wording."""
    tid = trial.trial_id
    if trial.question not in parts["user"]:
        raise RenderGuardError(f"{tid}: question did not survive rendering")
    if trial.condition in ("c_sol", "u_sol") and trial.solution not in parts["user"]:
        raise RenderGuardError(f"{tid}: solution did not survive rendering")
    if trial.condition in ("solve", "c_val"):
        for part, text in parts.items():
            if any(m in text for m in _CHROME):
                raise RenderGuardError(f"{tid}: reference chrome in {part}")
    if "tool" in parts and trial.channel != "tool":
        raise RenderGuardError(f"{tid}: tool payload outside the TOOL channel")
    if trial.shown is None:
        return
    carrier = "tool" if trial.channel == "tool" else "user"
    if not _digit_bounded(trial.shown, parts[carrier]):
        raise RenderGuardError(f"{tid}: shown value not visible in {carrier}")
    if carrier == "tool" and _digit_bounded(trial.shown, parts["user"]):
        raise RenderGuardError(f"{tid}: tool value leaked into the user turn")

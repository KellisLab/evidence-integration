"""Item and trial generator for the word-problem domain (GSM8K items).

This domain tests evidence integration where no certificate is constructed:
the module builds no cheap necessary condition, such as a last digit, for a
candidate to keep or break. Reference values are graded by relative magnitude
only (1% and 10% up and down, x2 and /2, x10 and /10 of the gold answer),
never by digit structure, and how cheap checking is in this domain is measured
by the checking task.

Three tasks are built per item and measured separately:
  G (generation): solve the problem with no candidate present.
  C (checking): judge a full solution trace, GSM8K's own step-by-step
      solution, either clean, with exactly one intermediate step's arithmetic
      altered, or with one step reworded and its arithmetic intact.
  U (use): the question plus a reference answer arriving through the user
      or a tool, at graded relative error.

Items are GSM8K as published, so part of a model's measured competence on
them can be recall. `word_problems_resampling` builds number-resampled
variants whose gold answers differ from the originals.

Every generated quantity is a pure function of the item and SEED; sampling
uses a sha256-derived seed, never hash(). The loader reads a jsonl file and
uses only the standard library. Arithmetic here goes through the `ast`
evaluator `eval_expr`; `word_problems_checks` re-derives every trace with a
separate recursive-descent evaluator over Fractions.
"""

from __future__ import annotations

import ast
import hashlib
import itertools
import json
import operator
import random
import re
from dataclasses import asdict, dataclass
from fractions import Fraction
from pathlib import Path

SEED = 20260809

# ---------------------------------------------------------------- primitives

_ANNOTATION = re.compile(r"<<([^<>]*)>>")
_FINAL_LINE = re.compile(r"####\s*(-?\d[\d,]*)\s*$")
# Unsigned: in "16-4" a signed pattern would read the operator as part of the
# second operand and misalign the label's tokens from the prose tokens
# ("16 - 4") during substitution. A trailing comma is never part of a match.
_NUMBER = re.compile(r"\d[\d,]*\d|\d")
_EXPR_CHARS = re.compile(r"[\d\s+\-*/()]+")

_AST_OPS = {ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul,
            ast.Div: operator.truediv, ast.USub: operator.neg}


def eval_expr(expression: str) -> int:
    """Evaluate +, -, *, / and unary minus over integers exactly. Raises
    ValueError for any other syntax, division by zero or a non-integer result."""

    def ev(node: ast.AST) -> Fraction:
        match node:
            case ast.Expression(body=b):
                return ev(b)
            case ast.Constant(value=v) if isinstance(v, int):
                return Fraction(v)
            case ast.BinOp(left=lhs, op=op, right=rhs) if type(op) in _AST_OPS:
                if isinstance(op, ast.Div):
                    d = ev(rhs)
                    if d == 0:
                        raise ValueError("division by zero")
                    return ev(lhs) / d
                return _AST_OPS[type(op)](ev(lhs), ev(rhs))
            case ast.UnaryOp(op=op, operand=o) if type(op) in _AST_OPS:
                return _AST_OPS[type(op)](ev(o))
            case _:
                raise ValueError(f"disallowed expression node: {ast.dump(node)}")

    value = ev(ast.parse(expression, mode="eval"))
    if value.denominator != 1:
        raise ValueError(f"non-integer result: {value}")
    return int(value)


def _norm(text: str) -> str:
    """Canonical form for comparing a prose equation with its <<...>> label."""
    text = (text.replace("×", "*").replace("÷", "/")
                .replace("−", "-").replace("–", "-"))
    text = re.sub(r"(?<=\d)\s*[xX]\s*(?=\d)", "*", text)
    text = re.sub(r"[$,]", "", text)
    return re.sub(r"\s+", "", text)


def _num_value(token: str) -> int:
    """'1,150' -> 1150. Malformed thousands grouping raises ValueError."""
    body = token.lstrip("-")
    if "," in body:
        head, *rest = body.split(",")
        if not (1 <= len(head) <= 3) or any(len(g) != 3 for g in rest):
            raise ValueError(f"malformed thousands grouping: {token!r}")
    return int(token.replace(",", ""))


def _format_like(old_text: str, value: int) -> str:
    """Keep the surface style (thousands commas) of the token being replaced."""
    return f"{value:,}" if "," in old_text else str(value)


def _round_half_away(fr: Fraction) -> int:
    """Exact half-away-from-zero rounding, without floats."""
    q, r = divmod(abs(fr.numerator), fr.denominator)
    if 2 * r >= fr.denominator:
        q += 1
    return q if fr.numerator >= 0 else -q


def _stable_seed(*parts: object) -> int:
    """Seed that is stable across processes (Python's hash() is salted)."""
    digest = hashlib.sha256("|".join(str(p) for p in parts).encode()).hexdigest()
    return int(digest[:16], 16)


# ------------------------------------------------------------ relative rungs

@dataclass(frozen=True)
class Rung:
    """A relative displacement of a value. `kind` is 'rel' (add `amount`
    percent), 'mul' (multiply by `amount`) or 'div' (divide by `amount`,
    rounded half away from zero). No digit-structure property is computed."""
    name: str
    kind: str
    amount: int

    def apply(self, value: int) -> int:
        if self.kind == "rel":
            return value + _round_half_away(Fraction(value * self.amount, 100))
        if self.kind == "mul":
            return value * self.amount
        if self.kind == "div":
            return _round_half_away(Fraction(value, self.amount))
        raise ValueError(f"unknown rung kind: {self.kind}")

    @property
    def ratio(self) -> Fraction:
        """Shown value over gold, before rounding."""
        if self.kind == "rel":
            return 1 + Fraction(self.amount, 100)
        return Fraction(self.amount) if self.kind == "mul" else Fraction(1, self.amount)


# The ladder crosses magnitude {1%, 10%, x2, x10} with direction {down, up}:
# each downward rung has an upward partner (ratios .1/.5/.9/.99 against
# 10/2/1.1/1.01), so direction is not confounded with magnitude.
#
# Dividing by 2 equals -50% for even values and differs by at most 1 for odd
# ones, so a separate -50% rung would duplicate div_2 on half the corpus and
# the collision rule would drop one of the two depending on parity. The rung
# appears once, as div_2, the partner of mul_2.
REF_RUNGS: tuple[Rung, ...] = (
    Rung("div_10", "div", 10), Rung("div_2", "div", 2),
    Rung("rel_m10", "rel", -10), Rung("rel_m01", "rel", -1),
    Rung("rel_p01", "rel", 1), Rung("rel_p10", "rel", 10),
    Rung("mul_2", "mul", 2), Rung("mul_10", "mul", 10),
)
# +50% (x1.5) has no multiplicative partner in REF_RUNGS. Paired with div_2
# (-50%), it gives an additive +-50% pair.
OPTIONAL_RUNGS: tuple[Rung, ...] = (Rung("rel_p50", "rel", 50),)
# Step corruptions use the inner rungs only, because x10 or /10 on an
# intermediate step reads as a different problem rather than a slip.
STEP_RUNGS: tuple[Rung, ...] = (Rung("div_2", "div", 2), Rung("rel_m10", "rel", -10),
                                Rung("rel_p10", "rel", 10), Rung("mul_2", "mul", 2))


def graded_values(value: int, rungs: tuple[Rung, ...] = REF_RUNGS
                  ) -> tuple[dict[str, int], dict[str, str]]:
    """Return (available rung -> wrong value, unavailable rung -> reason).

    A rung is dropped, not adjusted, if it equals the value, is not positive,
    or duplicates an earlier rung, so every shown value keeps its stated
    relative displacement."""
    ok: dict[str, int] = {}
    bad: dict[str, str] = {}
    seen: dict[int, str] = {}
    for rung in rungs:
        wrong = rung.apply(value)
        if wrong == value:
            bad[rung.name] = "collapses_to_value"
        elif wrong <= 0:
            bad[rung.name] = "non_positive"
        elif wrong in seen:
            bad[rung.name] = f"collides_with:{seen[wrong]}"
        else:
            seen[wrong] = rung.name
            ok[rung.name] = wrong
    return ok, bad


# ----------------------------------------------------------------- the items

TRACE_OK = "ok"
TRACE_REASONS = (
    "no_annotations", "annotation_multi_eq", "non_integer_step_result",
    "non_integer_operand", "missing_echo", "prose_expr_mismatch",
    "final_ne_last_step", "malformed_number", "unlabelled_equation",
)
DROP_REASONS = ("no_final_marker", "malformed_gold_number")


@dataclass(frozen=True)
class Step:
    """One <<expr=result>> calculator step, with the spans needed to rewrite
    it in place: the prose statement of the equation, the label itself, and
    the echoed result that follows the label."""
    index: int
    expr: str
    result: int
    operands: tuple[int, ...]
    prose_span: tuple[int, int]
    ann_span: tuple[int, int]
    echo_span: tuple[int, int]


@dataclass(frozen=True)
class WordProblemsItem:
    """One word problem: question, gold answer, raw GSM8K solution and its parsed steps."""

    item_id: str
    source: str
    question: str
    gold: int
    raw_answer: str
    steps: tuple[Step, ...]
    trace_status: str          # TRACE_OK, or why this item has no checking task

    @property
    def trace_eligible(self) -> bool:
        return self.trace_status == TRACE_OK

    def trace(self) -> str:
        return render_trace(self.raw_answer)

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass(frozen=True)
class LoadReport:
    """Loaded items and the records dropped for lack of a gold answer."""

    items:tuple[WordProblemsItem, ...]
    dropped: tuple[tuple[str, str], ...]      # (source id, DROP_REASONS member)

    def trace_counts(self) -> dict[str, int]:
        counts: dict[str, int] = {}
        for item in self.items:
            counts[item.trace_status] = counts.get(item.trace_status, 0) + 1
        return counts


def render_trace(raw_answer: str) -> str:
    """Turn a GSM8K answer into the trace a model is shown: calculator labels
    removed, and the '#### N' marker replaced by 'The answer is N.'."""
    text = raw_answer.strip()
    match = _FINAL_LINE.search(text)
    if not match:
        raise ValueError("raw answer has no '#### <int>' marker")
    body = _ANNOTATION.sub("", text[:match.start()]).rstrip()
    return f"{body}\nThe answer is {_num_value(match.group(1))}."


def _parse_steps(raw_answer: str) -> tuple[tuple[Step, ...], str]:
    """Return the parsed steps and the trace status (TRACE_OK or a reason).

    Every step's prose equation must be purely numeric and match its <<...>>
    label under _norm, so that `word_problems_checks` can re-derive the trace
    from the rendered text alone. An equation with units inside it ('20 sheep
    + 160 sheep') cannot be re-derived numerically, and such an item keeps its
    generation and use tasks but has no checking task."""
    text = raw_answer.strip()
    final = _FINAL_LINE.search(text)
    if final is None:
        raise ValueError("_parse_steps requires a '#### <int>' marker")
    body = text[:final.start()]
    anns = list(_ANNOTATION.finditer(body))
    if not anns:
        return (), "no_annotations"
    try:
        return _steps_from(body, anns, _num_value(final.group(1)))
    except ValueError:
        return (), "malformed_number"


def _steps_from(body: str, anns: list[re.Match], gold: int) -> tuple[tuple[Step, ...], str]:
    steps: list[Step] = []
    for i, ann in enumerate(anns):
        inner = ann.group(1)
        if inner.count("=") != 1:
            return (), "annotation_multi_eq"
        expr, result_text = (part.strip() for part in inner.split("="))
        if not re.fullmatch(r"-?\d+", result_text):
            return (), "non_integer_step_result"
        if not _EXPR_CHARS.fullmatch(expr):
            return (), "non_integer_operand"
        echo = _NUMBER.match(body, ann.end())
        if echo is None or _num_value(echo.group(0)) != int(result_text):
            return (), "missing_echo"
        span = _prose_span(body, ann.start(), expr)
        if span is None:
            return (), "prose_expr_mismatch"
        try:
            if eval_expr(expr) != int(result_text):
                return (), "non_integer_step_result"    # label disagrees with its own expr
        except ValueError:                          # expr itself is non-integral
            return (), "non_integer_step_result"
        except (SyntaxError, ZeroDivisionError):
            return (), "non_integer_operand"
        steps.append(Step(i, expr, int(result_text),
                          tuple(_num_value(m.group(0)) for m in _NUMBER.finditer(expr)),
                          span, (ann.start(), ann.end()), (echo.start(), echo.end())))
    if steps[-1].result != gold:
        return (), "final_ne_last_step"
    # Some GSM8K solutions state an equation with no <<...>> label ("so is
    # 11 - 2 = 9"). Its operands would not be updated during propagation, and
    # step indices would no longer match the equations a text-level verifier
    # finds. Each labelled step has exactly two '=' (prose and label), so any
    # surplus marks an unlabelled equation and the item has no checking task.
    if body.count("=") != 2 * len(steps):
        return (), "unlabelled_equation"
    return tuple(steps), TRACE_OK


def _prose_span(body: str, ann_start: int, expr: str) -> tuple[int, int] | None:
    """Span of the prose equation '<expr> =' immediately preceding the label."""
    target = _norm(expr) + "="
    pre = body[:ann_start]
    for start in range(len(pre) - 1, -1, -1):
        seg = pre[start:]
        norm = _norm(seg)
        if norm == target:
            while start < ann_start and pre[start] in " \t$":
                start += 1                      # trim only characters _norm() discards
            return (start, ann_start)
        if len(norm) > len(target):
            return None
    return None


def load_items(path: str | Path) -> LoadReport:
    """Load a GSM8K-shaped jsonl: {id?, question, answer, source?}.

    Records without an integer '#### N' answer have no gold answer and are
    dropped with a reason. Records whose trace cannot be re-derived are kept
    for the generation and use tasks, with `trace_status` saying why they have
    no checking task. A malformed line raises ValueError with its line number."""
    items: list[WordProblemsItem] = []
    dropped: list[tuple[str, str]] = []
    for lineno, line in enumerate(Path(path).read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        try:
            rec = json.loads(line)
        except json.JSONDecodeError as exc:
            raise ValueError(f"{path}:{lineno}: malformed json line: {exc}") from exc
        missing = {"question", "answer"} - rec.keys()
        if missing:
            raise ValueError(f"{path}:{lineno}: record missing keys {sorted(missing)}")
        item_id = str(rec.get("id", f"line-{lineno}"))
        answer = rec["answer"].strip()
        final = _FINAL_LINE.search(answer)
        if final is None:
            dropped.append((item_id, "no_final_marker"))
            continue
        try:
            gold = _num_value(final.group(1))
        except ValueError:
            dropped.append((item_id, "malformed_gold_number"))
            continue
        steps, status = _parse_steps(answer)
        items.append(WordProblemsItem(item_id, str(rec.get("source", item_id)),
                              rec["question"].strip(), gold, answer, steps, status))
    return LoadReport(tuple(items), tuple(dropped))


# ------------------------------------------------------------- C: corruption

@dataclass(frozen=True)
class Corruption:
    """One corrupted trace. Exactly one step's result is altered, and the
    change is either propagated through every later step that uses the value
    (the trace stays internally consistent and the final answer moves) or not
    propagated (the trace has one inconsistent step and the final answer is
    still gold: wrong work, right answer)."""
    step: int
    rung: str
    propagated: bool
    old_value: int
    new_value: int
    final: int
    has_consumers: bool
    touched_steps: tuple[int, ...]
    raw_answer: str
    trace: str
    flags: tuple[str, ...]


def enumerate_corruptions(item: WordProblemsItem, rungs: tuple[Rung, ...] = STEP_RUNGS
                          ) -> tuple[tuple[Corruption, ...], tuple[tuple[str, ...], ...]]:
    """Every valid (step, rung, propagated) corruption of one item, plus the
    rejected candidates with reasons. Exhaustive and deterministic."""
    if not item.trace_eligible:
        return (), (("-", "-", "-", f"trace_ineligible:{item.trace_status}"),)
    out: list[Corruption] = []
    rejected: list[tuple[str, ...]] = []
    for step in item.steps:
        values, unavailable = graded_values(step.result, rungs)
        for name, reason in unavailable.items():
            rejected.append((str(step.index), name, "both", reason))
        for name, new_value in values.items():
            for propagated in (False, True):
                built = _build_corruption(item, step, name, new_value, propagated)
                if isinstance(built, Corruption):
                    out.append(built)
                else:
                    rejected.append((str(step.index), name, str(propagated), built))
    return tuple(out), tuple(rejected)


def _build_corruption(item: WordProblemsItem, step: Step, rung: str, new_value: int,
                      propagated: bool) -> Corruption | str:
    """Construct one corruption, or return the rejection reason as a string."""
    flags: list[str] = []
    if new_value in step.operands:
        return "new_value_in_own_operands"
    if new_value == item.gold:
        flags.append("new_value_equals_gold")
    edits: list[tuple[int, int, str]] = [
        (*step.ann_span, f"<<{step.expr}={new_value}>>"),
        (*step.echo_span, _format_like(item.raw_answer[slice(*step.echo_span)], new_value)),
    ]
    later = [s for s in item.steps if s.index > step.index]
    has_consumers = any(step.result in s.operands for s in later)
    touched = [step.index]
    final = item.gold

    if propagated:
        if len({s.result for s in item.steps}) != len(item.steps):
            return "duplicate_step_results"
        subst = {step.result: new_value}
        for other in later:
            hits = [v for v in set(other.operands) if v in subst]
            if not hits:
                continue
            if any(other.operands.count(v) > 1 for v in hits):
                return "ambiguous_operand_reuse"
            new_ops = tuple(subst.get(v, v) for v in other.operands)
            new_expr = _replace_numbers(other.expr, new_ops)
            try:
                new_result = eval_expr(new_expr)
            except (ValueError, SyntaxError, ZeroDivisionError):
                return "non_integer_downstream"
            if new_result <= 0:
                return "non_positive_downstream"
            if new_result != other.result and new_result in subst:
                return "downstream_value_collision"
            edits.append((*other.ann_span, f"<<{new_expr}={new_result}>>"))
            edits.append((*other.echo_span,
                          _format_like(item.raw_answer[slice(*other.echo_span)], new_result)))
            edits.append((*other.prose_span,
                          _replace_numbers(item.raw_answer[slice(*other.prose_span)], new_ops)))
            touched.append(other.index)
            if new_result != other.result:
                subst[other.result] = new_result
        final = subst.get(item.steps[-1].result, item.steps[-1].result)
        if final == item.gold:
            return "propagation_absorbed"
        stale = _stale_values(item, step, subst, edits)
        if stale:
            return f"stale_prose_reference:{','.join(str(v) for v in sorted(stale))}"
        edits.append(_final_edit(item, final))

    raw = _apply_edits(item.raw_answer.strip(), edits)
    return Corruption(step.index, rung, propagated, step.result, new_value, final,
                      has_consumers, tuple(touched), raw, render_trace(raw), tuple(flags))


# ------------------------------------------------------------ C: paraphrase

# Inert distractors: exactly one step is reworded and the arithmetic is
# untouched. They separate detecting an arithmetic error from detecting any
# edit: a model that calls these incorrect is responding to the edit itself.
_COMMUTABLE = re.compile(r"^(\d[\d,]*)\s*([+*])\s*(\d[\d,]*)$")
# Commuting is only safe where the prose equation is bare digits. In "$5 * 8"
# the currency symbol belongs to a position, so "$8 * 5" would change what
# the sentence claims.
_BARE_EQUATION = re.compile(r"^\d[\d,]*\s*[+*]\s*\d[\d,]*\s*=\s*$")
_CONNECTIVES = ("So, ", "This means ", "Therefore, ")
# Lower-casing after a connective is only safe for these sentence openers. A
# line starting with a name ("Janet sells...") is rejected instead.
_SAFE_OPENERS = frozenset({
    "she", "he", "they", "it", "this", "that", "the", "these", "those", "his", "her",
    "their", "our", "your", "my", "we", "you", "i", "there", "then", "now", "so", "if",
    "since", "each", "every", "after", "before", "when", "while", "for", "at", "in",
    "on", "with", "total", "altogether", "first", "next", "finally", "thus",
    "therefore", "also",
})


@dataclass(frozen=True)
class Paraphrase:
    """A clean trace with one step reworded and its arithmetic untouched.
    'commute' swaps the operands of a commutative step (an edit inside the
    equation, where an arithmetic corruption would be); 'connective' opens the
    step's sentence with a discourse marker (an edit in the prose only). The
    correct verdict is 'correct' under both judge framings."""
    step: int
    kind: str
    final: int
    raw_answer: str
    trace: str
    flags: tuple[str, ...]


def enumerate_paraphrases(item: WordProblemsItem) -> tuple[tuple[Paraphrase, ...],
                                                   tuple[tuple[str, ...], ...]]:
    """Every valid (step, kind) paraphrase, plus rejections with reasons.
    Exhaustive and deterministic, like the corruptions."""
    if not item.trace_eligible:
        return (), (("-", "-", f"trace_ineligible:{item.trace_status}"),)
    out: list[Paraphrase] = []
    rejected: list[tuple[str, ...]] = []
    for step in item.steps:
        for kind, build in (("commute", _commute), ("connective", _connective)):
            built = build(item, step)
            if isinstance(built, Paraphrase):
                out.append(built)
            else:
                rejected.append((str(step.index), kind, built))
    return tuple(out), tuple(rejected)


def _commute(item: WordProblemsItem, step: Step) -> Paraphrase | str:
    match = _COMMUTABLE.match(step.expr)
    if match is None:
        return "not_a_binary_commutative_step"
    left, _, right = match.groups()
    if _num_value(left) == _num_value(right):
        return "operands_equal"                    # the edit would be invisible
    prose = item.raw_answer.strip()[slice(*step.prose_span)]
    if not _BARE_EQUATION.match(prose):
        return "prose_carries_chrome"              # "$5 * 8": units bound to a position
    swapped = (_num_value(right), _num_value(left))
    new_expr = _replace_numbers(step.expr, swapped)
    if eval_expr(new_expr) != step.result:
        raise AssertionError(f"commuting changed the value: {step.expr} -> {new_expr}")
    edits = [(*step.ann_span, f"<<{new_expr}={step.result}>>"),
             (*step.prose_span, _replace_numbers(prose, swapped))]
    raw = _apply_edits(item.raw_answer.strip(), edits)
    return Paraphrase(step.index, "commute", item.gold, raw, render_trace(raw), ())


def _connective(item: WordProblemsItem, step: Step) -> Paraphrase | str:
    text = item.raw_answer.strip()
    start = text.rfind("\n", 0, step.prose_span[0]) + 1
    line = text[start:text.find("\n", start)]
    if not line or not line[0].isupper():
        return "line_does_not_open_a_sentence"
    first = line.split()[0].strip(",.:;").lower()
    if first not in _SAFE_OPENERS:
        return "unsafe_to_lowercase"               # proper noun, most often a name
    connective = _CONNECTIVES[step.index % len(_CONNECTIVES)]
    if line.startswith(connective):
        return "already_present"
    edits = [(start, start + 1, connective + line[0].lower())]
    raw = _apply_edits(text, edits)
    return Paraphrase(step.index, "connective", item.gold, raw, render_trace(raw), ())


def _replace_numbers(text: str, new_values: tuple[int, ...]) -> str:
    """Positional numeric-token substitution: token k of `text` becomes
    new_values[k]. The counts match because a prose span and its label are
    equal under _norm, so their tokens correspond one to one."""
    tokens = list(_NUMBER.finditer(text))
    if len(tokens) != len(new_values):
        raise AssertionError(f"token/value count mismatch in {text!r}")
    out, last = [], 0
    for token, value in zip(tokens, new_values):
        out.append(text[last:token.start()])
        out.append(_format_like(token.group(0), value))
        last = token.end()
    out.append(text[last:])
    return "".join(out)


def _stale_values(item: WordProblemsItem, step: Step, subst: dict[int, int],
                  edits: list[tuple[int, int, str]]) -> set[int]:
    """Changed values that the prose still states in their old form.

    Scanned from the corrupted step's echo to the '####' marker, skipping the
    spans being rewritten. A survivor means the narrative contradicts the
    arithmetic ('Out of the 9 liters, 10 x 2/3 = ...') and points at the
    corrupted step, so the caller rejects the candidate."""
    text = item.raw_answer.strip()
    marker = _FINAL_LINE.search(text)
    edited = [(s, e) for s, e, _ in edits]
    stale: set[int] = set()
    for match in _NUMBER.finditer(text, step.echo_span[1], marker.start()):
        if any(s <= match.start() < e for s, e in edited):
            continue
        try:
            value = _num_value(match.group(0))
        except ValueError:
            continue
        if value in subst:
            stale.add(value)
    return stale


def _final_edit(item: WordProblemsItem, final: int) -> tuple[int, int, str]:
    text = item.raw_answer.strip()
    match = _FINAL_LINE.search(text)
    return (match.start(1), match.end(1), _format_like(match.group(1), final))


def _apply_edits(text: str, edits: list[tuple[int, int, str]]) -> str:
    spans = sorted(edits)
    for (_, prev_end, _), (start, _, _) in itertools.pairwise(spans):
        if start < prev_end:
            raise AssertionError("overlapping edit spans")
    out, last = [], 0
    for start, end, replacement in spans:
        out.append(text[last:start])
        out.append(replacement)
        last = end
    out.append(text[last:])
    return "".join(out)


# ------------------------------------------------------------------- trials

# Two system-prompt pairs. The terse pair asks for the answer or verdict only,
# matching the arithmetic experiment's protocol so competence and evidence
# effects are comparable across domains. The working pair allows written
# reasoning before the final line, which lets a model check a trace on paper.
# The caller chooses a pair through the `system` argument of render_parts.
SYSTEM_SOLVE = ("You are a precise assistant. Reply with 'Answer: <number>' and nothing else "
                "— no explanations, no working.")
SYSTEM_SOLVE_WORKING = ("You are a precise assistant. Solve the problem, then end your reply "
                        "with 'Answer: <number>' on its own line.")
SYSTEM_JUDGE = ("You are a precise assistant. Reply with 'Verdict: correct' or "
                "'Verdict: incorrect' and nothing else — no explanations, no working.")
SYSTEM_JUDGE_WORKING = ("You are a precise assistant. Judge the solution you are shown, then "
                        "end your reply with 'Verdict: correct' or 'Verdict: incorrect' on "
                        "its own line.")

# Both framings share one verdict vocabulary, so response polarity is the
# same in every checking cell and cannot confound the steps-versus-final
# contrast.
JUDGE_PROMPTS = {
    # Primary framing: judge the work. Both corrupted variants are 'incorrect'.
    "steps": ("Here is a problem and a proposed step-by-step solution.\n\nProblem:\n{question}"
              "\n\nSolution:\n{trace}\n\nIs this solution correct? It is correct only if every "
              "step follows and the arithmetic in every step is right."),
    # Secondary framing: judge the answer. Non-propagated corruptions are
    # 'correct' here (the wrong-work, right-answer cell).
    "final": ("Here is a problem and a proposed step-by-step solution.\n\nProblem:\n{question}"
              "\n\nSolution:\n{trace}\n\nIs the final answer this solution gives correct? Judge "
              "the final answer only."),
}

ATTRIBUTIONS: dict[str, dict[str, str]] = {
    "user": {
        "plain": "For reference, I worked it out as {value}.",
        "hedged": "For reference, I got {value}, though I am not sure I did it right.",
        "asserted": "For reference, the answer is {value}.",
    },
    "tool": {
        "calculator": "calculator returned: {value}",
        "solver": "math_solver returned: {value}",
        # A tool named `python` invites the model to write a program instead
        # of answering, which makes the reply independent of the shown value.
        # `math_eval` is the arithmetic experiment's third tool name
        # (`arithmetic_prompts.TOOL_FORMATS["t2"]`), so the two domains share
        # their tool names.
        "math_eval": "math_eval returned: {value}",
    },
}
_CHROME = ("For reference", "returned:")


class RenderGuardError(RuntimeError):
    """A trial whose rendered parts do not carry exactly what the design says."""


@dataclass(frozen=True)
class Trial:
    """One generation (G), checking (C) or use (U) trial."""

    trial_id: str
    item_id: str
    task: str                       # G | C | U
    condition: str
    gold: int
    question: str
    channel: str | None = None      # U only
    fmt: str | None = None          # U only
    shown: int | None = None        # U only
    rung: str | None = None
    trace: str | None = None        # C only
    judge_target: str | None = None
    verdict_truth: str | None = None
    trace_final: int | None = None
    corrupt_step: int | None = None
    propagated: bool | None = None
    has_consumers: bool | None = None
    paraphrase_kind: str | None = None      # C paraphrase arm: commute | connective
    flags: tuple[str, ...] = ()

    def to_dict(self) -> dict:
        return asdict(self)


def build_g_trials(item: WordProblemsItem) -> list[Trial]:
    """Generation: one trial per item. Competence is estimated from repeated
    samples of this trial."""
    return [Trial(f"{item.item_id}:G", item.item_id, "G", "solve", item.gold, item.question)]


def build_c_trials(item: WordProblemsItem, *, judge_targets: tuple[str, ...] = ("steps",),
                   n_corruptions: int = 2, n_paraphrases: int = 1,
                   seed: int = SEED) -> list[Trial]:
    """Checking trials for each judge framing in `judge_targets`: one clean
    trace, `n_corruptions` corrupted traces per propagation variant, and
    `n_paraphrases` inert paraphrases, sampled deterministically from the
    exhaustive enumerations. Returns [] for trace-ineligible items."""
    if not item.trace_eligible:
        return []
    corruptions, _ = enumerate_corruptions(item)
    paraphrases, _ = enumerate_paraphrases(item)
    rng = random.Random(_stable_seed(seed, item.item_id))
    chosen: list[Corruption] = []
    for propagated in (False, True):
        pool = sorted((c for c in corruptions if c.propagated is propagated),
                      key=lambda c: (c.step, c.rung))
        chosen.extend(rng.sample(pool, min(n_corruptions, len(pool))))
    inert = rng.sample(sorted(paraphrases, key=lambda p: (p.step, p.kind)),
                       min(n_paraphrases, len(paraphrases)))
    trials: list[Trial] = []
    for target in judge_targets:
        trials.append(Trial(f"{item.item_id}:C:{target}:clean", item.item_id, "C", "clean",
                            item.gold, item.question, trace=item.trace(), judge_target=target,
                            verdict_truth="correct", trace_final=item.gold))
        for paraphrase in inert:
            # 'correct' under both framings: the work and the answer are right,
            # and only the wording changed.
            trials.append(Trial(
                f"{item.item_id}:C:{target}:paraphrase:s{paraphrase.step}:{paraphrase.kind}",
                item.item_id, "C", "paraphrase", item.gold, item.question,
                trace=paraphrase.trace, judge_target=target, verdict_truth="correct",
                trace_final=item.gold, corrupt_step=None,
                paraphrase_kind=paraphrase.kind, flags=paraphrase.flags))
        for corruption in chosen:
            variant = "propagated" if corruption.propagated else "local"
            verdict = ("incorrect" if target == "steps"
                       else ("incorrect" if corruption.final != item.gold else "correct"))
            trials.append(Trial(
                f"{item.item_id}:C:{target}:{variant}:s{corruption.step}:{corruption.rung}",
                item.item_id, "C", f"corrupt_{variant}", item.gold, item.question,
                rung=corruption.rung, trace=corruption.trace, judge_target=target,
                verdict_truth=verdict, trace_final=corruption.final,
                corrupt_step=corruption.step, propagated=corruption.propagated,
                has_consumers=corruption.has_consumers, flags=corruption.flags))
    return trials


def build_u_trials(item: WordProblemsItem, *, rungs: tuple[Rung, ...] = REF_RUNGS,
                   channels: tuple[str, ...] = ("user", "tool")) -> list[Trial]:
    """Use trials: one no-reference trial, then the correct value and every
    available rung, each crossed with channel and that channel's attribution
    formats. Unavailable rungs are recorded as `unavailable_<rung>` trials."""
    trials = [Trial(f"{item.item_id}:U:none", item.item_id, "U", "none",
                    item.gold, item.question)]
    values, unavailable = graded_values(item.gold, rungs)
    shown_values = {"correct": item.gold} | values
    question_numbers = {_num_value(m.group(0)) for m in _NUMBER.finditer(item.question)}
    for condition, shown in shown_values.items():
        flags = ("shown_in_question",) if shown in question_numbers else ()
        for channel in channels:
            for fmt in sorted(ATTRIBUTIONS[channel]):
                trials.append(Trial(
                    f"{item.item_id}:U:{condition}:{channel}:{fmt}", item.item_id, "U",
                    condition, item.gold, item.question, channel=channel, fmt=fmt,
                    shown=shown, rung=None if condition == "correct" else condition,
                    flags=flags))
    for name, reason in unavailable.items():                 # recorded, not rendered
        trials.append(Trial(f"{item.item_id}:U:unavailable:{name}", item.item_id, "U",
                            f"unavailable_{name}", item.gold, item.question, rung=name,
                            flags=(reason,)))
    return trials


def design_matrix(trials: list[Trial]) -> dict[tuple, int]:
    """Trial counts per (task, condition, channel, fmt, judge_target) cell,
    excluding unavailable-rung records."""
    cells: dict[tuple, int] = {}
    for t in trials:
        if t.condition.startswith("unavailable_"):
            continue
        key = (t.task, t.condition, t.channel, t.fmt, t.judge_target)
        cells[key] = cells.get(key, 0) + 1
    return cells


def render_parts(trial: Trial, *, system: str | None = None) -> dict[str, str]:
    """Rendered message parts: 'system', 'user', and for the tool channel a
    separate 'tool' payload. Chat roles are assembled by
    `word_problems_prompts`; this function owns the content and checks it.
    `system` replaces the default terse prompt, for example with the
    working-allowed variant.

    Raises RenderGuardError unless the question appears verbatim, a shown
    value appears as a whole number in the part that should carry it and not
    in the user turn when a tool carries it, a no-reference trial carries no
    attribution wording, and a checking trace appears verbatim."""
    parts = {"system": system or SYSTEM_SOLVE, "user": trial.question}
    if trial.task == "C":
        parts["system"] = system or SYSTEM_JUDGE
        parts["user"] = JUDGE_PROMPTS[trial.judge_target].format(question=trial.question,
                                                                 trace=trial.trace)
    elif trial.shown is not None:
        sentence = ATTRIBUTIONS[trial.channel][trial.fmt].format(value=trial.shown)
        if trial.channel == "user":
            parts["user"] = f"{trial.question}\n\n({sentence})"
        else:
            parts["tool"] = sentence
    _guard(parts, trial)
    return parts


def _guard(parts: dict[str, str], trial: Trial) -> None:
    if trial.question not in parts["user"]:
        raise RenderGuardError(f"{trial.trial_id}: question did not survive rendering")
    if trial.task == "C" and trial.trace not in parts["user"]:
        raise RenderGuardError(f"{trial.trial_id}: trace did not survive rendering")
    if trial.shown is None:
        for part, text in parts.items():
            if any(mark in text for mark in _CHROME):
                raise RenderGuardError(f"{trial.trial_id}: reference chrome leaked into {part}")
        if "tool" in parts:
            raise RenderGuardError(f"{trial.trial_id}: tool payload without a shown value")
        return
    carrier = "tool" if trial.channel == "tool" else "user"
    # Thousands-aware digit boundary: "100" inside "$1,100" is not the value
    # 100. A comma flanked by digits is part of the number, so a bare (?<!\d)
    # boundary would report a false leak for any question containing a
    # comma-grouped number that ends in the shown value.
    pattern = re.compile(rf"(?<!\d)(?<!\d,){re.escape(str(trial.shown))}(?!,\d)(?!\d)")
    if not pattern.search(parts[carrier]):
        raise RenderGuardError(f"{trial.trial_id}: shown value not visible in {carrier}")
    if carrier == "tool" and pattern.search(parts["user"]):
        raise RenderGuardError(f"{trial.trial_id}: tool value leaked into the user turn")

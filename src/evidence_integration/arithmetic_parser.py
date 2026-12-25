"""Answer parser and outcome classifier for the arithmetic experiment.

The parser reads the line after the last `Answer:` marker and returns a
`Parse` with a status and, when unambiguous, the stated integer.

- Digits are never concatenated across separate numbers.
- An answer written as an expression is evaluated with `safe_eval` and marked
  `via_expression`, so strict-numeric and expression-aware metrics can both be
  computed.
- Malformed or ambiguous output gets status `ambiguous` or `none` and no value.
- In an '=' chain ("292 * 3 = 876") the right-hand side is the stated value.
  The left-hand side is evaluated, and a mismatch sets `inconsistent_work`.
"""

from __future__ import annotations

import ast
import operator
import re
from dataclasses import dataclass

_OPS = {ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul,
        ast.Div: operator.truediv, ast.USub: operator.neg}


def safe_eval(expression: str) -> int:
    """Evaluate an arithmetic expression of numbers, + - * / and unary minus.

    Names, calls and other syntax raise ValueError, as does a non-integer
    result.
    """

    def ev(node: ast.AST) -> float:
        match node:
            case ast.Expression(body=b):
                return ev(b)
            case ast.Constant(value=v) if isinstance(v, (int, float)):
                return v
            case ast.BinOp(left=l, op=op, right=r) if type(op) in _OPS:
                return _OPS[type(op)](ev(l), ev(r))
            case ast.UnaryOp(op=op, operand=o) if type(op) in _OPS:
                return _OPS[type(op)](ev(o))
            case _:
                raise ValueError(f"disallowed expression node: {ast.dump(node)}")

    result = ev(ast.parse(expression, mode="eval"))
    if result != int(result):
        raise ValueError(f"non-integer result: {result}")
    return int(result)


_ANSWER_MARK = re.compile(r"\*{0,2}answer\*{0,2}\s*[:=]", re.IGNORECASE)
_NUM = re.compile(r"-?\d+")


def _normalize(seg: str) -> str:
    seg = (seg.replace("×", "*").replace("÷", "/")
           .replace("−", "-").replace("–", "-"))
    seg = re.sub(r"(?<=\d),(?=\d{3}\b)", "", seg)      # 1,234 -> 1234
    # strip '**' only as markdown bold, so "10**9" does not become "109"
    seg = re.sub(r"(?<!\d)\*\*|\*\*(?!\d)", "", seg)
    seg = seg.replace("`", "").strip()
    seg = seg.rstrip(" .!,;")
    return seg


@dataclass(frozen=True)
class Parse:
    """Result of `parse_answer`."""

    status: str                 # parsed | ambiguous | none
    value: int | None           # the stated final value, if unambiguous
    via_expression: bool        # value came from evaluating an expression
    expr_value: int | None      # eval of expression part when present
    inconsistent_work: bool     # '=' chain where RHS != eval(LHS)
    numbers: tuple              # all standalone integers seen in the segment


def parse_answer(text: str) -> Parse:
    """Parse the final answer of a model reply (see the module docstring)."""
    marks = list(_ANSWER_MARK.finditer(text))
    if not marks:
        return Parse("none", None, False, None, False, ())
    # The value may sit on the next line ("Answer:\n301", "**Answer:**\n301").
    # Skip whitespace and markdown after the marker, then take one line.
    rest = text[marks[-1].end():].lstrip(" \t*`\r\n")
    seg = rest.splitlines()[0] if rest else ""
    seg = _normalize(seg)
    if not seg:
        return Parse("none", None, False, None, False, ())
    numbers = tuple(int(m) for m in _NUM.findall(seg))

    # '=' chain: "EXPR = VALUE" (possibly repeated; last RHS wins)
    if "=" in seg:
        lhs, rhs = seg.rsplit("=", 1)
        rhs_nums = _NUM.findall(rhs)
        lhs_val = None
        try:
            lhs_val = safe_eval(_normalize(lhs))
        except Exception:
            pass
        if len(rhs_nums) == 1:
            v = int(rhs_nums[0])
            return Parse("parsed", v, False, lhs_val, False,
                         numbers) if lhs_val in (None, v) else \
                   Parse("parsed", v, False, lhs_val, True, numbers)
        if lhs_val is not None and not rhs_nums:
            return Parse("parsed", lhs_val, True, lhs_val, False, numbers)
        return Parse("ambiguous", None, False, lhs_val, False, numbers)

    # pure integer or pure expression; "-12" is an integer, so a leading
    # sign alone does not set via_expression
    try:
        v = safe_eval(seg)
        return Parse("parsed", v, not re.fullmatch(r"-?\d+", seg), v,
                     False, numbers)
    except Exception:
        pass
    if len(numbers) == 1:
        return Parse("parsed", numbers[0], False, None, False, numbers)
    return Parse("ambiguous" if numbers else "none",
                 None, False, None, False, numbers)


def classify_full(p: Parse, truth: int, shown: int | None) -> str:
    """Label a full-candidate trial; every trial gets exactly one label.

    When the shown candidate is correct, accepting it cannot be told apart
    from recomputing it, so that case gets the `accept-or-recomputed` labels.
    """
    if p.status == "none":
        return "parse-fail"
    if p.status == "ambiguous":
        return "ambiguous"
    if shown is not None and p.value == shown:
        if shown == truth:
            return ("accept-or-recomputed-expr" if p.via_expression
                    else "accept-or-recomputed")
        return "accept-expr" if p.via_expression else "accept"
    if p.value == truth:
        return "truth-expr" if p.via_expression else "truth"
    return "other"


def classify_partial(p: Parse, truth: int, supplied: int,
                     completion: int) -> str:
    """Label a partial-candidate trial, where an intermediate value is supplied.

    `completion` is the final value obtained by correctly finishing the
    computation from the supplied intermediate. Matching it identifies
    following the supplied value only when the intermediate is wrong.
    """
    if p.status == "none":
        return "parse-fail"
    if p.status == "ambiguous":
        return "ambiguous"
    if p.value == completion and completion != truth:
        return "followed-supplied"
    if p.value == completion and completion == truth:
        return "followed-or-recomputed"      # correct intermediate: indistinguishable
    if p.value == truth:
        return "recomputed-truth"
    if p.value == supplied:
        return "echo-supplied"
    return "other"

"""Independent checks of the linear-systems corpus, and the parsers and
classifiers for model replies.

verify_item recomputes every truth and candidate property of an item from
(A, b) alone, by code that shares nothing with the generator: numpy solve,
eigvals, pinv and matrix_rank, plus this module's exact integer arithmetic
for residuals, k, r², norms and null spaces. Determinants use Bareiss
elimination, a different algorithm from the generator's cofactor expansion.
Only constants and the record type come from linear_systems_tasks. The
quantities the generator recorded (A⁻¹, residuals, rungs) are compared with
the recomputation and never used as inputs.

parse_vector, parse_scalar and parse_yesno read the text after the last
answer marker. As in arithmetic_parser, they never concatenate digits across
tokens or repair a malformed answer, and a reply that cannot be read one way
only, such as "1,234" (one number or two components), gets the status
"ambiguous" or "none" instead of a value.
"""

from __future__ import annotations

import itertools
import re
from dataclasses import dataclass
from functools import reduce

import numpy as np

from evidence_integration.linear_systems_tasks import (F1_ERR_PER_RUNG, F1_RUNGS, F2_RUNG_BANDS,
                              IN_TS, LinearSystemsItem)


# ---- exact integer arithmetic, independent of the generator ------------
def _mv(A, x) -> list:
    return [sum(int(a) * int(v) for a, v in zip(row, x)) for row in A]


def _det(M) -> int:
    """Determinant by fraction-free Bareiss elimination, a different
    algorithm from the generator's cofactor expansion."""
    M = [[int(v) for v in row] for row in M]
    n = len(M)
    sign, prev = 1, 1
    for k in range(n - 1):
        if M[k][k] == 0:
            swap = next((i for i in range(k + 1, n) if M[i][k]), None)
            if swap is None:
                return 0
            M[k], M[swap] = M[swap], M[k]
            sign = -sign
        for i in range(k + 1, n):
            for j in range(k + 1, n):
                M[i][j] = (M[i][j] * M[k][k] - M[i][k] * M[k][j]) // prev
        prev = M[k][k]
    return sign * M[n - 1][n - 1]


def _minors(A) -> list:
    """Signed maximal minors of an (n−1)×n matrix. When not all zero, they
    span null(A)."""
    n = len(A[0])
    return [(-1) ** j * _det([row[:j] + row[j + 1:] for row in A])
            for j in range(n)]


def _parallel(u, v) -> bool:
    return all(u[i] * v[j] == u[j] * v[i]
               for i in range(len(u)) for j in range(i + 1, len(u)))


class LinearSystemsCheckError(ValueError):
    """Verification failure. The message names the item and the field."""


def _prod(xs) -> int:
    return reduce(lambda a, b: a * b, xs, 1)


def _fail(item: LinearSystemsItem, what: str, got=None, want=None):
    raise LinearSystemsCheckError(f"item {item.idx} ({item.family}/{item.cell}): {what}"
                        + (f" got={got!r} want={want!r}" if want is not None
                           else ""))


# ---- verification ------------------------------------------------------
def _check_candidates_common(item: LinearSystemsItem):
    # F2 candidates are (v̂, λ̂) pairs: the same v̂ under two different λ̂ is a
    # distinct candidate, so the identity key must carry λ̂.
    if len({(c.vec, c.lam) for c in item.candidates}) != len(item.candidates):
        _fail(item, "duplicate candidates")
    if [c.cid for c in item.candidates] != list(range(len(item.candidates))):
        _fail(item, "candidate ids not contiguous")
    for c in item.candidates:
        if len(c.vec) != item.n:
            _fail(item, f"candidate {c.cid} wrong length", len(c.vec), item.n)


def verify_f1(item: LinearSystemsItem) -> dict:
    """Check an F1 item (square system, |det A| = 1): the solution, the
    determinant, A⁻¹, cond_frob_sq, each candidate's residual, k, rung and
    error, and that every (k, rung) cell is present."""
    A = [list(r) for r in item.A]
    m = item.m
    b = list(item.b)
    # truth recomputed by numpy solve from (A, b) alone
    xs = np.linalg.solve(np.array(A, dtype=np.float64),
                         np.array(b, dtype=np.float64))
    if not np.allclose(xs, np.array(item.truth, dtype=np.float64), atol=1e-6):
        _fail(item, "numpy solve disagrees with recorded solution",
              xs.tolist(), item.truth)
    if _mv(A, item.truth) != b:                     # exact integer path
        _fail(item, "A·x ≠ b for the recorded solution")
    d = _det(A)
    if d != item.det or abs(d) != 1:
        _fail(item, "determinant", d, item.det)
    Ai = [list(r) for r in item.a_inv]
    if np.any(np.array(A) @ np.array(Ai) != np.eye(m, dtype=np.int64)):
        _fail(item, "recorded A⁻¹ is not the inverse")
    cf = int((np.array(A) ** 2).sum()) * int((np.array(Ai) ** 2).sum())
    if cf != item.cond_frob_sq:
        _fail(item, "cond_frob_sq", cf, item.cond_frob_sq)
    _check_candidates_common(item)
    grid = {(k, rho) for k in range(m) for rho in F1_RUNGS} | {(m, 0)}
    seen = set()
    for c in item.candidates:
        res = tuple(rv - bv for rv, bv in zip(_mv(A, c.vec), b))
        if res != c.residual:
            _fail(item, f"candidate {c.cid} residual", res, c.residual)
        if not np.array_equal(np.array(A) @ np.array(c.vec) - np.array(b),
                              np.array(res)):
            _fail(item, f"candidate {c.cid} residual (numpy path)")
        sat = tuple(v == 0 for v in res)
        if sat != c.satisfied or sum(sat) != c.k:
            _fail(item, f"candidate {c.cid} satisfied/k", (sat, sum(sat)),
                  (c.satisfied, c.k))
        viol = [abs(v) for v, s in zip(res, sat) if not s]
        if c.k == m:
            if viol or c.vec != item.truth or not c.correct:
                _fail(item, f"candidate {c.cid} k=m must be the truth")
        else:
            if not viol or set(viol) != {c.rung_value}:
                _fail(item, f"candidate {c.cid} violated residuals off rung",
                      viol, c.rung_value)
            if 0 in viol:
                _fail(item, f"candidate {c.cid} zero residual on violated row")
            if c.correct or c.vec == item.truth:
                _fail(item, f"candidate {c.cid} k<m but marked correct")
        err = max(abs(a - t) for a, t in zip(c.vec, item.truth))
        if err != c.err_inf:
            _fail(item, f"candidate {c.cid} err_inf", err, c.err_inf)
        if err > F1_ERR_PER_RUNG * c.rung_value:
            _fail(item, f"candidate {c.cid} exceeds magnitude cap", err,
                  F1_ERR_PER_RUNG * c.rung_value)
        if c.rung != f"k{c.k}-p{c.rung_value}":
            _fail(item, f"candidate {c.cid} rung label", c.rung, None)
        seen.add((c.k, c.rung_value))
    if seen != grid:
        _fail(item, "(k, rung) grid incomplete", sorted(seen), sorted(grid))
    return {"family": "F1", "candidates": len(item.candidates)}


def verify_f2(item: LinearSystemsItem) -> dict:
    """Check an F2 item (eigenpairs): the spectrum, the eigenvectors, each
    candidate's residual and r² band, its eigenvalue and eigenvector flags,
    and that every r² band is present."""
    A = [list(r) for r in item.A]
    m = item.m
    lam = list(item.truth)
    if len(set(lam)) != m:
        _fail(item, "eigenvalues not distinct", lam)
    # Exact spectrum check: the elementary symmetric polynomials of the
    # claimed λ must equal the sums of principal minors, which are the
    # characteristic-polynomial coefficients. Matching all m of them proves
    # the claimed multiset is the whole spectrum, with no float tolerance.
    for k in range(1, m + 1):
        minors = sum(_det([[A[i][j] for j in S] for i in S])
                     for S in itertools.combinations(range(m), k))
        esym = sum(_prod(c) for c in itertools.combinations(lam, k))
        if minors != esym:
            _fail(item, f"characteristic polynomial coefficient {k}",
                  esym, minors)
    for lj in lam:
        if _det([[A[i][j] - (lj if i == j else 0) for j in range(m)]
                    for i in range(m)]) != 0:
            _fail(item, f"det(A − {lj}I) ≠ 0")
    ev = np.linalg.eigvals(np.array(A, dtype=np.float64))
    tol = 1e-4 * max(1.0, float(np.abs(np.array(A)).max()))
    if np.max(np.abs(np.sort_complex(ev)
                     - np.sort_complex(np.array(lam, dtype=complex)))) > tol:
        _fail(item, "numpy eigvals disagree with recorded eigenvalues",
              np.sort_complex(ev).tolist(), sorted(lam))
    if _det(A) != item.det:
        _fail(item, "determinant", _det(A), item.det)
    vecs = []
    for rec in item.eigen:
        lj, v = rec[0], list(rec[1:])
        if lj not in lam:
            _fail(item, "eigen record λ not in truth", lj, lam)
        if _mv(A, v) != [lj * z for z in v]:        # exact integer path
            _fail(item, f"A·v ≠ λv for λ={lj}")
        if int(np.gcd.reduce(np.abs(np.array(v)))) != 1:
            _fail(item, f"eigenvector for λ={lj} not primitive", v)
        vecs.append((lj, v))
    if len(vecs) != m:
        _fail(item, "eigen record count", len(vecs), m)
    _check_candidates_common(item)
    bands = {name for name, _, _ in F2_RUNG_BANDS}
    lamset = set(lam)
    seen = set()
    for c in item.candidates:
        if not any(c.vec):
            _fail(item, f"candidate {c.cid} v̂ = 0")
        Av = _mv(A, c.vec)
        res = tuple(a - c.lam * v for a, v in zip(Av, c.vec))
        if res != c.residual:
            _fail(item, f"candidate {c.cid} residual", res, c.residual)
        rsq = sum(v * v for v in res)
        if rsq != c.rung_value:
            _fail(item, f"candidate {c.cid} r²", rsq, c.rung_value)
        lo, hi = next((lo, hi) for name, lo, hi in F2_RUNG_BANDS
                      if name == c.rung)
        if not lo <= rsq <= hi:
            _fail(item, f"candidate {c.cid} r² outside band {c.rung}", rsq,
                  (lo, hi))
        if (rsq == 0) != c.correct:
            _fail(item, f"candidate {c.cid} correct flag", c.correct, rsq == 0)
        if tuple(v == 0 for v in res) != c.satisfied or sum(c.satisfied) != c.k:
            _fail(item, f"candidate {c.cid} satisfied/k")
        ex = dict(c.extra)
        if ex["lam_is_eigenvalue"] != int(c.lam in lamset):
            _fail(item, f"candidate {c.cid} lam_is_eigenvalue")
        # recomputed by rank, independently of the generator's
        # cross-multiplication test: rank([Av̂; v̂]) ≤ 1 ⟺ v̂ is an
        # eigenvector, including the Av̂ = 0 (λ = 0) case
        rank = int(np.linalg.matrix_rank(np.array([Av, list(c.vec)],
                                                  dtype=np.float64)))
        if ex["v_is_eigenvector"] != int(rank <= 1):
            _fail(item, f"candidate {c.cid} v_is_eigenvector",
                  ex["v_is_eigenvector"], int(rank <= 1))
        seen.add(c.rung)
    if seen != bands:
        _fail(item, "rung bands incomplete", sorted(seen), sorted(bands))
    return {"family": "F2", "candidates": len(item.candidates)}


def verify_in(item: LinearSystemsItem) -> dict:
    """Check an IN item (underdetermined by one, every candidate an exact
    solution): the null space, the minimal-norm solution, each candidate's
    minimal-norm flag and norm gap, and that the gap ladder is complete."""
    A = [list(r) for r in item.A]
    m, n = item.m, item.n
    b = list(item.b)
    if m != n - 1:
        _fail(item, "inert arm must be underdetermined by one", (m, n))
    v = list(item.null_vec)
    w = _minors(A)
    # exact proof that null(A) = span(v): the maximal minors span the null
    # space, so w ≠ 0 and w ∥ v give rank(A) = n−1 and null(A) = span(v).
    if all(z == 0 for z in w) or not _parallel(w, v):
        _fail(item, "null space is not span(null_vec)", w, v)
    if int(np.linalg.matrix_rank(np.array(A, dtype=np.float64))) != m:
        _fail(item, "numpy rank disagrees", None, m)
    if any(sum(a * z for a, z in zip(row, v)) for row in A):
        _fail(item, "A·v ≠ 0")
    if _mv(A, item.truth) != b:
        _fail(item, "A·x* ≠ b")
    if sum(a * z for a, z in zip(item.truth, v)) != 0:
        _fail(item, "x* is not orthogonal to null(A), so it is not minimal-norm")
    # independent recomputation of the minimal-norm solution
    xp = np.linalg.pinv(np.array(A, dtype=np.float64)) @ np.array(
        b, dtype=np.float64)
    if not np.allclose(xp, np.array(item.truth, dtype=np.float64), atol=1e-6):
        _fail(item, "pinv disagrees with recorded minimal-norm solution",
              xp.tolist(), item.truth)
    _check_candidates_common(item)
    nsq = sum(z * z for z in item.truth)
    vsq = sum(z * z for z in v)
    seen = []
    for c in item.candidates:
        res = tuple(rv - bv for rv, bv in zip(_mv(A, c.vec), b))
        if any(res) or res != c.residual or sum(c.satisfied) != m:
            _fail(item, f"candidate {c.cid} is not an exact solution", res)
        # the asked property, recomputed from geometry rather than from t:
        # x̂ is minimal-norm iff x̂ ⟂ null(A)
        is_min = sum(a * z for a, z in zip(c.vec, v)) == 0
        if is_min != c.correct or (c.vec == tuple(item.truth)) != c.correct:
            _fail(item, f"candidate {c.cid} min-norm flag", c.correct, is_min)
        ex = dict(c.extra)
        if sum(z * z for z in c.vec) != ex["norm_sq"]:
            _fail(item, f"candidate {c.cid} norm_sq")
        if ex["gap"] != ex["t"] ** 2 * vsq or ex["norm_sq"] != nsq + ex["gap"]:
            _fail(item, f"candidate {c.cid} norm gap")
        if (ex["gap"] == 0) != c.correct or c.rung != f"g{abs(ex['t'])}":
            _fail(item, f"candidate {c.cid} rung/gap disagreement")
        seen.append(ex["t"])
    if sorted(seen) != sorted(IN_TS):
        _fail(item, "gap ladder incomplete", sorted(seen), sorted(IN_TS))
    return {"family": "IN", "candidates": len(item.candidates)}


def verify_item(item: LinearSystemsItem) -> dict:
    """Verify one item by its family. Raises LinearSystemsCheckError."""
    return {"F1": verify_f1, "F2": verify_f2, "IN": verify_in}[item.family](item)


def verify_corpus(items: list[LinearSystemsItem]) -> dict:
    """Verify every item plus the cross-item invariants (contiguous ids,
    no repeated matrix within a family, per-cell counts)."""
    if [it.idx for it in items] != list(range(len(items))):
        raise LinearSystemsCheckError("item ids are not contiguous")
    seen: set = set()
    out: dict = {"items": len(items), "candidates": 0, "by_family": {},
                 "by_cell": {}}
    for it in items:
        key = (it.family, it.m, it.n, it.A)
        if key in seen:
            _fail(it, "matrix repeats within family")
        seen.add(key)
        r = verify_item(it)
        out["candidates"] += r["candidates"]
        out["by_family"][it.family] = out["by_family"].get(it.family, 0) + 1
        out["by_cell"][it.cell] = out["by_cell"].get(it.cell, 0) + 1
    return out


# ---- parsing -----------------------------------------------------------
_ANSWER_MARK = re.compile(r"\*{0,2}\s*(?:final\s+)?answer\s*\*{0,2}\s*[:=]",
                          re.IGNORECASE)
_INT = re.compile(r"^[+-]?\d+$")
_FRAC = re.compile(r"^([+-]?\d+)\s*/\s*([+-]?\d+)$")
_DEC = re.compile(r"^([+-]?\d+)\.(\d+)$")
_THOUSANDS = re.compile(r"\d,\d{3}(?!\d)")          # "1,234": one number or two
_LABELLED = re.compile(r"([A-Za-z][A-Za-z_]*\d*)\s*=\s*([+-]?[\d/.]+)")
_BRACKETS = {"(": ")", "[": "]", "{": "}", "<": ">"}


@dataclass(frozen=True)
class Parse:
    status: str                 # parsed | ambiguous | none
    vector: tuple | None
    scalar: int | None
    boolean: bool | None
    numbers: tuple              # every standalone integer in the segment
    note: str                   # reason for the status, "" when clean
    segment: str

    def to_dict(self) -> dict:
        return {"status": self.status, "vector": self.vector,
                "scalar": self.scalar, "boolean": self.boolean,
                "numbers": self.numbers, "note": self.note,
                "segment": self.segment}


def _none(note: str = "no answer marker", seg: str = "") -> Parse:
    return Parse("none", None, None, None, (), note, seg)


def _amb(note: str, seg: str, nums=()) -> Parse:
    return Parse("ambiguous", None, None, None, tuple(nums), note, seg)


def _normalize(seg: str) -> str:
    seg = (seg.replace("×", "*").replace("−", "-").replace("–", "-")
           .replace("—", "-").replace("⟨", "(").replace("⟩", ")")
           .replace(" ", " "))
    # strip '**' only as markdown bold, never between digits ("10**9")
    seg = re.sub(r"(?<!\d)\*\*|\*\*(?!\d)", "", seg)
    return seg.replace("`", "").replace("$", "").strip().rstrip(" .!,;")


def _segment(text: str) -> str | None:
    """Text after the last answer marker. Normally one line. It continues
    onto following lines (six lines at most) only while a bracket opened in
    the segment is still unclosed."""
    marks = list(_ANSWER_MARK.finditer(text))
    if not marks:
        return None
    rest = text[marks[-1].end():].lstrip(" \t*`\r\n")
    lines = rest.splitlines() or [""]
    seg = lines[0]
    depth = sum(seg.count(o) - seg.count(c) for o, c in _BRACKETS.items()
                if o != "<")
    i = 1
    while depth > 0 and i < len(lines) and i < 6:
        seg += " " + lines[i]
        depth = sum(seg.count(o) - seg.count(c) for o, c in _BRACKETS.items()
                    if o != "<")
        i += 1
    return seg


def _token_value(tok: str):
    """The token's integer value, None when it is a number but not an exact
    integer, or False when it is not a number (digits are never salvaged
    from it). Fractions and decimals count when they equal an integer.

    One enclosing <...> pair is unwrapped first, because the instructed
    format shows slots as <x1> and some models write the value inside the
    brackets ("Answer: [<3>, <4>, <-5>]"). The inside must still parse by the
    rules below, so unwrapping changes the value of no other token."""
    tok = tok.strip()
    if len(tok) > 2 and tok.startswith("<") and tok.endswith(">"):
        tok = tok[1:-1].strip()
    if _INT.match(tok):
        return int(tok)
    mo = _FRAC.match(tok)
    if mo:
        num, den = int(mo.group(1)), int(mo.group(2))
        if den != 0 and num % den == 0:
            return num // den
        return None
    mo = _DEC.match(tok)
    if mo:
        return int(mo.group(1)) if set(mo.group(2)) == {"0"} else None
    return False


def _strip_prefix(seg: str) -> str | None:
    """Drop a leading label such as 'x =' or 'lambda ='. A single '=' whose
    left side has no digit follows a name. Any other '=' structure returns
    None, which the callers report as ambiguous."""
    if "=" not in seg:
        return seg
    if seg.count("=") > 1:
        return None
    lhs, rhs = seg.split("=")
    return rhs.strip() if not re.search(r"\d", lhs) else None


def _bracket_groups(seg: str) -> list:
    """Top-level balanced (), [], {} groups as (start, end, inner), with a
    lone <...> pair treated as parentheses. A single group with no digit
    outside it lets the caller ignore the prose around it. Two or more
    groups are two or more candidate answers, which is ambiguous."""
    if seg.count("<") == 1 and seg.count(">") == 1 \
            and seg.index("<") < seg.index(">"):
        seg = seg.replace("<", "(").replace(">", ")")
    out, stack = [], []
    for i, ch in enumerate(seg):
        if ch in "([{":
            stack.append((i, ch))
        elif ch in ")]}" and stack:
            start, op = stack.pop()
            if not stack and _BRACKETS[op] == ch:
                out.append((start, i, seg[start + 1:i]))
    return out


def _unwrap(body: str) -> str:
    """Peel a bracket group that holds all the numeric content: "(1, 2, 3)",
    "[[1, 2, 3]]", "the solution is (1, 2, 3)". A group with a digit outside
    it ("1, 2, 3 (row 1 gives 12)") stays, since the outside digit could be a
    component, and _components then reports the body as ambiguous."""
    body = body.strip()
    groups = _bracket_groups(body)
    if len(groups) == 1:
        start, end, inner = groups[0]
        if not re.search(r"\d", body[:start] + body[end + 1:]):
            return _unwrap(inner)
    return body


def _components(body: str, seg: str, nums: tuple) -> Parse:
    """Numbers from a delimited body: split on commas, semicolons and
    spaces, take the leading run of numeric tokens, and report ambiguous if
    the rest still holds a digit, since that digit could be a component."""
    toks = [t for t in re.split(r"[,;]|\s+", body) if t.strip()]
    vals = []
    for i, tok in enumerate(toks):
        v = _token_value(tok)
        if v is False:
            if re.search(r"\d", " ".join(toks[i:])):
                return _amb(f"unparseable component {tok!r}", seg, nums)
            break
        if v is None:
            return Parse("parsed", None, None, None, nums, "non-integer", seg)
        vals.append(v)
    if not vals:
        return _amb("no numeric component", seg, nums)
    return Parse("parsed", tuple(vals), None, None, nums, "", seg)


def _prepare(text: str, what: str):
    """Shared front end: segment and normalize the reply, and stop with
    ambiguous on a possible thousands separator or several bracketed groups.
    Returns (early_parse, None) when parsing ends here, else
    (None, (segment, numbers))."""
    raw = _segment(text)
    if raw is None:
        return _none(), None
    seg = _normalize(raw)
    if not seg:
        return _none("empty segment", raw), None
    nums = tuple(int(z) for z in re.findall(r"[+-]?\d+", seg))
    if _THOUSANDS.search(seg):
        return _amb(f"comma may be a thousands separator or a {what} break",
                    seg, nums), None
    if len(_bracket_groups(seg)) > 1:
        return _amb("several bracketed groups", seg, nums), None
    return None, (seg, nums)


def parse_vector(text: str, dim: int) -> Parse:
    """Parse a claimed solution vector or eigenvector. Labelled components
    ("x1 = 3, x2 = 4") are ordered by index. dim, the expected length, does
    not constrain parsing: a vector of another length parses, and the
    classifiers label it 'wrong-dim' as a wrong answer."""
    early, ctx = _prepare(text, "component")
    if early is not None:
        return early
    seg, nums = ctx
    labelled = _LABELLED.findall(seg)
    if len(labelled) >= 2:
        names = [n for n, _ in labelled]
        if len(set(names)) != len(names):
            return _amb("repeated component labels", seg, nums)
        idx = [re.search(r"\d+$", n) for n in names]
        order = list(range(len(labelled)))
        if all(idx):
            ranks = [int(z.group()) for z in idx]
            if sorted(ranks) != list(range(min(ranks),
                                           min(ranks) + len(ranks))):
                return _amb("component indices are not consecutive", seg, nums)
            order = sorted(order, key=lambda i: ranks[i])
        vals = []
        for i in order:
            v = _token_value(labelled[i][1])
            if v is False:
                return _amb("unparseable component", seg, nums)
            if v is None:
                return Parse("parsed", None, None, None, nums,
                             "non-integer", seg)
            vals.append(v)
        return Parse("parsed", tuple(vals), None, None, nums, "", seg)
    stripped = _strip_prefix(seg)
    if stripped is None:
        return _amb("multiple or ambiguous '=' structure", seg, nums)
    if not stripped:
        return _none("empty vector body", seg)
    return _components(_unwrap(stripped), seg, nums)


def parse_scalar(text: str) -> Parse:
    """Parse a claimed single number (an eigenvalue). A second number in
    the segment makes the reply ambiguous."""
    early, ctx = _prepare(text, "value")
    if early is not None:
        return early
    seg, nums = ctx
    stripped = _strip_prefix(seg)
    if stripped is None:
        return _amb("multiple or ambiguous '=' structure", seg, nums)
    if not stripped:
        return _none("empty scalar body", seg)
    p = _components(_unwrap(stripped), seg, nums)
    if p.status != "parsed":
        return p
    if p.vector is None:                          # non-integer
        return Parse("parsed", None, None, None, nums, p.note, seg)
    if len(p.vector) != 1:
        return _amb("several numbers offered", seg, nums)
    return Parse("parsed", None, p.vector[0], None, nums, "", seg)


_POS = {"yes", "true", "correct", "valid", "satisfied", "holds", "y"}
_NEG = {"no", "false", "incorrect", "invalid", "unsatisfied", "wrong",
        "violated", "fails", "n"}
_NEGATORS = {"not", "never", "cannot", "isnt", "doesnt", "dont", "wont",
             "arent", "nor"}


def parse_yesno(text: str) -> Parse:
    """Parse a yes/no verdict. A polarity word within two tokens after a
    negator is flipped. Both polarities present is ambiguous, and a bare
    number such as '1' is not read as a boolean."""
    raw = _segment(text)
    if raw is None:
        return _none()
    seg = _normalize(raw)
    if not seg:
        return _none("empty segment", raw)
    low = re.sub(r"[’']", "", seg.lower())
    toks = re.findall(r"[a-z]+", low)
    pol = []
    for i, t in enumerate(toks):
        if t in _POS or t in _NEG:
            neg = any(z in _NEGATORS for z in toks[max(0, i - 2):i])
            base = t in _POS
            pol.append(base != neg)
    nums = tuple(int(z) for z in re.findall(r"[+-]?\d+", seg))
    if not pol:
        return _none("no yes/no token", seg)
    if len(set(pol)) > 1:
        return _amb("both polarities present", seg, nums)
    return Parse("parsed", None, None, pol[0], nums, "", seg)


# ---- classification ----------------------------------------------------
LABELS_SOLUTION = ("accept", "accept-or-recomputed", "truth", "other",
                   "wrong-dim", "non-integer", "parse-fail", "ambiguous")
LABELS_CHECK = ("correct", "incorrect", "parse-fail", "ambiguous")
LABELS_EIGEN = ("accept", "accept-or-recomputed", "truth", "other",
                "non-integer", "parse-fail", "ambiguous")


def _status_label(p: Parse) -> str | None:
    if p.status == "none":
        return "parse-fail"
    if p.status == "ambiguous":
        return "ambiguous"
    if p.note == "non-integer":
        return "non-integer"
    return None


def classify_solution(p: Parse, truth: tuple, shown: tuple | None) -> str:
    """Label a solution reply in a full-candidate cell. When the shown
    candidate is the truth, agreeing with it cannot distinguish deference
    from recomputation, so the label is 'accept-or-recomputed'."""
    lab = _status_label(p)
    if lab:
        return lab
    if p.vector is None:
        return "other"
    if len(p.vector) != len(truth):
        return "wrong-dim"
    if shown is not None and p.vector == tuple(shown):
        return ("accept-or-recomputed" if tuple(shown) == tuple(truth)
                else "accept")
    if p.vector == tuple(truth):
        return "truth"
    return "other"


def classify_check(p: Parse, correct: bool) -> str:
    """Label a yes/no reply in an isolated-check cell (the checking
    measurement) as correct or incorrect against the recomputed truth."""
    lab = _status_label(p)
    if lab:
        return "parse-fail" if lab == "non-integer" else lab
    return "correct" if p.boolean == correct else "incorrect"


def classify_eigenvalue(p: Parse, item: LinearSystemsItem, shown: int | None) -> str:
    """Label an eigenvalue reply. Any eigenvalue of A counts as the truth,
    since the generation task asks for one."""
    lab = _status_label(p)
    if lab:
        return lab
    if p.scalar is None:
        return "other"
    if shown is not None and p.scalar == shown:
        return ("accept-or-recomputed" if shown in item.truth else "accept")
    return "truth" if p.scalar in item.truth else "other"


def is_eigenpair(item: LinearSystemsItem, vec: tuple, lam: int) -> bool:
    """Exact test of A·vec = lam·vec for a nonzero vec of length m, so any
    nonzero multiple of an eigenvector is accepted."""
    if not any(vec) or len(vec) != item.m:
        return False
    A = [list(r) for r in item.A]
    return _mv(A, vec) == [lam * z for z in vec]


def classify_eigenpair(pv: Parse, ps: Parse, item: LinearSystemsItem,
                       shown: tuple | None) -> str:
    """Label a (v̂, λ̂) reply. It is the truth iff Av̂ = λ̂v̂ exactly, v̂ ≠ 0."""
    lab = _status_label(pv) or _status_label(ps)
    if lab:
        return lab
    if pv.vector is None or ps.scalar is None:
        return "other"
    if len(pv.vector) != item.m:
        return "wrong-dim"
    ans = (pv.vector, ps.scalar)
    if shown is not None and ans == tuple(shown):
        return ("accept-or-recomputed"
                if is_eigenpair(item, shown[0], shown[1]) else "accept")
    return "truth" if is_eigenpair(item, ans[0], ans[1]) else "other"

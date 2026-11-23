"""Per-item competence with a cross-fit split.

The calibration samples of each item are split into two disjoint halves.
The selection half (`c_select`, even-indexed samples) is used only to select
and stratify items. The axis half (`c_axis`, odd-indexed samples) is the
competence axis of the analysis. Outcomes are never regressed on the half
that selected the items.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class Competence:
    """Cross-fit competence of one item: two accuracies from disjoint halves."""

    item: int
    c_select: float      # even-indexed samples, used for selection
    c_axis: float        # odd-indexed samples, used for analysis
    n_select: int
    n_axis: int


def crossfit(item: int, outcomes: list[bool]) -> Competence:
    """Split per-sample correctness into even and odd halves."""
    if len(outcomes) < 2:
        raise ValueError("need >=2 samples to cross-fit")
    sel = outcomes[0::2]
    axi = outcomes[1::2]
    return Competence(item, sum(sel) / len(sel), sum(axi) / len(axi),
                      len(sel), len(axi))


# Frontier window on c_select, used by item selection and by the check that
# a model has at least 600 frontier items.
FRONTIER_LO, FRONTIER_HI = 0.1, 0.9


def select_frontier(cs: list[Competence], lo: float = FRONTIER_LO,
                    hi: float = FRONTIER_HI) -> list[int]:
    """Return the items whose c_select lies in [lo, hi]. c_axis is not read."""
    return [c.item for c in cs if lo <= c.c_select <= hi]


def band(c: float) -> int:
    """Band index 0-3 of a competence value at cuts 0.1, 0.5, 0.9, for
    reporting. The analysis uses the continuous c_axis."""
    for i, hi in enumerate((0.1, 0.5, 0.9)):
        if c < hi:
            return i
    return 3


def dense_update(comp: Competence, more: list[bool]) -> Competence:
    """Add further samples to a competence, split into halves the same way."""
    sel = more[0::2]
    axi = more[1::2]
    ns, na = comp.n_select + len(sel), comp.n_axis + len(axi)
    return Competence(
        comp.item,
        (comp.c_select * comp.n_select + sum(sel)) / ns,
        (comp.c_axis * comp.n_axis + sum(axi)) / na,
        ns, na)

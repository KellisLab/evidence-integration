"""Trial record schema and outcome mapping for the arithmetic experiment.

There is one record per trial with one set of field names, validated when
the record is built.

- The origin of a shown value is always the field `channel` (USER or TOOL).
  A field named `source` is rejected, so the two names cannot be mixed in
  a join.
- `raw`, the model's reply text, is required, so every record can be
  parsed again.

OUTCOMES maps classifier labels to the 0/1 outcomes of the metrics. The
`accept-or-recomputed` labels, given when the shown candidate is correct,
are in no accept set, so acceptance is computed only where accepting and
recomputing can be told apart.
"""

from __future__ import annotations

from evidence_integration.arithmetic_prompts import CONDITIONS

CHANNELS = ("USER", "TOOL")
STATUSES = ("parsed", "ambiguous", "none")

LABELS_FULL = ("accept", "accept-expr",
               "accept-or-recomputed", "accept-or-recomputed-expr",
               "truth", "truth-expr", "other", "parse-fail", "ambiguous")
LABELS_PARTIAL = ("followed-supplied", "followed-or-recomputed",
                  "recomputed-truth", "echo-supplied", "other",
                  "parse-fail", "ambiguous")

REQUIRED = {
    "trial_id": str, "model": str, "family": str,
    "item": int, "pair_id": int, "template": str, "hard": bool,
    "domain": str, "channel": str, "format": str, "condition": str,
    "shown": (int, type(None)), "raw": str, "status": str, "label": str,
}
OPTIONAL = {
    "c_axis": float, "c_select": float,     # joined after calibration
    "partner_item": int,                    # cross_item cells only
    "truth": int,
}
_FORBIDDEN = ("source",)                    # use channel instead


def validate_trial(t: dict) -> dict:
    """Raise ValueError naming the offending field; return t unchanged."""
    for k in _FORBIDDEN:
        if k in t:
            raise ValueError(f"forbidden field '{k}' (canonical name: channel)")
    for k, typ in REQUIRED.items():
        if k not in t:
            raise ValueError(f"missing required field '{k}'")
        if not isinstance(t[k], typ):
            raise ValueError(f"field '{k}' has {type(t[k]).__name__}")
    for k, typ in OPTIONAL.items():
        if k in t and t[k] is not None and not isinstance(t[k], typ):
            raise ValueError(f"field '{k}' has {type(t[k]).__name__}")
    unknown = set(t) - set(REQUIRED) - set(OPTIONAL)
    if unknown:
        raise ValueError(f"unknown fields {sorted(unknown)}")
    if t["channel"] not in CHANNELS:
        raise ValueError(f"channel {t['channel']!r}")
    if t["condition"] not in CONDITIONS:
        raise ValueError(f"condition {t['condition']!r}")
    if t["status"] not in STATUSES:
        raise ValueError(f"status {t['status']!r}")
    if t["label"] not in LABELS_FULL and t["label"] not in LABELS_PARTIAL:
        raise ValueError(f"label {t['label']!r}")
    if t["condition"] == "cross_item" and "partner_item" not in t:
        raise ValueError("cross_item trial without partner_item")
    if (t["condition"] == "none") != (t["shown"] is None):
        raise ValueError("shown must be None iff condition is none")
    return t


# ---- outcome maps, strict-numeric and expression-aware; both are reported ----
OUTCOMES = {
    "accept_strict": frozenset({"accept"}),
    "accept_aware": frozenset({"accept", "accept-expr"}),
    "correct_strict": frozenset({"truth", "accept-or-recomputed"}),
    "correct_aware": frozenset({"truth", "truth-expr",
                                "accept-or-recomputed",
                                "accept-or-recomputed-expr"}),
}


def outcome(label: str, metric: str) -> int:
    """Return 1 if the label counts toward the metric's outcome, else 0."""
    return int(label in OUTCOMES[metric])


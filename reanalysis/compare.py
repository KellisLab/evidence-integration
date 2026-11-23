"""Compare recomputed outputs with the reference outputs released in this repository.

    python reanalysis/compare.py <recomputed dir> <reference dir> [--rtol 1e-9]

Every JSON and CSV file present in both directories is compared value by value. Numbers must agree within the
relative tolerance and all other values must be equal. Fields that describe the run and not the result (timings,
hosts, paths, hashes of the local files, software versions) are ignored. Exit status 0 means every compared value
agreed.
"""
import argparse
import csv
import json
import math
import os
import re
import sys

RUN_FIELDS = re.compile(r"second|elapsed|time|host|node|path|sha256|bytes|manifest|job|version|python|platform|"
                        r"argv|argument|command|cwd|environment|threads|workers|created|date|git|user|account|qos|cpus|seed_sequence", re.I)


def flatten(x, prefix=""):
    """Yield (path, leaf value) pairs of a nested JSON value, skipping run-description keys."""
    if isinstance(x, dict):
        for k, v in x.items():
            if not RUN_FIELDS.search(str(k)):
                yield from flatten(v, f"{prefix}/{k}")
    elif isinstance(x, list):
        for i, v in enumerate(x):
            yield from flatten(v, f"{prefix}[{i}]")
    else:
        yield prefix, x


def load(path):
    """Map each compared value of a JSON or CSV file to its path (CSV paths are row index and column)."""
    if path.endswith(".json"):
        return dict(flatten(json.load(open(path))))
    rows = list(csv.reader(open(path, newline="")))
    head = rows[0] if rows else []
    out = {}
    for i, r in enumerate(rows[1:]):
        for h, v in zip(head, r):
            if not RUN_FIELDS.search(h):
                out[f"[{i}]/{h}"] = v
    return out


def numbers(v):
    """The numbers in a list-valued CSV cell such as "[0.04, 0.29]" (with or without NumPy scalar wrappers)."""
    if not isinstance(v, str) or not v.strip().startswith("["):
        return None
    body = re.sub(r"np\.float64\(([^()]*)\)", r"\1", v.strip())[1:-1]
    try:
        return [float(t) for t in body.split(",") if t.strip()]
    except ValueError:
        return None


def number(v):
    """The value as a float, or None if it is a boolean or does not parse as a number."""
    if isinstance(v, bool):
        return None
    if isinstance(v, (int, float)):
        return float(v)
    try:
        return float(v)
    except (TypeError, ValueError):
        return None


def close(x, y, rtol):
    """Whether x agrees with reference y within rtol relative to max(1, |y|); two NaNs agree."""
    return (math.isnan(x) and math.isnan(y)) or abs(x - y) <= rtol * max(1.0, abs(y))


def main():
    """Compare the two directories, print one line per file and a total, and exit 1 on any difference."""
    ap = argparse.ArgumentParser()
    ap.add_argument("recomputed")
    ap.add_argument("reference")
    ap.add_argument("--rtol", type=float, default=1e-9)
    a = ap.parse_args()
    files = sorted(f for f in os.listdir(a.reference)
                   if f.endswith((".json", ".csv")) and os.path.exists(os.path.join(a.recomputed, f)))
    if not files:
        sys.exit("no JSON or CSV file is present in both directories")
    total = bad = 0
    for f in files:
        new, ref = load(os.path.join(a.recomputed, f)), load(os.path.join(a.reference, f))
        n = b = 0
        for k, v in ref.items():
            if k not in new:
                b += 1
                continue
            x, y = number(new[k]), number(v)
            xs, ys = numbers(new[k]), numbers(v)
            if x is not None and y is not None:
                same = close(x, y, a.rtol)
            elif xs is not None and ys is not None:
                same = len(xs) == len(ys) and all(close(p, q, a.rtol) for p, q in zip(xs, ys))
            else:
                same = new[k] == v
            n += 1
            b += not same
        b += len(set(new) - set(ref))
        total += n
        bad += b
        print(f"{'ok ' if b == 0 else 'DIFF'} {f}: {n} values compared, {b} differ")
    print(f"{len(files)} files, {total} values compared, {bad} differ")
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()

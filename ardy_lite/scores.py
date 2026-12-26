"""Recompute the tables in docs/RESULTS.md from the published per-prompt scores: python -m ardy_lite.scores"""

import csv

import numpy as np

from ardy_lite.report import ROOT, upper_bound


def table(path):
    """{encoder: (R@3, points lost, 95% upper limit)} for one file in docs/scores."""
    with open(path, newline="") as f:
        rows = list(csv.DictReader(f))
    fam = np.array([int(r["family"]) for r in rows])
    hit = {n: np.array([float(r[n]) for r in rows]) for n in list(rows[0])[3:]}
    return {n: (h.mean(), *upper_bound(hit["teacher"] - h, fam)) for n, h in hit.items()}


def main():
    for path in sorted((ROOT / "docs/scores").glob("*.csv")):
        print(f"\n{path.stem}")
        for name, (score, loss, upper) in table(path).items():
            print(f"  {name:8s} {score:5.1f}  lost {loss:+6.2f} (95% upper {upper:+6.2f})")


if __name__ == "__main__":
    main()

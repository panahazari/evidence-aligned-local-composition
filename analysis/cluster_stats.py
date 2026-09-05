#!/usr/bin/env python
"""
P8d: document-clustered paired statistics for a natural-eval run.

Windows from the same README are not independent; window-level bootstrap and
permutation overstate significance. This groups paired differences
(local_evidence - baseline) by source document (window_doc.json from
p8c_window_doc_map.py) and reports:

  * cluster bootstrap 95% CI: resample documents with replacement, average
    the window diffs of the sampled documents,
  * cluster sign-flip permutation p: flip the sign of ALL windows of a
    document together,
  * window-level values alongside, for comparison.

    python analysis/cluster_stats.py \
        --run runs/natural_readme
"""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

HERE = Path(__file__).resolve()

NON_METHOD = ("id", "seconds", "field_auroc_proxy")


def stats(diff, clusters, n_boot=10000, n_perm=10000, seed=0):
    rng = random.Random(seed)
    n = len(diff)
    mean = sum(diff) / n
    by_doc = {}
    for d, c in zip(diff, clusters):
        by_doc.setdefault(c, []).append(d)
    docs = list(by_doc.values())
    nd = len(docs)

    boots = []
    for _ in range(n_boot):
        s = []
        for _ in range(nd):
            s.extend(docs[rng.randrange(nd)])
        boots.append(sum(s) / len(s))
    boots.sort()
    lo, hi = boots[int(0.025 * n_boot)], boots[int(0.975 * n_boot) - 1]

    cnt = 0
    for _ in range(n_perm):
        t = 0.0
        for dvals in docs:
            sgn = 1 if rng.random() < 0.5 else -1
            t += sgn * sum(dvals)
        if abs(t / n) >= abs(mean):
            cnt += 1
    p = (cnt + 1) / (n_perm + 1)
    return mean, lo, hi, p, nd


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True, help="run dir containing metrics.json")
    ap.add_argument("--map", default=str(HERE.parents[1] / "data" / "window_doc.json"))
    ap.add_argument("--method", default="local_evidence")
    args = ap.parse_args()

    run = Path(args.run)
    d = json.load(open(run / "metrics.json"))
    rows = sorted(d["rows"], key=lambda r: r["id"])
    wmap = json.load(open(args.map))
    doc_of = wmap["doc_of_window"]

    loc = [r[args.method] for r in rows]
    clusters = [doc_of[r["id"]] for r in rows]

    report = {"run": str(run), "method": args.method,
              "n_windows": len(rows), "n_docs": len(set(clusters)),
              "comparisons": {}}
    baselines = [k for k in rows[0]
                 if k != args.method and k not in NON_METHOD
                 and not k.startswith("argmax_share_")]
    print(f"{args.method} vs baseline, clustered by document "
          f"({len(rows)} windows, {len(set(clusters))} docs)")
    for b in baselines:
        diff = [l - r[b] for l, r in zip(loc, rows)]
        mean, lo, hi, p, nd = stats(diff, clusters)
        sig = "***" if p < 0.001 else "**" if p < 0.01 else "*" if p < 0.05 else "ns"
        report["comparisons"][b] = {
            "mean_diff": round(mean, 4), "ci95": [round(lo, 4), round(hi, 4)],
            "cluster_perm_p": round(p, 4), "sig": sig}
        print(f"  vs {b:22s} {mean:+.4f}  CI[{lo:+.4f},{hi:+.4f}]  p={p:.4f}  {sig}")

    out = run / "cluster_stats.json"
    with open(out, "w") as f:
        json.dump(report, f, indent=1)
    print("wrote", out)


if __name__ == "__main__":
    main()

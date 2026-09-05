"""Compare two runs on the same evaluation set, clustered by source document.

Windows cut from one document are not independent, so resampling windows would
overstate significance. Everything here resamples documents: the bootstrap draws
whole documents with replacement, and the sign-flip permutation flips the sign of
all of a document's windows together.

Two conventions are reported side by side because they answer different
questions and the paper uses both:

  document-weighted accuracy  average within a document, then across documents,
                              so a document contributing twenty windows counts
                              the same as one contributing two;
  mean paired difference      pooled over windows, which is the statistic the
                              confidence interval and p-value are built on.

Cohen's d_z is computed on the 71 document means, not on the pooled windows.
That is what makes it comparable to the effect sizes already in the paper; the
pooled version is roughly half the size and is not the same quantity.

Example, the arXiv independent-global comparison:

    python analysis/compare_baselines.py \\
        --run  runs/arxiv_global_indep --metric global_independent \\
        --against runs/arxiv --against-metrics local_evidence,global_learned \\
        --clusters data/arxiv_window_doc.json
"""
from __future__ import annotations

import argparse
import glob
import json
import random
import statistics as st
from pathlib import Path


def load_rows(run_dir: str) -> dict[int, dict]:
    """Merge every shard of a run, keyed by window id."""
    rows = {}
    for f in sorted(glob.glob(str(Path(run_dir) / "shard*.json"))):
        for r in json.load(open(f)):
            rows[r["id"]] = r
    if not rows:
        raise SystemExit(f"no shard*.json under {run_dir}")
    return rows


def load_clusters(path: str):
    """Window-to-document map. Accepts a bare list indexed by window id, or a
    dict, or a dict with the map under 'doc_of_window'."""
    raw = json.load(open(path))
    if isinstance(raw, dict) and "doc_of_window" in raw:
        raw = raw["doc_of_window"]
    if isinstance(raw, list):
        return lambda i: raw[i]
    return lambda i: raw[str(i)]


def doc_weighted(ids, docof, value) -> float:
    by = {}
    for i in ids:
        by.setdefault(docof(i), []).append(value(i))
    return st.mean(st.mean(v) for v in by.values())


def paired(ids, docof, a, b, n_boot=10000, n_perm=10000, seed=0):
    """Cluster bootstrap CI, cluster sign-flip p-value, and document-level d_z."""
    rng = random.Random(seed)
    by = {}
    for i in ids:
        by.setdefault(docof(i), []).append(a(i) - b(i))
    docs = list(by.values())
    n = sum(len(v) for v in docs)
    mean = sum(sum(v) for v in docs) / n

    boots = []
    for _ in range(n_boot):
        s = []
        for _ in range(len(docs)):
            s += docs[rng.randrange(len(docs))]
        boots.append(sum(s) / len(s))
    boots.sort()
    lo, hi = boots[int(0.025 * n_boot)], boots[int(0.975 * n_boot) - 1]

    hits = 0
    for _ in range(n_perm):
        t = sum((1 if rng.random() < 0.5 else -1) * sum(v) for v in docs)
        if abs(t / n) >= abs(mean):
            hits += 1
    p = (hits + 1) / (n_perm + 1)

    per_doc = [st.mean(v) for v in docs]
    dz = st.mean(per_doc) / (st.pstdev(per_doc) or 1e-12)
    return mean, lo, hi, p, dz, len(docs)


def stars(p: float) -> str:
    return "***" if p < 1e-3 else "**" if p < 0.01 else "*" if p < 0.05 else "ns"


def main(argv=None):
    ap = argparse.ArgumentParser(
        description=__doc__.split("\n")[0],
        formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", required=True, help="run directory holding shard*.json")
    ap.add_argument("--metric", required=True, help="metric key inside --run")
    ap.add_argument("--against", required=True, help="run directory to compare with")
    ap.add_argument("--against-metrics", required=True,
                    help="comma-separated metric keys inside --against")
    ap.add_argument("--clusters", required=True, help="window-to-document map")
    ap.add_argument("--reference", default=None,
                    help="metric in --against treated as the method under test; "
                         "defaults to the first of --against-metrics")
    ap.add_argument("--n-boot", type=int, default=10000)
    ap.add_argument("--n-perm", type=int, default=10000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default=None, help="write results as JSON")
    a = ap.parse_args(argv)

    new, ref = load_rows(a.run), load_rows(a.against)
    docof = load_clusters(a.clusters)
    ids = sorted(set(new) & set(ref))
    keys = [k.strip() for k in a.against_metrics.split(",")]
    head = a.reference or keys[0]

    series = {a.metric: (lambda i: new[i][a.metric])}
    for k in keys:
        series[k] = (lambda i, k=k: ref[i][k])

    print(f"windows paired: {len(ids)}   documents: {len(set(map(docof, ids)))}\n")
    print("Document-weighted accuracy")
    for name, fn in series.items():
        print(f"  {name:34s} {doc_weighted(ids, docof, fn):.4f}")

    out = {"windows": len(ids), "documents": len(set(map(docof, ids))),
           "doc_weighted": {k: doc_weighted(ids, docof, f) for k, f in series.items()},
           "paired_document_clustered": {}}

    print(f"\nPaired against '{head}', document-clustered, {a.n_boot} resamples")
    for name, fn in series.items():
        if name == head:
            continue
        m, lo, hi, p, dz, nd = paired(ids, docof, series[head], fn,
                                      a.n_boot, a.n_perm, a.seed)
        print(f"  {head} - {name:24s} {m:+.4f}  "
              f"CI[{lo:+.4f},{hi:+.4f}]  p={p:.4f} {stars(p):3s} dz={dz:+.2f}")
        out["paired_document_clustered"][f"{head}_minus_{name}"] = {
            "mean_diff": m, "ci95": [lo, hi], "cluster_perm_p": p,
            "cohens_dz_document_level": dz, "n_documents": nd}

    if a.out:
        json.dump(out, open(a.out, "w"), indent=1)
        print(f"\nwrote {a.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

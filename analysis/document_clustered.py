#!/usr/bin/env python
"""Merge the notebook pilot shards and report the local-vs-global gap with
document-clustered bootstrap + sign-flip permutation (mirrors p8d)."""
from __future__ import annotations
import glob
import json
from pathlib import Path
import numpy as np
import torch

import argparse
ap = argparse.ArgumentParser()
ap.add_argument("--run", required=True, help="run directory holding shard*.json")
ap.add_argument("--eval", default="eval_notebooks.pt")
cli = ap.parse_args()

ROOT = Path(__file__).resolve().parents[1]
RUN = ROOT / "runs" / cli.run

rows = []
for f in sorted(glob.glob(str(RUN / "shard*.json"))):
    rows.extend(json.load(open(f)))
rows = {r["id"]: r for r in rows}
ids = sorted(rows)
print(f"windows: {len(ids)}")

data = torch.load(ROOT / "data" / cli.eval, weights_only=False)
wdoc = data["window_repo"]

# expert-only accuracy keys are named "<expert>_only"; discover them
expert_keys = [k for k in rows[ids[0]] if k.endswith("_only")]
methods = ["local_evidence", "global_learned", "equal", "best_single_evidence",
           "oracle_labels", "shuffled_positions"] + expert_keys
if "global_independent" in rows[ids[0]]:
    methods.insert(2, "global_independent")

# document-weighted means
def doc_weighted(vals_by_id):
    by = {}
    for i in ids:
        by.setdefault(wdoc[i], []).append(vals_by_id[i])
    return float(np.mean([np.mean(v) for v in by.values()])), by

print("\nDocument-weighted accuracy:")
means = {}
for m in methods:
    mval = {i: rows[i][m] for i in ids}
    mu, _ = doc_weighted(mval)
    means[m] = mu
    print(f"  {m:24s} {mu:.4f}")
fa, _ = doc_weighted({i: rows[i]["field_auroc_proxy"] for i in ids})
print(f"  {'field(argmax==label)':24s} {fa:.4f}")

# paired local - global_learned, clustered by document
def clustered_test(a_key, b_key, B=10000, seed=0):
    rng = np.random.default_rng(seed)
    docs = {}
    for i in ids:
        docs.setdefault(wdoc[i], []).append(rows[i][a_key] - rows[i][b_key])
    doc_ids = list(docs)
    doc_means = np.array([np.mean(docs[d]) for d in doc_ids])
    point = float(np.mean(doc_means))
    # cluster bootstrap CI
    boot = []
    n = len(doc_ids)
    for _ in range(B):
        idx = rng.integers(0, n, n)
        boot.append(np.mean(doc_means[idx]))
    lo, hi = np.percentile(boot, [2.5, 97.5])
    # sign-flip permutation over documents
    cnt = 0
    for _ in range(B):
        signs = rng.choice([-1, 1], n)
        if abs(np.mean(signs * doc_means)) >= abs(point):
            cnt += 1
    p = (cnt + 1) / (B + 1)
    dz = point / (np.std(doc_means) + 1e-12)
    return point, (lo, hi), p, dz, n

print("\nPaired vs local_evidence (document-clustered):")
comps = ["global_learned", "equal", "best_single_evidence", "oracle_labels",
         "shuffled_positions"]
if "global_independent" in rows[ids[0]]:
    comps.insert(1, "global_independent")
for b in comps:
    pt, (lo, hi), p, dz, ndoc = clustered_test("local_evidence", b)
    star = "***" if p < 1e-3 else "**" if p < 1e-2 else "*" if p < 0.05 else "ns"
    print(f"  local - {b:22s} {pt:+.4f}  CI[{lo:+.4f},{hi:+.4f}]  p={p:.3f} {star}  dz={dz:+.2f}  ({ndoc} docs)")

out = {"n_windows": len(ids), "n_docs": len(set(wdoc[i] for i in ids)),
       "means": means, "field": fa}
(RUN / "pilot_summary.json").write_text(json.dumps(out, indent=2))
print("\nwrote", RUN / "pilot_summary.json")

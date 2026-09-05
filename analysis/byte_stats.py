#!/usr/bin/env python
"""Paired statistical analysis of a multi-expert decode run.

Input: ``<compose_run>/decode_*/per_doc_metrics.csv`` (one row per
document x method). Documents are the paired unit; only the per-position
prior differs across methods, so paired differences isolate the field.

For every comparison (local_evidence vs each baseline/control) on the
primary metric and per-regime metrics: mean paired difference, 95%
bootstrap CI, two-sided permutation p, Cohen dz, win/tie/loss.

Outputs into the decode dir: statistical_report.md, stats_summary.json,
method_bars.png.
"""

from __future__ import annotations

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path

import numpy as np


def parse_args():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--decode-dir", type=str, required=True)
    p.add_argument("--primary", type=str, default="edit_acc")
    p.add_argument("--n-boot", type=int, default=10000)
    p.add_argument("--n-perm", type=int, default=10000)
    p.add_argument("--seed", type=int, default=0)
    return p.parse_args()


def paired_stats(a: np.ndarray, b: np.ndarray, n_boot, n_perm, rng):
    """a, b: per-doc metric arrays (aligned). NaNs dropped pairwise."""
    ok = ~(np.isnan(a) | np.isnan(b))
    a, b = a[ok], b[ok]
    d = a - b
    n = d.size
    if n == 0:
        return None
    mean = float(d.mean())
    # bootstrap CI
    idx = rng.integers(0, n, size=(n_boot, n))
    boots = d[idx].mean(axis=1)
    lo, hi = np.percentile(boots, [2.5, 97.5])
    # sign-flip permutation
    signs = rng.integers(0, 2, size=(n_perm, n)) * 2 - 1
    perm = (d[None, :] * signs).mean(axis=1)
    p = float((np.abs(perm) >= abs(mean)).mean() + 1.0 / n_perm)
    sd = float(d.std(ddof=1)) if n > 1 else float("nan")
    dz = mean / sd if sd and sd > 0 else float("nan")
    return {
        "n": int(n), "mean_diff": mean,
        "ci_low": float(lo), "ci_high": float(hi),
        "perm_p": min(p, 1.0), "cohen_dz": float(dz),
        "win": int((d > 0).sum()), "tie": int((d == 0).sum()),
        "loss": int((d < 0).sum()),
    }


def main():
    args = parse_args()
    decode_dir = Path(args.decode_dir)
    rng = np.random.default_rng(args.seed)

    rows = list(csv.DictReader(open(decode_dir / "per_doc_metrics.csv")))
    metrics = [c for c in rows[0].keys() if c not in ("id", "method")]
    by_method: dict[str, dict[str, dict[str, float]]] = defaultdict(dict)
    for r in rows:
        by_method[r["method"]][r["id"]] = {
            m: float(r[m]) if r[m] not in ("", "nan") else float("nan")
            for m in metrics}
    methods = sorted(by_method)
    ids = sorted(by_method["local_evidence"])

    def col(method, metric):
        return np.array([by_method[method][i][metric] for i in ids])

    mean_table = {m: {k: float(np.nanmean(col(m, k))) for k in metrics}
                  for m in methods}

    baselines = [m for m in methods if m != "local_evidence"]
    comparisons = {}
    for b in baselines:
        comparisons[f"local_evidence__vs__{b}"] = {
            args.primary: paired_stats(col("local_evidence", args.primary),
                                       col(b, args.primary),
                                       args.n_boot, args.n_perm, rng)}
    # Region-conditional details for the key baselines.
    region_metrics = [m for m in metrics if m.endswith("_region_acc")]
    for b in ["equal", "best_single_evidence", "global_learned"]:
        if b not in by_method:
            continue
        for rm in region_metrics:
            comparisons[f"local_evidence__vs__{b}"][rm] = paired_stats(
                col("local_evidence", rm), col(b, rm),
                args.n_boot, args.n_perm, rng)

    out = {"decode_dir": str(decode_dir), "n_docs": len(ids),
           "primary": args.primary, "means_by_method": mean_table,
           "paired": comparisons,
           "n_boot": args.n_boot, "n_perm": args.n_perm, "seed": args.seed}
    (decode_dir / "stats_summary.json").write_text(
        json.dumps(out, indent=2, sort_keys=True) + "\n", encoding="utf-8")

    def stars(p):
        return "***" if p < 1e-3 else "**" if p < 0.01 else "*" if p < 0.05 else "ns"

    lines = ["# Paired statistical analysis (multi-expert decode)", "",
             f"- decode dir: `{decode_dir}`  documents: {len(ids)}",
             f"- bootstrap {args.n_boot}, permutation {args.n_perm}, CI 95%", "",
             f"## Mean {args.primary} by method", "",
             "| method | " + " | ".join(metrics) + " |",
             "|---|" + "---|" * len(metrics)]
    for m in sorted(methods, key=lambda mm: -mean_table[mm][args.primary]):
        lines.append("| " + m + " | " +
                     " | ".join(f"{mean_table[m][k]:.4f}" for k in metrics) + " |")
    lines += ["", f"## Paired comparisons on {args.primary} (local_evidence - baseline)", "",
              "| baseline | mean diff | 95% CI | perm p | dz | win/tie/loss | sig |",
              "|---|---|---|---|---|---|---|"]
    order = sorted(baselines,
                   key=lambda b: -(comparisons[f"local_evidence__vs__{b}"]
                                   [args.primary] or {}).get("mean_diff", 0))
    for b in order:
        s = comparisons[f"local_evidence__vs__{b}"][args.primary]
        if not s:
            continue
        lines.append(
            f"| {b} | {s['mean_diff']:+.4f} | [{s['ci_low']:+.4f}, {s['ci_high']:+.4f}] "
            f"| {s['perm_p']:.4g} | {s['cohen_dz']:+.3f} "
            f"| {s['win']}/{s['tie']}/{s['loss']} | {stars(s['perm_p'])} |")
    lines += ["", "## Region-conditional paired differences (local - baseline)", ""]
    for b in ["equal", "best_single_evidence", "global_learned"]:
        key = f"local_evidence__vs__{b}"
        if key not in comparisons:
            continue
        for rm in region_metrics:
            s = comparisons[key].get(rm)
            if s:
                lines.append(f"- vs {b}, {rm}: {s['mean_diff']:+.4f} "
                             f"[{s['ci_low']:+.4f}, {s['ci_high']:+.4f}] "
                             f"p={s['perm_p']:.4g} {stars(s['perm_p'])}")
    (decode_dir / "statistical_report.md").write_text("\n".join(lines) + "\n",
                                                      encoding="utf-8")

    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        ms = sorted(methods, key=lambda mm: -mean_table[mm][args.primary])
        vals = [mean_table[m][args.primary] for m in ms]
        fig, ax = plt.subplots(figsize=(9, 4))
        colors = ["#2b6cb0" if m == "local_evidence" else "#a0aec0" for m in ms]
        ax.bar(range(len(ms)), vals, color=colors)
        ax.set_xticks(range(len(ms)))
        ax.set_xticklabels(ms, rotation=35, ha="right", fontsize=8)
        ax.set_ylabel(args.primary)
        ax.set_title("Masked-token accuracy by method (identical decoder)")
        fig.tight_layout()
        fig.savefig(decode_dir / "method_bars.png", dpi=160)
    except Exception as exc:  # pragma: no cover
        print(f"[stats] plot skipped: {exc}")

    print("\n".join(lines[:40]))
    print(f"[stats] wrote {decode_dir}/statistical_report.md")


if __name__ == "__main__":
    main()

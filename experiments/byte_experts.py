#!/usr/bin/env python
"""Recover per-position composition fields over m experts for corrupted docs.

For every corrupted window this script:
  1. recovers the local evidence field lambda_l in the m-simplex
     (NELBO-gap gradient + multiplicative weights + optional TV smoothing,
     via the shared ``localcomp`` machinery, which is [L, E]-general),
  2. derives the baseline fields: equal, global_learned (collapse of the
     local field; PackLLM-style test-time global weight), one vertex per
     expert, best_single_evidence (DiME-style vertex selection by own
     posterior NELBO), and oracle_lambda (one-hot from exact labels),
  3. saves all fields to lambda_arrays.npz/json for the decoder script.

No reconstruction happens here: decoding is centralized in
``byte_decode.py`` so every method is compared under an identical decoder.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch

CODE_ROOT = Path(__file__).resolve().parents[1]   # the directory holding localcomp/
os.environ.setdefault("DFM_RUNS_DIR", str(CODE_ROOT / "runs"))
sys.path.insert(0, str(CODE_ROOT))

from localcomp import byte_composition as C  # noqa: E402
from localcomp import runs as run_utils  # noqa: E402
try:  # plotting is optional and pulls in matplotlib
    from localcomp.plots import plot_nelbo_gap  # noqa: E402
except ImportError:  # pragma: no cover
    plot_nelbo_gap = None  # noqa: E402
from localcomp import decoding, fields, metrics  # noqa: E402
from localcomp.experts import loading as M  # noqa: E402
M.equal_field = fields.equal_field
M.vertex_field = fields.vertex_field
M.oracle_field = fields.oracle_field
M.hard_threshold_field = fields.hard_threshold_field
M.shuffle_position_field = fields.shuffle_position_field
M.one_step_decode = decoding.one_step_decode
M.iterative_decode = decoding.iterative_decode
M.token_accuracy = metrics.token_accuracy
M.region_accuracies = metrics.region_accuracies


def parse_args():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--expert", action="append", required=True,
                   metavar="LABEL=CKPT",
                   help="repeat per expert, order = lambda columns, "
                        "e.g. --expert prose=... --expert code=... --expert config=...")
    p.add_argument("--eval-jsonl", type=str, required=True)
    p.add_argument("--config", type=str, default=None)
    p.add_argument("--device", type=str, default="cuda")
    p.add_argument("--max-docs", type=int, default=None)
    p.add_argument("--iters", type=int, default=None)
    p.add_argument("--eta", type=float, default=None)
    p.add_argument("--sample-batch", type=int, default=None)
    p.add_argument("--sampler-steps", type=int, default=None)
    p.add_argument("--n-time-samples", type=int, default=None)
    p.add_argument("--rho", type=float, default=None)
    p.add_argument("--smoothing", choices=["none", "window", "tv"], default=None)
    p.add_argument("--tau", type=float, default=None)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--global-independent", action="store_true",
                   help="also optimise a genuinely independent global weight: its own "
                        "initialisation, its own particles drawn under its own current "
                        "global field, its own updates. The default 'global_learned' is "
                        "the position-average of OUR local field, so it is not an "
                        "arms-length baseline.")
    return p.parse_args()


DEFAULTS = dict(iters=30, eta=1.0, sample_batch=48, sampler_steps=8,
                n_time_samples=4, rho=1.0, smoothing="tv", tau=0.6,
                alpha=0.5, window=2, bse_sample_batch=16)


def resolve_config(args) -> dict:
    cfg = dict(DEFAULTS)
    if args.config:
        cfg.update(run_utils.load_yaml(args.config))
    for k in ["iters", "eta", "sample_batch", "sampler_steps",
              "n_time_samples", "rho", "smoothing", "tau"]:
        v = getattr(args, k)
        if v is not None:
            cfg[k] = v
    return cfg


def main():
    args = parse_args()
    cfg = resolve_config(args)
    device = run_utils.pick_device(args.device)
    run_utils.seed_everything(args.seed)

    labels, ckpts = [], []
    for spec in args.expert:
        lab, _, path = spec.partition("=")
        if not path:
            raise SystemExit(f"--expert must be LABEL=CKPT, got {spec!r}")
        labels.append(lab)
        ckpts.append(path)
    labels = tuple(labels)
    E = len(labels)

    run_dir = run_utils.make_run_dir("compose")
    run_utils.record_run(run_dir, {"args": vars(args), "config": cfg,
                                   "expert_labels": list(labels)})
    print(f"[multi_compose] run dir: {run_dir}  experts={labels}")

    models, tok, mcfg, scheduler = M.load_experts(ckpts, device)
    block_size, mask_id, vocab_size = mcfg["block_size"], mcfg["mask_id"], mcfg["vocab_size"]

    docs = []
    with open(args.eval_jsonl, "r", encoding="utf-8") as fh:
        for line in fh:
            if line.strip():
                docs.append(json.loads(line))
    if args.max_docs:
        docs = docs[: args.max_docs]
    print(f"[multi_compose] {len(docs)} docs  E={E}  block={block_size}")

    smoothing = None if cfg["smoothing"] == "none" else {
        "method": cfg["smoothing"], "tau": cfg["tau"],
        "alpha": cfg.get("alpha", 0.5), "window": cfg.get("window", 2),
    }

    all_fields: dict[str, dict[str, list]] = {}
    bse_records = []
    field_agreement = []
    t0 = time.perf_counter()

    for di, doc in enumerate(docs):
        doc_id = doc.get("id", f"doc_{di}")
        channel = doc.get("corruption", {"kind": "mask", "rate": 0.2})
        y = torch.tensor(doc["corrupted_ids"], dtype=torch.long, device=device)
        edit_mask = torch.tensor(doc["edit_mask"], dtype=torch.bool, device=device)

        lam_local, hist = C.recover_lambda_document(
            models, scheduler, mask_id, vocab_size, y, edit_mask, channel,
            block_size=block_size, device=device, iters=cfg["iters"],
            eta=cfg["eta"], sample_batch=cfg["sample_batch"],
            sampler_steps=cfg["sampler_steps"],
            n_time_samples=cfg["n_time_samples"], rho=cfg["rho"],
            smoothing=smoothing,
        )

        bse_idx, bse_scores = M.best_single_by_evidence(
            models, scheduler, mask_id, vocab_size, y, edit_mask, channel,
            block_size=block_size, device=device,
            sample_batch=cfg["bse_sample_batch"],
            sampler_steps=cfg["sampler_steps"],
            n_time_samples=cfg["n_time_samples"], rho=cfg["rho"],
        )
        bse_records.append({"id": doc_id, "picked": labels[bse_idx],
                            "own_nelbo_by_expert": dict(zip(labels, bse_scores))})

        fields = {
            "local_evidence": lam_local,
            "global_learned": C.global_lambda_from_local(lam_local),
            "equal": M.equal_field(block_size, E),
            "best_single_evidence": M.vertex_field(block_size, E, bse_idx),
        }
        if args.global_independent:
            fields["global_independent"] = C.recover_global_independent(
                models, scheduler, mask_id, vocab_size, y, edit_mask, channel,
                block_size=block_size, device=device,
                iters=cfg["iters"], eta=cfg["eta"],
                sample_batch=cfg["sample_batch"],
                sampler_steps=cfg["sampler_steps"],
                n_time_samples=cfg["n_time_samples"], rho=cfg["rho"],
            )
        for i, lab in enumerate(labels):
            fields[f"{lab}_only"] = M.vertex_field(block_size, E, i)
        if "region_labels" in doc:
            fields["oracle_lambda"] = M.oracle_field(
                doc["region_labels"][:block_size], labels)
            pred = np.array(labels)[lam_local.argmax(axis=1)]
            true = np.array(doc["region_labels"][:block_size])
            field_agreement.append(float((pred == true).mean()))

        all_fields[doc_id] = {k: v.tolist() for k, v in fields.items()}
        if di == 0:
            plot_nelbo_gap(run_dir / "nelbo_gap.png", hist)
        mean_w = lam_local.mean(axis=0)
        print(f"  doc {di+1}/{len(docs)} {doc_id} "
              f"lambda_mean={{{', '.join(f'{l}:{w:.2f}' for l, w in zip(labels, mean_w))}}} "
              f"best_single={labels[bse_idx]}")

    runtime = time.perf_counter() - t0
    np.savez(run_dir / "lambda_arrays.npz",
             **{f"{doc_id}__{m}": np.array(v)
                for doc_id, fs in all_fields.items() for m, v in fs.items()})
    run_utils.save_json(run_dir / "lambda_arrays.json", all_fields)
    run_utils.save_json(run_dir / "best_single_evidence.json", bse_records)

    summary = {
        "n_docs": len(docs), "runtime_s": runtime, "config": cfg,
        "expert_labels": list(labels), "expert_ckpts": ckpts,
        "block_size": block_size, "device": device,
        "eval_jsonl": args.eval_jsonl,
        "field_agreement_mean": (float(np.mean(field_agreement))
                                 if field_agreement else None),
        "best_single_evidence_counts": {
            lab: sum(1 for r in bse_records if r["picked"] == lab) for lab in labels},
        "honesty_notes": [
            "DFM NELBO is a surrogate for -log q_i, used only via differences.",
            "Composed sampler is an approximate composed-logit denoiser.",
            "Decoding/metrics happen in byte_decode.py under one decoder.",
        ],
    }
    run_utils.save_json(run_dir / "summary.json", summary)
    print(f"[multi_compose] field agreement mean: {summary['field_agreement_mean']}")
    print(f"[multi_compose] best-single picks: {summary['best_single_evidence_counts']}")
    print(f"[multi_compose] runtime {runtime:.1f}s. results in {run_dir}")


if __name__ == "__main__":
    main()

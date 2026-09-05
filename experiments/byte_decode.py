#!/usr/bin/env python
"""Decode every method's lambda field under ONE decoder and score it.

Reads ``lambda_arrays.npz`` from a ``byte_experts.py`` run, adds
the control fields derived from the recovered local field
(shuffled_lambda_position, shuffled_lambda_document, hard_threshold_lambda),
then reconstructs every document under every method with the SAME decoder:

  one_step    argmax fill from composed logits at a single time t_dec
  iterative   confidence-based remasking over an annealed time schedule

Only the per-position prior differs across methods; experts, windows,
corruption, and decoder schedule are identical, so paired per-document
differences isolate the field. Outputs go to
``<compose_run>/decode_<decoder>/``: metrics.csv, per_doc_metrics.csv,
summary.json, samples.jsonl.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import sys
from pathlib import Path

import numpy as np
import torch

CODE_ROOT = Path(__file__).resolve().parents[1]   # the directory holding localcomp/
os.environ.setdefault("DFM_RUNS_DIR", str(CODE_ROOT / "runs"))
sys.path.insert(0, str(CODE_ROOT))

from localcomp import byte_composition as C  # noqa: E402
from localcomp import runs as run_utils  # noqa: E402
from localcomp import decoding, fields, metrics  # noqa: E402
from localcomp.experts import loading as M  # noqa: E402
# The expert loader and the field/decoder/metric helpers are separate modules
# here; bind them onto one namespace so the driver below reads as one stage.
M.shuffle_position_field = fields.shuffle_position_field
M.hard_threshold_field = fields.hard_threshold_field
M.one_step_decode = decoding.one_step_decode
M.iterative_decode = decoding.iterative_decode
M.token_accuracy = metrics.token_accuracy
M.region_accuracies = metrics.region_accuracies


def parse_args():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--compose-run", type=str, required=True)
    p.add_argument("--eval-jsonl", type=str, default=None,
                   help="defaults to the one recorded in the compose summary")
    p.add_argument("--expert", action="append", default=None,
                   metavar="LABEL=CKPT",
                   help="defaults to the experts recorded in the compose summary")
    p.add_argument("--decoder", choices=["one_step", "iterative"], default="iterative")
    p.add_argument("--t-dec", type=float, default=0.9, help="one_step decode time")
    p.add_argument("--steps", type=int, default=12, help="iterative rounds")
    p.add_argument("--t-hi", type=float, default=0.95)
    p.add_argument("--t-lo", type=float, default=0.05)
    p.add_argument("--batch-docs", type=int, default=32)
    p.add_argument("--shuffle-seed", type=int, default=1234)
    p.add_argument("--device", type=str, default="cuda")
    p.add_argument("--max-docs", type=int, default=None)
    return p.parse_args()


def load_docs(path, max_docs):
    docs = []
    with open(path, "r", encoding="utf-8") as fh:
        for line in fh:
            if line.strip():
                docs.append(json.loads(line))
    return docs[:max_docs] if max_docs else docs


def main():
    args = parse_args()
    compose_run = Path(args.compose_run)
    summary = json.loads((compose_run / "summary.json").read_text())
    labels = tuple(summary["expert_labels"])
    E = len(labels)
    eval_jsonl = args.eval_jsonl or summary["eval_jsonl"]

    if args.expert:
        ckpts = [s.partition("=")[2] for s in args.expert]
    else:
        ckpts = summary["expert_ckpts"]
    device = run_utils.pick_device(args.device)
    models, tok, mcfg, scheduler = M.load_experts(ckpts, device)
    block_size, mask_id = mcfg["block_size"], mcfg["mask_id"]
    vocab_size = mcfg["vocab_size"]

    docs = load_docs(eval_jsonl, args.max_docs)
    npz = np.load(compose_run / "lambda_arrays.npz")
    rng = np.random.default_rng(args.shuffle_seed)

    # Methods stored by compose + controls derived here.
    stored = sorted({k.split("__", 1)[1] for k in npz.files})
    doc_ids = [d.get("id", f"doc_{i}") for i, d in enumerate(docs)]
    missing = [i for i in doc_ids if f"{i}__local_evidence" not in npz.files]
    if missing:
        raise SystemExit(f"{len(missing)} docs missing from lambda_arrays "
                         f"(first: {missing[:3]}); pass the matching --eval-jsonl")

    locals_ = {i: npz[f"{i}__local_evidence"] for i in doc_ids}
    controls = {}
    # Document shuffle: derangement of local fields across docs.
    perm = rng.permutation(len(doc_ids))
    for k in range(len(doc_ids)):
        if perm[k] == k:
            perm[k], perm[(k + 1) % len(doc_ids)] = perm[(k + 1) % len(doc_ids)], perm[k]
    for k, i in enumerate(doc_ids):
        controls[(i, "shuffled_lambda_position")] = M.shuffle_position_field(locals_[i], rng)
        controls[(i, "shuffled_lambda_document")] = locals_[doc_ids[perm[k]]]
        controls[(i, "hard_threshold_lambda")] = M.hard_threshold_field(locals_[i])

    methods = stored + ["shuffled_lambda_position", "shuffled_lambda_document",
                        "hard_threshold_lambda"]

    def field_for(doc_id, method):
        if method in stored:
            return npz[f"{doc_id}__{method}"]
        return controls[(doc_id, method)]

    out_dir = compose_run / (
        f"decode_{args.decoder}" +
        (f"_t{args.t_dec}" if args.decoder == "one_step" else f"_s{args.steps}"))
    out_dir.mkdir(parents=True, exist_ok=True)
    run_utils.record_run(out_dir, {"args": vars(args), "methods": methods,
                                   "expert_labels": list(labels)})

    per_doc_rows = []
    samples = []
    non_mask_channel = any(d.get("corruption", {}).get("kind") != "mask" for d in docs)
    if non_mask_channel and args.decoder == "iterative":
        raise SystemExit("iterative decoder is defined for the mask channel; "
                         "use --decoder one_step for replace corruption")

    for b0 in range(0, len(docs), args.batch_docs):
        batch = docs[b0:b0 + args.batch_docs]
        ids_b = doc_ids[b0:b0 + args.batch_docs]
        y = torch.tensor(np.array([d["corrupted_ids"] for d in batch]),
                         dtype=torch.long, device=device)
        edit = torch.tensor(np.array([d["edit_mask"] for d in batch]),
                            dtype=torch.bool, device=device)
        clean = np.array([d["clean_ids"] for d in batch])

        for method in methods:
            lam = torch.tensor(
                np.stack([field_for(i, method) for i in ids_b]),
                dtype=torch.float32, device=device)
            if args.decoder == "one_step":
                logC = None
                if non_mask_channel:
                    ch = batch[0].get("corruption", {})
                    logC = C.channel_loglik(y, ch.get("kind", "mask"), vocab_size,
                                            mask_id, ch.get("rate", 0.0))
                xhat = M.one_step_decode(models, lam, y, edit, mask_id,
                                         t_dec=args.t_dec, logC=logC)
            else:
                xhat = M.iterative_decode(models, lam, y, edit, mask_id,
                                          steps=args.steps, t_hi=args.t_hi,
                                          t_lo=args.t_lo)
            xhat_np = xhat.cpu().numpy()
            for k, d in enumerate(batch):
                em = np.array(d["edit_mask"], dtype=bool)
                row = {
                    "id": ids_b[k], "method": method,
                    "edit_acc": M.token_accuracy(xhat_np[k], clean[k], em),
                    "full_acc": M.token_accuracy(xhat_np[k], clean[k]),
                    "known_preserve": M.token_accuracy(xhat_np[k], clean[k], ~em),
                }
                row.update(M.region_accuracies(xhat_np[k], clean[k], em,
                                               d["region_labels"], labels))
                per_doc_rows.append(row)
                if method in ("local_evidence", "equal") and b0 == 0 and k < 4:
                    samples.append({"id": ids_b[k], "method": method,
                                    "clean_text": d.get("clean_text", ""),
                                    "corrupted_text": d.get("corrupted_text", ""),
                                    "recon_text": tok.decode(xhat_np[k].tolist())})
        print(f"[decode] docs {b0 + len(batch)}/{len(docs)} done ({args.decoder})")

    cols = ["edit_acc", "full_acc", "known_preserve"] + \
           [f"{lab}_region_acc" for lab in labels]
    with open(out_dir / "per_doc_metrics.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=["id", "method"] + cols)
        w.writeheader()
        w.writerows(per_doc_rows)

    def nanmean(xs):
        xs = [x for x in xs if not (isinstance(x, float) and np.isnan(x))]
        return float(np.mean(xs)) if xs else float("nan")

    agg = {m: {c: nanmean([r[c] for r in per_doc_rows if r["method"] == m])
               for c in cols} for m in methods}
    with open(out_dir / "metrics.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["method"] + cols)
        for m in sorted(methods, key=lambda mm: -agg[mm]["edit_acc"]):
            w.writerow([m] + [f"{agg[m][c]:.4f}" for c in cols])
    with open(out_dir / "samples.jsonl", "w", encoding="utf-8") as fh:
        for s in samples:
            fh.write(json.dumps(s) + "\n")
    run_utils.save_json(out_dir / "summary.json", {
        "decoder": args.decoder, "params": vars(args), "n_docs": len(docs),
        "expert_labels": list(labels), "metrics_by_method": agg,
        "compose_run": str(compose_run),
    })

    print(f"\n[decode:{args.decoder}] mean masked-token accuracy:")
    for m in sorted(methods, key=lambda mm: -agg[mm]["edit_acc"]):
        print(f"  {m:<26}{agg[m]['edit_acc']:.4f}")
    print(f"[decode] outputs in {out_dir}")


if __name__ == "__main__":
    main()

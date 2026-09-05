#!/usr/bin/env python
"""
P8 eval data: NATURAL mixed documents at token level.

Unlike p2_build_eval (which stitches unrelated wikitext and codeparrot
segments), this reads real developer-written README.md files from the top
GitHub repos (MRiabov/github-top1000-repos-markdown) and labels prose vs code
by their actual fenced-code blocks. Documents are then tokenized *whole* with
the GPT-2 tokenizer via offset mapping, and each token inherits the label of
the characters it covers. Tokens straddling a fence boundary get the majority
label and a boundary flag; flagged tokens count for masked accuracy but are
excluded from region-conditional metrics (reported as boundary_frac).

This closes the "constructed mixtures" objection: the mixing, the boundaries,
and the region shares are all natural. Same experts, channel, and pipeline as
Track A; only the eval data changes.

Writes eval_natural.pt with clean_ids, edit_mask, labels (0 prose, 1 code),
boundary [N,L] bool, and meta.
"""

from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path as _P
_LOCALCOMP_ROOT = _P(__file__).resolve().parents[1]
sys.path.insert(0, str(_LOCALCOMP_ROOT))
from pathlib import Path

import torch

HERE = Path(__file__).resolve()
DECOR = HERE.parents[2]
sys.path.insert(0, str(DECOR))
from localcomp.experts.pretrained import get_tokenizer  # noqa: E402

DATA = HERE.parents[1] / "data"
FENCE = re.compile(r"```.*?```", re.DOTALL)   # fenced code blocks
INDENT = re.compile(r"(?m)^(?: {4}|\t).*(?:\n|$)")  # indented code lines


def char_labels(text):
    """Return a list label[c] in {0 prose, 1 code} for each character."""
    lab = [0] * len(text)
    for m in list(FENCE.finditer(text)) + list(INDENT.finditer(text)):
        for c in range(m.start(), m.end()):
            lab[c] = 1
    return lab


def tokenize_doc(text, tok):
    """Return token ids and per-token (label, boundary) using offset mapping."""
    enc = tok(text, add_special_tokens=False, return_offsets_mapping=True)
    ids = enc["input_ids"]
    offs = enc["offset_mapping"]
    clab = char_labels(text)
    labels, boundary = [], []
    for (a, b) in offs:
        if b <= a:                       # empty span, treat as prose non-boundary
            labels.append(0); boundary.append(False); continue
        span = clab[a:b]
        ones = sum(span)
        labels.append(1 if ones * 2 >= len(span) else 0)
        boundary.append(0 < ones < len(span))
    return ids, labels, boundary


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-windows", type=int, default=256)
    ap.add_argument("--block", type=int, default=512)
    ap.add_argument("--rate", type=float, default=0.3)
    ap.add_argument("--min-share", type=float, default=0.15)
    ap.add_argument("--max-docs", type=int, default=4000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default=str(DATA / "eval_natural.pt"))
    args = ap.parse_args()

    from datasets import load_dataset
    ds = load_dataset("MRiabov/github-top1000-repos-markdown", split="train",
                      streaming=True)
    tok = get_tokenizer()
    g = torch.Generator().manual_seed(args.seed)

    windows, wlabels, wbound = [], [], []
    seen = 0
    for ex in ds:
        if seen >= args.max_docs or len(windows) >= args.n_windows:
            break
        if ex.get("file_rel_repo", "").lower() != "readme.md":
            continue
        text = ex.get("content", "")
        if "```" not in text or len(text) < 1200:
            continue
        seen += 1
        ids, labels, boundary = tokenize_doc(text, tok)
        if len(ids) < args.block:
            continue
        # take non-overlapping blocks; keep those with both regions present
        for s in range(0, len(ids) - args.block + 1, args.block):
            sl = slice(s, s + args.block)
            lab = labels[sl]
            share = sum(lab) / len(lab)
            if args.min_share <= share <= 1 - args.min_share:
                windows.append(ids[sl])
                wlabels.append(lab)
                wbound.append(boundary[sl])
                if len(windows) >= args.n_windows:
                    break

    if not windows:
        raise SystemExit("no qualifying natural windows found; widen filters")

    clean = torch.tensor(windows, dtype=torch.long)
    labs = torch.tensor(wlabels, dtype=torch.long)
    bnd = torch.tensor(wbound, dtype=torch.bool)
    mask = torch.rand(clean.shape, generator=g) < args.rate

    meta = {"n_windows": len(windows), "block": args.block, "rate": args.rate,
            "seed": args.seed, "source": "github-top1000-readmes",
            "label_names": ["prose", "code"],
            "docs_scanned": seen,
            "masked_frac": float(mask.float().mean()),
            "code_share": float(labs.float().mean()),
            "boundary_frac": float(bnd.float().mean())}
    torch.save({"clean_ids": clean, "edit_mask": mask, "labels": labs,
                "boundary": bnd, "meta": meta}, args.out)
    import json
    print("meta:", json.dumps(meta, indent=1))
    print("wrote", args.out)


if __name__ == "__main__":
    main()

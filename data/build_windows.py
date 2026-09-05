#!/usr/bin/env python
"""
P2 eval data: mixed prose/code windows at token level with exact labels.

Each window (512 GPT-2 tokens) concatenates alternating segments sliced from
held-out validation documents: prose from wikitext, code from codeparrot.
Because each segment is tokenized separately and labels are assigned to its
tokens directly, labels align exactly (no re-tokenization mismatch), the same
construction as the June mixed-domain data and the byte flagship eval.

Corruption: token-level masking at rate r. A masked position carries no token
information (edit_mask=True there); visible positions are clamped downstream.

Writes data/eval_p2.pt with
  clean_ids [N, L], edit_mask [N, L] (True = masked), labels [N, L]
  (0 = prose, 1 = code), and a meta dict.
"""

from __future__ import annotations

import argparse
import json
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


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-windows", type=int, default=32)
    ap.add_argument("--block", type=int, default=512)
    ap.add_argument("--rate", type=float, default=0.3)
    ap.add_argument("--seg-min", type=int, default=80)
    ap.add_argument("--seg-max", type=int, default=200)
    ap.add_argument("--min-share", type=float, default=0.15)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default=str(DATA / "eval_p2.pt"))
    args = ap.parse_args()

    g = torch.Generator().manual_seed(args.seed)
    tok = get_tokenizer()
    docs = {}
    for i, name in enumerate(["prose", "code"]):
        texts = [json.loads(l)["text"] for l in open(DATA / f"{name}_val.jsonl")]
        toks = [tok(t, add_special_tokens=False)["input_ids"] for t in texts]
        docs[i] = [t for t in toks if len(t) >= args.seg_min]
        print(f"{name}: {len(docs[i])} usable val docs")

    windows, labels = [], []
    while len(windows) < args.n_windows:
        ids, lab = [], []
        dom = int(torch.randint(0, 2, (1,), generator=g))
        while len(ids) < args.block:
            seg_len = int(torch.randint(args.seg_min, args.seg_max + 1, (1,),
                                        generator=g))
            doc = docs[dom][int(torch.randint(0, len(docs[dom]), (1,),
                                              generator=g))]
            if len(doc) > seg_len:
                s = int(torch.randint(0, len(doc) - seg_len, (1,), generator=g))
                seg = doc[s:s + seg_len]
            else:
                seg = doc
            ids.extend(seg)
            lab.extend([dom] * len(seg))
            dom = 1 - dom
        ids, lab = ids[:args.block], lab[:args.block]
        share = sum(lab) / len(lab)
        if args.min_share <= share <= 1 - args.min_share:
            windows.append(ids)
            labels.append(lab)

    clean = torch.tensor(windows, dtype=torch.long)
    labs = torch.tensor(labels, dtype=torch.long)
    mask = torch.rand(clean.shape, generator=g) < args.rate

    meta = {"n_windows": args.n_windows, "block": args.block,
            "rate": args.rate, "seed": args.seed,
            "label_names": ["prose", "code"],
            "masked_frac": float(mask.float().mean()),
            "code_share": float(labs.float().mean())}
    torch.save({"clean_ids": clean, "edit_mask": mask, "labels": labs,
                "meta": meta}, args.out)
    print("meta:", json.dumps(meta, indent=1))
    print("wrote", args.out)


if __name__ == "__main__":
    main()

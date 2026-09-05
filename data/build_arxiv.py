#!/usr/bin/env python
"""
P9 (prose + LaTeX math) corpora and eval from proof-pile arXiv .tex sources.

Motivation: Phase 0 showed the natural README/notebook tie is a weak
expert-separation problem, not a field-variation one. English prose and LaTeX
math are lexically far apart and co-occur naturally in every paper, so experts
specialized to each region should separate strongly and give local composition
real headroom.

Splits each arXiv document into two token streams by math-environment spans:
  label 0 = prose  (text outside math)
  label 1 = math   (inline $...$, \\(...\\), display $$...$$, \\[...\\],
                    and \\begin{equation|align|gather|...}...\\end{...})

Writes fine-tuning corpora (arxprose_/arxmath_ train+val jsonl, disjoint docs
from the eval) and eval_arxiv.pt (held-out whole docs, GPT-2 offset-mapping
token labels + boundary flags + window->doc map), mirroring the p8/p9 builders.
"""
from __future__ import annotations
import argparse
import gzip
import json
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
REPO = "hoskinson-center/proof-pile"

# math spans (order matters: match display/env before inline single-$)
MATH_PATTERNS = [
    re.compile(r"\\begin\{(equation|align|gather|multline|eqnarray|displaymath|"
               r"math|alignat|flalign)\*?\}.*?\\end\{\1\*?\}", re.DOTALL),
    re.compile(r"\$\$.*?\$\$", re.DOTALL),
    re.compile(r"\\\[.*?\\\]", re.DOTALL),
    re.compile(r"\\\(.*?\\\)", re.DOTALL),
    re.compile(r"(?<!\$)\$(?!\$)(?:\\.|[^$\\])+?\$", re.DOTALL),  # inline $...$
]


def math_char_labels(text):
    lab = [0] * len(text)
    for pat in MATH_PATTERNS:
        for m in pat.finditer(text):
            for c in range(m.start(), m.end()):
                lab[c] = 1
    return lab


def extract_streams(text, clab):
    """Return (prose_text, math_text): contiguous runs of each label, joined."""
    prose, math, cur, curlab = [], [], [], (clab[0] if clab else 0)
    for ch, lb in zip(text, clab):
        if lb != curlab:
            (prose if curlab == 0 else math).append("".join(cur))
            cur, curlab = [], lb
        cur.append(ch)
    if cur:
        (prose if curlab == 0 else math).append("".join(cur))
    return "\n".join(s.strip() for s in prose if len(s.strip()) > 20), \
           "\n".join(s.strip() for s in math if len(s.strip()) > 5)


def iter_arxiv(paths, limit):
    n = 0
    for p in paths:
        with gzip.open(p, "rt") as f:
            for line in f:
                try:
                    r = json.loads(line)
                except Exception:
                    continue
                if str(r.get("meta", {}).get("config", "")).lower() != "arxiv":
                    continue
                txt = r.get("text", "")
                if "\\begin{" not in txt and "$" not in txt:
                    continue
                yield txt
                n += 1
                if n >= limit:
                    return


def tokenize_doc(text, clab, tok):
    enc = tok(text, add_special_tokens=False, return_offsets_mapping=True)
    ids, offs = enc["input_ids"], enc["offset_mapping"]
    labels, boundary = [], []
    for (a, b) in offs:
        if b <= a:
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
    ap.add_argument("--min-share", type=float, default=0.25)
    ap.add_argument("--max-windows-per-doc", type=int, default=4)
    ap.add_argument("--train-docs", type=int, default=4000)
    ap.add_argument("--eval-docs", type=int, default=400)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    from huggingface_hub import hf_hub_download
    tok = get_tokenizer()

    # eval from dev shard (held out from train), corpora from train shards 0,1
    dev = hf_hub_download(REPO, "dev/proofpile_dev.jsonl.gz", repo_type="dataset")
    tr = [hf_hub_download(REPO, f"train/proofpile_train_{i}.jsonl.gz",
                          repo_type="dataset") for i in (0, 1)]

    # ---- fine-tuning corpora ----
    prose_docs, math_docs = [], []
    for txt in iter_arxiv(tr, args.train_docs):
        clab = math_char_labels(txt)
        pr, ma = extract_streams(txt, clab)
        if len(pr) > 200:
            prose_docs.append(pr)
        if len(ma) > 200:
            math_docs.append(ma)

    def write_split(docs, name):
        n_val = max(1, len(docs) // 20)
        val, train = docs[:n_val], docs[n_val:]
        with open(DATA / f"{name}_train.jsonl", "w") as f:
            for d in train:
                f.write(json.dumps({"text": d}) + "\n")
        with open(DATA / f"{name}_val.jsonl", "w") as f:
            for d in val:
                f.write(json.dumps({"text": d}) + "\n")
        print(f"{name}: {len(train)} train / {len(val)} val docs")

    write_split(prose_docs, "arxprose")
    write_split(math_docs, "arxmath")

    # ---- eval: held-out whole docs, per-token prose/math labels ----
    g = torch.Generator().manual_seed(args.seed)
    windows, wlab, wbnd, wdoc = [], [], [], []
    dcount = 0
    for txt in iter_arxiv([dev], args.eval_docs):
        if len(windows) >= args.n_windows:
            break
        clab = math_char_labels(txt)
        if sum(clab) < 50:  # need some math
            continue
        ids, labels, boundary = tokenize_doc(txt, clab, tok)
        if len(ids) < args.block:
            continue
        doc_id = f"arxiv_dev_{dcount}"; dcount += 1
        taken = 0
        for s in range(0, len(ids) - args.block + 1, args.block):
            if taken >= args.max_windows_per_doc:
                break
            sl = slice(s, s + args.block)
            lab = labels[sl]
            share = sum(lab) / len(lab)
            if args.min_share <= share <= 1 - args.min_share:
                windows.append(ids[sl]); wlab.append(lab)
                wbnd.append(boundary[sl]); wdoc.append(doc_id)
                taken += 1
                if len(windows) >= args.n_windows:
                    break

    if not windows:
        raise SystemExit("no qualifying arxiv windows; loosen filters")
    clean = torch.tensor(windows, dtype=torch.long)
    labs = torch.tensor(wlab, dtype=torch.long)
    bnd = torch.tensor(wbnd, dtype=torch.bool)
    mask = torch.rand(clean.shape, generator=g) < args.rate
    meta = {"n_windows": len(windows), "block": args.block, "rate": args.rate,
            "seed": args.seed, "source": REPO + " (arxiv)",
            "label_names": ["prose", "math"], "n_docs": len(set(wdoc)),
            "min_share_filter": args.min_share,
            "masked_frac": float(mask.float().mean()),
            "code_share": float(labs.float().mean()),  # here = math share
            "boundary_frac": float(bnd.float().mean())}
    torch.save({"clean_ids": clean, "edit_mask": mask, "labels": labs,
                "boundary": bnd, "window_repo": wdoc, "meta": meta},
               DATA / "eval_arxiv.pt")
    (DATA / "arxiv_window_doc.json").write_text(json.dumps(wdoc))
    print("eval meta:", json.dumps(meta, indent=1))
    import numpy as np
    srs = []
    for i in range(labs.shape[0]):
        keep = ~bnd[i].numpy(); lk = labs[i].numpy()[keep]
        if lk.size > 1:
            srs.append(float((lk[1:] != lk[:-1]).mean()))
    print(f"switch_rate mean={np.mean(srs):.4f}  math_share={meta['code_share']:.3f}  "
          f"n_docs={meta['n_docs']}")
    print("wrote eval_arxiv.pt")


if __name__ == "__main__":
    main()

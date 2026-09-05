#!/usr/bin/env python
"""
P8b: matched-expert corpora from the same natural README distribution.

The p8 natural eval showed the wikitext/codeparrot pool is mismatched to real
READMEs (label oracle 0.553, prose expert 0.484). This builds the matched
pool's training data from the SAME corpus, with held-out repos:

  * re-derives, deterministically, the qualifying-doc order the eval builder
    saw, and reserves the first `--eval-docs` of them (the eval's source
    repos) plus a safety margin,
  * from the REMAINING repos, extracts non-fenced markdown text into
    mdprose_train.jsonl and fenced-block contents into mdcode_train.jsonl,
  * writes val jsonls for probes.

Then fine-tune two experts with the existing recipe (block 512):
  finetune_expert.py --config configs/expert_mdprose.yaml   (and mdcode)
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve()
DATA = HERE.parents[1] / "data"
FENCE = re.compile(r"```.*?```", re.DOTALL)


def spans(text):
    """Split into (kind, chunk) with kind in {prose, code} by fences."""
    out, pos = [], 0
    for m in FENCE.finditer(text):
        if m.start() > pos:
            out.append(("prose", text[pos:m.start()]))
        body = text[m.start():m.end()]
        body = "\n".join(body.split("\n")[1:-1])   # strip fence lines
        if body.strip():
            out.append(("code", body))
        pos = m.end()
    if pos < len(text):
        out.append(("prose", text[pos:]))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--eval-docs", type=int, default=96)
    ap.add_argument("--margin", type=int, default=32)
    ap.add_argument("--train-docs", type=int, default=3000)
    ap.add_argument("--val-docs", type=int, default=60)
    args = ap.parse_args()

    import hashlib
    from datasets import load_dataset

    def repo_of(ex):
        """Repository identity. Prefer an explicit field; else derive from the path."""
        for k in ("repo", "repo_name", "repository", "repo_id"):
            if ex.get(k):
                return str(ex[k])
        full = ex.get("file_path") or ex.get("path") or ex.get("file_rel_repo", "")
        return "/".join(str(full).split("/")[:2]) or "unknown"

    ds = load_dataset("MRiabov/github-top1000-repos-markdown", split="train",
                      streaming=True)

    # Pass 1: find the repositories that contribute an eval-shaped README. ALL files
    # from these repositories are reserved, not just the README, so no file from an
    # evaluation repository can leak into train or validation.
    eval_repos, qual = set(), 0
    cached = []
    for ex in ds:
        rel = ex.get("file_rel_repo", "").lower()
        if not rel.endswith(".md"):
            continue
        text = ex.get("content", "")
        cached.append((repo_of(ex), rel, text))
        if rel == "readme.md" and "```" in text and len(text) >= 1200:
            qual += 1
            if qual <= args.eval_docs + args.margin:
                eval_repos.add(repo_of(ex))

    # Pass 2: build train/val from the REMAINING repositories only, with exact and
    # normalized-text deduplication. Save a manifest of repo ids and content hashes.
    files = {k: open(DATA / f"{k}.jsonl", "w")
             for k in ["mdprose_train", "mdcode_train", "mdprose_val", "mdcode_val"]}
    counts = {k: 0 for k in files}
    chars = {k: 0 for k in files}
    seen_exact, seen_norm = set(), set()
    train_repos, dup_exact, dup_norm, taken = set(), 0, 0, 0

    def norm(t):
        return " ".join(t.lower().split())

    for repo, rel, text in cached:
        if repo in eval_repos:
            continue                                   # whole eval repo reserved
        if "```" not in text or len(text) < 400:
            continue
        if taken >= args.train_docs + args.val_docs:
            break
        taken += 1
        split = "val" if taken <= args.val_docs else "train"
        train_repos.add(repo)
        for kind, chunk in spans(text):
            if len(chunk.strip()) < (80 if kind == "code" else 200):
                continue
            h = hashlib.sha1(chunk.encode()).hexdigest()
            hn = hashlib.sha1(norm(chunk).encode()).hexdigest()
            if h in seen_exact:
                dup_exact += 1; continue
            if hn in seen_norm:
                dup_norm += 1; continue
            seen_exact.add(h); seen_norm.add(hn)
            key = ("mdprose_" if kind == "prose" else "mdcode_") + split
            files[key].write(json.dumps({"text": chunk, "repo": repo}) + "\n")
            counts[key] += 1
            chars[key] += len(chunk)
    for f in files.values():
        f.close()

    overlap = sorted(eval_repos & train_repos)
    manifest = {"eval_repos": sorted(eval_repos), "n_eval_repos": len(eval_repos),
                "n_train_repos": len(train_repos),
                "repo_overlap_train_eval": overlap,
                "dup_exact_dropped": dup_exact, "dup_norm_dropped": dup_norm,
                "qualifying_seen": qual, "docs_used": taken, "spans": counts,
                "megachars": {k: round(v / 1e6, 1) for k, v in chars.items()}}
    json.dump(manifest, open(DATA / "natural_split_manifest.json", "w"), indent=1)
    assert not overlap, f"leakage: {len(overlap)} repos in both eval and train"
    print(json.dumps(manifest, indent=1))


if __name__ == "__main__":
    main()

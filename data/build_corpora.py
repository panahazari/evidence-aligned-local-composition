#!/usr/bin/env python
"""
P1 data: build prose and code corpora for the FS-DFM expert fine-tunes.

Writes JSONL files (one document per line, {"text": ...}) so code keeps its
internal newlines through the fine-tune loader:

  data/prose_train.jsonl, data/prose_val.jsonl   (wikitext-103 paragraphs)
  data/code_train.jsonl,  data/code_val.jsonl    (codeparrot-clean python files)

Runs on the login node (CPU, streaming).
"""

from __future__ import annotations

import json
from pathlib import Path

TARGET_CHARS = 40_000_000
VAL_FRACTION = 0.05

OUT = Path(__file__).resolve().parents[1] / "data"
OUT.mkdir(parents=True, exist_ok=True)


def write_split(name, docs_iter, target_chars):
    train_f = open(OUT / f"{name}_train.jsonl", "w")
    val_f = open(OUT / f"{name}_val.jsonl", "w")
    total, n_train, n_val = 0, 0, 0
    for i, text in enumerate(docs_iter):
        rec = json.dumps({"text": text})
        if i % int(1 / VAL_FRACTION) == 0:
            val_f.write(rec + "\n"); n_val += 1
        else:
            train_f.write(rec + "\n"); n_train += 1
            total += len(text)
        if total >= target_chars:
            break
    train_f.close(); val_f.close()
    print(f"{name}: {n_train} train docs ({total/1e6:.1f}M chars), {n_val} val docs")


def prose_docs():
    from datasets import load_dataset
    ds = load_dataset("Salesforce/wikitext", name="wikitext-103-raw-v1",
                      split="train")
    for t in ds["text"]:
        t = t.strip()
        # skip headings ("= Title =") and short fragments
        if len(t) >= 400 and not t.startswith("="):
            yield " " + t


def code_docs():
    from datasets import load_dataset
    it = load_dataset("codeparrot/codeparrot-clean", split="train",
                      streaming=True)
    for rec in it:
        c = rec["content"]
        if 500 <= len(c) <= 20000:
            yield c


if __name__ == "__main__":
    write_split("prose", prose_docs(), TARGET_CHARS)
    write_split("code", code_docs(), TARGET_CHARS)
    print("wrote to", OUT)

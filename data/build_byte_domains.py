#!/usr/bin/env python
"""Export three clean regime corpora + mixed eval documents for the
3-expert composition experiment.

Regimes (expert order everywhere: 0=prose, 1=code, 2=config):

  prose   WikiText-103 raw prose (real English paragraphs)
  code    CodeSearchNet Python functions, comments/docstrings stripped
  config  the-stack-yaml-k8s YAML manifests, full-line comments stripped

Outputs (under --out-dir):

  prose.txt / code.txt / config.txt   training corpora (one regime each)
  mixed_docs.jsonl                    held-out mixed documents with EXACT
                                      char-span region labels:
      {id, text, segments: [{start, end, label}], chars_by_label}
  manifest.json

Eval documents are constructed by interleaving held-out real prose
paragraphs, held-out real stripped Python functions, and held-out real
YAML snippets. There are no fence marker lines in the eval text; the text
is a direct concatenation of regime segments, and labels come from
construction, so region labels are exact (same methodology as the
two-domain pilot, extended to three regimes with per-document balance).

Smoke mode (--smoke) writes small synthetic corpora with the same file
contract so the full pipeline can run without network access.
"""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import re
import tokenize
from pathlib import Path

import numpy as np

EXPERT_ORDER = ("prose", "code", "config")


def parse_args():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--out-dir", type=str, required=True)
    p.add_argument("--smoke", action="store_true")
    p.add_argument("--prose-dataset", type=str, default="Salesforce/wikitext")
    p.add_argument("--prose-config", type=str, default="wikitext-103-raw-v1")
    p.add_argument("--code-dataset", type=str, default="code-search-net/code_search_net")
    p.add_argument("--code-config", type=str, default="python")
    p.add_argument("--config-dataset", type=str, default="substratusai/the-stack-yaml-k8s")
    p.add_argument("--train-chars", type=int, default=5_000_000,
                   help="training characters per regime")
    p.add_argument("--n-eval-docs", type=int, default=192)
    p.add_argument("--min-prose-len", type=int, default=160)
    p.add_argument("--min-code-len", type=int, default=120)
    p.add_argument("--max-code-len", type=int, default=1800)
    p.add_argument("--min-config-len", type=int, default=120)
    p.add_argument("--max-config-len", type=int, default=1600)
    p.add_argument("--config-eval-mod", type=int, default=20,
                   help="yaml files with hash %% mod == 0 are held out for eval")
    p.add_argument("--seed", type=int, default=0)
    return p.parse_args()


# --------------------------------------------------------------------------
# Regime cleaning
# --------------------------------------------------------------------------

def strip_python_comments_docstrings(src: str) -> str:
    """Remove comments and docstrings from Python source; on any parse
    problem return the source unchanged (real data stays real)."""
    try:
        out: list[str] = []
        prev_end = (1, 0)
        prev_toktype = tokenize.INDENT
        lines = src.splitlines(keepends=True)
        for tok in tokenize.generate_tokens(io.StringIO(src).readline):
            toktype, text, start, end, _ = tok
            if toktype == tokenize.COMMENT:
                prev_end, prev_toktype = end, toktype
                continue
            if toktype == tokenize.STRING and prev_toktype in (
                tokenize.INDENT, tokenize.DEDENT, tokenize.NEWLINE, tokenize.NL,
            ):
                # Statement-level string == docstring; drop it.
                prev_end, prev_toktype = end, toktype
                continue
            # Re-emit the gap (whitespace/newlines) then the token text.
            (srow, scol), (erow, ecol) = start, end
            (prow, pcol) = prev_end
            if srow == prow:
                out.append(lines[srow - 1][pcol:scol] if srow <= len(lines) else " " * (scol - pcol))
            else:
                if prow <= len(lines):
                    out.append(lines[prow - 1][pcol:])
                for r in range(prow + 1, srow):
                    out.append(lines[r - 1])
                out.append(lines[srow - 1][:scol] if srow <= len(lines) else "")
            out.append(text)
            prev_end, prev_toktype = end, toktype
        cleaned = "".join(out)
        # Collapse runs of blank lines left behind by removed docstrings.
        cleaned = re.sub(r"\n[ \t]*\n([ \t]*\n)+", "\n\n", cleaned)
        return cleaned if cleaned.strip() else src
    except Exception:
        return src


def strip_yaml_comments(src: str) -> str:
    """Drop full-line comments (incl. license headers) from YAML; keep
    structure lines. Returns '' if nothing structural remains."""
    kept = [ln for ln in src.splitlines() if not ln.lstrip().startswith("#")]
    text = "\n".join(kept).strip("\n")
    return text + "\n" if text.strip() else ""


def clean_wikitext_line(text: str) -> str:
    text = text.strip()
    if not text or re.fullmatch(r"=+\s*[^=]+\s*=+", text):
        return ""
    return re.sub(r"\s+", " ", text)


# --------------------------------------------------------------------------
# HF iterators (streaming; only touched when not --smoke)
# --------------------------------------------------------------------------

def iter_prose(name, cfg, split, min_len):
    from datasets import load_dataset
    ds = load_dataset(name, cfg, split=split, streaming=True)
    for row in ds:
        text = clean_wikitext_line(row.get("text", ""))
        if len(text) >= min_len:
            yield text


def iter_code(name, cfg, split, min_len, max_len):
    from datasets import load_dataset
    ds = load_dataset(name, cfg, split=split, streaming=True)
    for row in ds:
        raw = (row.get("func_code_string") or row.get("whole_func_string")
               or row.get("code") or row.get("content") or "").strip()
        if not raw:
            continue
        text = strip_python_comments_docstrings(raw).strip()
        if min_len <= len(text) <= max_len:
            yield text


def iter_config(name, min_len, max_len, eval_mod, want_eval):
    """the-stack-yaml-k8s has a single train split; deterministic hash split."""
    from datasets import load_dataset
    ds = load_dataset(name, split="train", streaming=True)
    for row in ds:
        key = row.get("hexsha") or hashlib.sha1(
            (row.get("content", "")[:256]).encode()).hexdigest()
        is_eval = int(key[:8], 16) % eval_mod == 0
        if is_eval != want_eval:
            continue
        text = strip_yaml_comments(row.get("content", ""))
        if min_len <= len(text) <= max_len:
            yield text


def take_chars(items, max_chars):
    parts, total, n = [], 0, 0
    for item in items:
        if total >= max_chars:
            break
        parts.append(item)
        parts.append("\n\n")
        total += len(item) + 2
        n += 1
    return "".join(parts), n


def take_items(items, n_items, max_total_chars=None):
    out, total = [], 0
    for item in items:
        out.append(item)
        total += len(item)
        if len(out) >= n_items or (max_total_chars and total >= max_total_chars):
            break
    return out


# --------------------------------------------------------------------------
# Mixed eval documents with exact segment labels
# --------------------------------------------------------------------------

_SECTION_HEADS = ["Overview", "Usage", "Installation", "Configuration",
                  "Deployment", "Notes", "Examples", "Details"]


def _seg(label: str, text: str) -> dict:
    return {"label": label, "text": text}


def build_mixed_doc(idx, rng, prose_pool, code_pool, config_pool) -> dict | None:
    """One document interleaving the three regimes with roughly equal
    per-regime character mass. Returns exact char-span segments."""
    # Section sequence: every regime at least once, prose glue between blocks.
    n_blocks = int(rng.integers(2, 4))          # code/config blocks total >= 2
    kinds = ["code", "config"] * 2
    rng.shuffle(kinds)
    kinds = kinds[:n_blocks]
    if "code" not in kinds:
        kinds[rng.integers(0, len(kinds))] = "code"
    if "config" not in kinds:
        kinds[rng.integers(0, len(kinds))] = "config"

    segs: list[dict] = []
    head = _SECTION_HEADS[int(rng.integers(0, len(_SECTION_HEADS)))]
    title = f"# Project {idx:03d}\n\n"
    segs.append(_seg("prose", title + prose_pool[int(rng.integers(0, len(prose_pool)))] + "\n\n"))
    for k, kind in enumerate(kinds):
        pool = code_pool if kind == "code" else config_pool
        item = pool[int(rng.integers(0, len(pool)))]
        segs.append(_seg(kind, item.rstrip("\n") + "\n\n"))
        if k < len(kinds) - 1 or rng.random() < 0.7:
            head = _SECTION_HEADS[int(rng.integers(0, len(_SECTION_HEADS)))]
            lead = f"## {head}\n\n" if rng.random() < 0.6 else ""
            segs.append(_seg("prose", lead + prose_pool[int(rng.integers(0, len(prose_pool)))] + "\n\n"))

    # Assemble text + exact char spans.
    text_parts, spans, pos = [], [], 0
    chars = {k: 0 for k in EXPERT_ORDER}
    for s in segs:
        t = s["text"]
        spans.append({"start": pos, "end": pos + len(t), "label": s["label"]})
        chars[s["label"]] += len(t)
        text_parts.append(t)
        pos += len(t)
    text = "".join(text_parts)
    if not (chars["code"] > 0 and chars["config"] > 0 and chars["prose"] > 0):
        return None
    return {
        "id": f"mixed_{idx:04d}",
        "text": text,
        "segments": spans,
        "chars_by_label": chars,
    }


# --------------------------------------------------------------------------
# Smoke corpora (synthetic, offline)
# --------------------------------------------------------------------------

_SMOKE_PROSE = ("The composition field routes each byte to the expert that "
                "explains it best, and interior weights fuse experts. This "
                "paragraph is ordinary English prose with plain punctuation. ")
_SMOKE_CODE = ("def scale(values, factor):\n    total = 0\n    for v in values:\n"
               "        total += v * factor\n    return total\n\n"
               "class Buffer:\n    def __init__(self, n):\n        self.data = [0] * n\n")
_SMOKE_CONFIG = ("apiVersion: apps/v1\nkind: Deployment\nmetadata:\n  name: web\n"
                 "spec:\n  replicas: 3\n  template:\n    spec:\n      containers:\n"
                 "      - name: app\n        image: nginx:1.25\n        ports:\n"
                 "        - containerPort: 8080\n")


def main():
    args = parse_args()
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(args.seed)

    if args.smoke:
        prose_train = _SMOKE_PROSE * 200
        code_train = _SMOKE_CODE * 120
        config_train = _SMOKE_CONFIG * 120
        prose_pool = [_SMOKE_PROSE.strip()] * 8
        code_pool = [_SMOKE_CODE.strip()] * 8
        config_pool = [_SMOKE_CONFIG.strip()] * 8
        n_eval = min(args.n_eval_docs, 8)
        source_note = "smoke-synthetic"
    else:
        print("[export] streaming train prose (wikitext-103)")
        prose_train, n_p = take_chars(
            iter_prose(args.prose_dataset, args.prose_config, "train", args.min_prose_len),
            args.train_chars)
        print(f"[export]   {len(prose_train)} chars from {n_p} paragraphs")
        print("[export] streaming train code (code_search_net, stripped)")
        code_train, n_c = take_chars(
            iter_code(args.code_dataset, args.code_config, "train",
                      args.min_code_len, args.max_code_len),
            args.train_chars)
        print(f"[export]   {len(code_train)} chars from {n_c} functions")
        print("[export] streaming train config (the-stack-yaml-k8s, comment-stripped)")
        config_train, n_y = take_chars(
            iter_config(args.config_dataset, args.min_config_len, args.max_config_len,
                        args.config_eval_mod, want_eval=False),
            args.train_chars)
        print(f"[export]   {len(config_train)} chars from {n_y} yaml files")

        print("[export] streaming held-out eval pools")
        prose_pool = take_items(
            iter_prose(args.prose_dataset, args.prose_config, "validation", args.min_prose_len),
            2000)
        code_pool = take_items(
            iter_code(args.code_dataset, args.code_config, "validation",
                      args.min_code_len, args.max_code_len),
            1500)
        config_pool = take_items(
            iter_config(args.config_dataset, args.min_config_len, args.max_config_len,
                        args.config_eval_mod, want_eval=True),
            1500)
        n_eval = args.n_eval_docs
        source_note = "hf-streaming"
        print(f"[export]   pools: prose={len(prose_pool)} code={len(code_pool)} "
              f"config={len(config_pool)}")

    (out / "prose.txt").write_text(prose_train, encoding="utf-8")
    (out / "code.txt").write_text(code_train, encoding="utf-8")
    (out / "config.txt").write_text(config_train, encoding="utf-8")

    docs, tries = [], 0
    while len(docs) < n_eval and tries < 20 * n_eval:
        tries += 1
        doc = build_mixed_doc(len(docs), rng, prose_pool, code_pool, config_pool)
        if doc is not None:
            docs.append(doc)
    with open(out / "mixed_docs.jsonl", "w", encoding="utf-8") as fh:
        for d in docs:
            fh.write(json.dumps(d) + "\n")

    chars_total = {k: sum(d["chars_by_label"][k] for d in docs) for k in EXPERT_ORDER}
    manifest = {
        "source": source_note,
        "expert_order": list(EXPERT_ORDER),
        "prose_dataset": f"{args.prose_dataset}:{args.prose_config}",
        "code_dataset": f"{args.code_dataset}:{args.code_config}",
        "config_dataset": args.config_dataset,
        "train_chars": {k: len(v) for k, v in
                        [("prose", prose_train), ("code", code_train), ("config", config_train)]},
        "n_eval_docs": len(docs),
        "eval_chars_by_label": chars_total,
        "settings": {
            "train_chars_target": args.train_chars,
            "min_prose_len": args.min_prose_len,
            "code_len": [args.min_code_len, args.max_code_len],
            "config_len": [args.min_config_len, args.max_config_len],
            "config_eval_mod": args.config_eval_mod,
            "seed": args.seed,
        },
        "notes": [
            "code corpus: python functions with comments+docstrings stripped (tokenize-based)",
            "config corpus: yaml with full-line comments stripped",
            "eval docs: fence-free concatenation of real held-out segments; labels exact by construction",
        ],
    }
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()

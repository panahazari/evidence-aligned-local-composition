#!/usr/bin/env python
"""
P9 specialization gate on NOTEBOOK regions (the go/no-go before any pilot).

For each candidate expert pair, computes each expert's per-position denoising
energy on the notebook eval and averages it separately over prose-region and
code-region tokens (boundary tokens excluded). Builds the 2x2 specialization
matrix used everywhere else in the paper. Gate = diagonal dominance: the prose
expert scores prose regions lower than the code expert does, and vice versa.

This directly tests Phase 0's conclusion that the natural README tie is a weak
expert-separation problem: if the notebook regions (real Python vs prose) make
the wikitext/codeparrot pair separate strongly, local composition has headroom.

Uses the exact per_position_nelbo the composition method uses (K time samples,
uniform source, fp16 autocast).
"""
from __future__ import annotations
import json
import sys
from pathlib import Path as _P
sys.path.insert(0, str(_P(__file__).resolve().parents[1]))
from pathlib import Path

import torch
import torch.nn.functional as F

HERE = Path(__file__).resolve()
DECOR = HERE.parents[2]
REPO = HERE.parents[4]
sys.path.insert(0, str(DECOR))
from localcomp.experts.pretrained import (  # noqa: E402
    load_fsdfm_model, LogitsModel, get_path, make_source_distribution,
    GPT2_VOCAB_SIZE,
)

import argparse
_ap = argparse.ArgumentParser()
_ap.add_argument("--eval", default=str(HERE.parents[1] / "data" / "eval_notebooks.pt"))
_ap.add_argument("--pairs", default="wikitext_codeparrot,readme_matched",
                 help="comma-separated pair names from the PAIRS table")
_ap.add_argument("--out", default=str(HERE.parents[1] / "runs" / "specialization.json"))
_args = _ap.parse_args()

DEV = "cuda"
K = 8
EVAL = Path(_args.eval)
OUT = Path(_args.out)
ALL_PAIRS = {
    "wikitext_codeparrot": ["prose", "code"],
    "readme_matched": ["mdprose_clean", "mdcode_clean"],
    "arxiv_matched": ["arxprose", "arxmath"],
    "arxiv_matched6k": ["arxprose6k", "arxmath6k"],
}
PAIRS = {k: ALL_PAIRS[k] for k in _args.pairs.split(",")}


def per_position_nelbo(lm, x, path, source, K, seed):
    B, L = x.shape
    acc = torch.zeros(B, L, device=x.device)
    torch.manual_seed(seed)
    for k in range(K):
        tval = min(max((k + float(torch.rand(()))) / K, 1e-3), 1 - 1e-3)
        t = torch.full((B,), tval, device=x.device)
        x0 = source.sample_like(x)
        x_t = path.sample(t=t, x_0=x0, x_1=x).x_t
        with torch.autocast("cuda", torch.float16):
            logits = lm(x_t, t)
        ce = F.cross_entropy(logits.reshape(-1, logits.shape[-1]).float(),
                             x.reshape(-1), reduction="none").view(B, L)
        acc += ce
    return acc / K


def main():
    data = torch.load(EVAL, weights_only=False)
    clean = data["clean_ids"].to(DEV)
    labels = data["labels"].to(DEV)
    boundary = data["boundary"].to(DEV)
    block = data["meta"]["block"]
    path = get_path(1.0)
    source = make_source_distribution("uniform", GPT2_VOCAB_SIZE)

    prose_mask = (labels == 0) & (~boundary)
    code_mask = (labels == 1) & (~boundary)

    report = {}
    B = clean.shape[0]
    bs = 16
    for pair, names in PAIRS.items():
        energies = {}   # name -> [B, L] energy
        for name in names:
            ckpt = REPO / "checkpoints" / "experts" / f"{name}_expert_512.pth"
            m = load_fsdfm_model(ckpt, which="teacher", source_kind="uniform",
                                 device=DEV, length=block)
            lm = LogitsModel(m)
            e = torch.empty(B, block, device=DEV)
            for s in range(0, B, bs):
                xb = clean[s:s + bs]
                e[s:s + bs] = per_position_nelbo(lm, xb, path, source, K, seed=0)
            energies[name] = e
            del m, lm
            torch.cuda.empty_cache()
            print(f"[{pair}] scored {name}")
        pn, cn = names  # prose-name, code-name
        mat = {
            "prose_region": {
                pn: float(energies[pn][prose_mask].mean()),
                cn: float(energies[cn][prose_mask].mean()),
            },
            "code_region": {
                pn: float(energies[pn][code_mask].mean()),
                cn: float(energies[cn][code_mask].mean()),
            },
        }
        prose_margin = mat["prose_region"][cn] - mat["prose_region"][pn]  # >0 good
        code_margin = mat["code_region"][pn] - mat["code_region"][cn]     # >0 good
        passed = prose_margin > 0 and code_margin > 0
        report[pair] = dict(matrix=mat, prose_margin_nats=prose_margin,
                            code_margin_nats=code_margin, diagonal_dominant=passed)
        print(f"\n=== pair: {pair} ===")
        print(f"  prose region: {pn}={mat['prose_region'][pn]:.3f}  "
              f"{cn}={mat['prose_region'][cn]:.3f}   margin={prose_margin:+.3f}")
        print(f"  code  region: {pn}={mat['code_region'][pn]:.3f}  "
              f"{cn}={mat['code_region'][cn]:.3f}   margin={code_margin:+.3f}")
        print(f"  diagonal dominant (PASS): {passed}")

    OUT.write_text(json.dumps(report, indent=2))
    print("\nwrote", OUT)
    # headline compare to README margins from the paper: prose 1.03 / code 0.40
    print("\nREADME-matched paper margins for reference: prose ~diag, "
          "byte code margin 0.40; higher notebook margins => more headroom.")


if __name__ == "__main__":
    main()

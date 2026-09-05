"""Naturally mixed documents (paper Section 5.5, Table 7).

Constructed mixtures have boundaries we chose. This entry point evaluates
documents whose regions arise on their own, and it is the setting that decides
when local composition is worth the trouble.

Two corpora, chosen because they sit at opposite ends of expert separation:

  arxiv   scientific articles interleaving prose and LaTeX mathematics. The two
          experts separate strongly and symmetrically (margins 0.47 and 0.46
          nats), and local composition improves restoration over a global weight.

  readme  developer documentation interleaving prose and code. Fine-tuned on
          matched corpora the two experts converge on the evaluation text
          (margins 0.08 and 0.26 nats), and local composition ties a global
          weight on restoration while still recovering the regions.

The separation margins are measured before composition, by the specialization
check, and they predict which regime a corpus falls into. Run that check first:
a pair that fails it should not be composed, and the paper reports one such pair
as a stress test rather than as evidence.

This is a thin wrapper: it selects the experts and evaluation set for a corpus
and defers to the runner in ``pretrained_experts``, so the natural-document runs
and the constructed-window runs share one implementation and cannot drift apart.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import pretrained_experts as runner  # noqa: E402


# Expert pair and evaluation set per corpus. The names are checkpoint stems
# under checkpoints/experts/<name>_expert_512.pth.
CORPORA = {
    "arxiv": {
        "experts": "arxprose,arxmath",
        "eval": "data/eval_arxiv.pt",
        "clusters": "data/arxiv_window_doc.json",
        "note": "prose vs LaTeX mathematics; experts separate strongly",
    },
    "readme": {
        "experts": "mdprose,mdcode",
        "eval": "data/eval_natural.pt",
        "clusters": "data/window_doc.json",
        "note": "prose vs code; experts converge on the evaluation text",
    },
}


def main(argv=None):
    ap = argparse.ArgumentParser(
        description=__doc__.split("\n")[0],
        formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--corpus", choices=sorted(CORPORA), required=True)
    ap.add_argument("--out-dir", default=None,
                    help="default: runs/natural_<corpus>")
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--num-shards", type=int, default=1)
    ap.add_argument("--merge", action="store_true")
    known, rest = ap.parse_known_args(argv)

    spec = CORPORA[known.corpus]
    out = known.out_dir or f"runs/natural_{known.corpus}"

    # Settings match the constructed-window runs at this scale, so the two are
    # directly comparable: 12 iterations, 24 particles, K=2, eta 0.5, tau 0.3.
    forwarded = [
        "--experts", spec["experts"],
        "--eval", spec["eval"],
        "--out-dir", out,
        "--shard", str(known.shard),
        "--num-shards", str(known.num_shards),
        "--iters", "12", "--particles", "24", "--k-time", "2",
        "--eta", "0.5", "--tv", "0.3", "--seed", "0",
    ]
    if known.merge:
        forwarded = ["--out-dir", out, "--merge"]
    forwarded += rest

    print(f"[{known.corpus}] {spec['note']}")
    print(f"[{known.corpus}] documents are the resampling unit; "
          f"clusters from {spec['clusters']}")
    sys.argv = [sys.argv[0]] + forwarded
    return runner.main()


if __name__ == "__main__":
    raise SystemExit(main())

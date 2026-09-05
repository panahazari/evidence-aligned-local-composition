# Evidence-Aligned Local Composition of Discrete Experts

Code for the paper *Evidence-Aligned Local Composition of Discrete Experts for
Sequence Restoration*.

A document is corrupted. You have several frozen domain experts, discrete
flow-matching models trained on prose, on code, on mathematics. No single one is
right for the whole document, the regions carry no labels, and you cannot train
a router. This code infers, at test time, a simplex-valued weight at every
position from the marginal evidence of the corrupted observation under a known
corruption channel, then restores the document under that field. The update is a
posterior-minus-prior difference of local expert energies.

## Install

```bash
pip install -e .          # core: numpy, torch, omegaconf
pip install -e '.[data]'  # + datasets, transformers, to build evaluation sets
pip install -e '.[dev]'   # + pytest
python -m pytest tests/   # 19 tests, CPU, under a second
```

The 1.3B and 7B experiments also need the FS-DFM implementation, which is not
vendored here, and expert checkpoints under `checkpoints/experts/`:

```bash
git clone https://github.com/apple/ml-fs-dfm && export FSDFM_REPO=$PWD/ml-fs-dfm
export LOCALCOMP_CHECKPOINTS=/scratch/$USER/localcomp-checkpoints   # optional
```

## Reproducing the paper

The simulator and the diagnostic run on a laptop. Everything else needs a GPU,
and the 1.3B rows need fine-tuned checkpoints. Build the evaluation sets first
with the `data/build_*.py` scripts; no corpus is redistributed here.

| Result | Command | Cost |
|---|---|---|
| Field recovery | `python experiments/categorical_simulator.py` | ~1 min, CPU |
| Approximation diagnostic | `python experiments/contextual_diagnostic.py` | ~2 min, CPU |
| Byte-level experts | `experiments/byte_experts.py`, then `byte_decode.py` | ~5 GPU-h |
| Pretrained 1.3B | `python experiments/pretrained_experts.py --experts prose,code` | ~11 GPU-h |
| Router ablation | `python experiments/routers.py --experts prose,code` | ~1 GPU-h |
| Natural documents | `python experiments/natural_documents.py --corpus arxiv` | ~11 GPU-h |

The byte study is two stages so that every method is decoded under one identical
decoder, which is what isolates the field in the paired comparison. Run
`scripts/specialization_check.py` before composing a new expert pair: it accepts
the pair only when each expert prefers its own domain.

Statistics resample source documents rather than windows, since windows cut from
one document are not independent. Seeds are fixed at 0, and within a comparison
every method shares the experts, corrupted input, channel, decoder and source
initialization; only the composition weights differ.

## Layout

```
localcomp/      the method: composed prior, expert energies, evidence update,
                smoothing, decoders, baselines, metrics, statistics
experiments/    one entry point per paper section
analysis/       run JSON to the paper's tables, document-clustered
data/           evaluation-set construction from the public corpora
scripts/        fine-tuning and the specialization check
configs/        per-experiment settings
tests/          CPU tests, no checkpoint required
```

## License

MIT, see `LICENSE`.

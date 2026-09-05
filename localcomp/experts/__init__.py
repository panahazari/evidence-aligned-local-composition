"""Expert models.

The method needs two operations from an expert and nothing else:

  1. given a partially masked context z and time t, return logits over the
     vocabulary for the clean token at every position;
  2. evaluate its denoising loss on a candidate clean sequence.

Anything satisfying that interface can be composed, whatever its architecture or
size. Two families are provided here:

    byte        small byte-level discrete flow-matching transformers, trained
                from scratch per domain (about 14M parameters each)
    pretrained  loaders for FS-DFM checkpoints, used for the 1.3B experts and
                for the off-the-shelf 7B masked-diffusion models

Experts stay frozen during composition. Their training data is not assumed to be
available at composition time.
"""

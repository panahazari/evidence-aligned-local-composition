#!/usr/bin/env python
"""
Multi-GPU (DDP) LoRA fine-tune driver for one FS-DFM domain expert.

Same LoRA recipe as the single-GPU driver (LoRA injection and data loading
come from ``localcomp``), but data-parallel across all visible
GPUs: each rank draws its own batch, so the effective batch is
world_size x cfg.batch_size. Rank 0 merges the LoRA deltas and saves a
teacher-format checkpoint loadable by fsdfm_common.load_fsdfm_model.

Launch (single node, all 4 GPUs):
    torchrun --standalone --nproc_per_node=4 \
        scripts/finetune_expert.py \
        --config configs/expert_code.yaml
Run from the code root so the config's relative paths resolve.
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path as _P
sys.path.insert(0, str(_P(__file__).resolve().parents[1]))
import time
from pathlib import Path

import torch
import torch.distributed as dist
import torch.nn as nn
from omegaconf import OmegaConf

HERE = Path(__file__).resolve()
DECOR = HERE.parents[2]
sys.path.insert(0, str(DECOR))

from localcomp.experts.pretrained import (  # noqa: E402
    load_fsdfm_model, get_path, make_source_distribution, get_tokenizer,
    GPT2_VOCAB_SIZE,
)
from localcomp.lora import inject_lora, merge_and_unwrap_lora  # noqa: E402
from localcomp.finetune_data import load_domain_blocks  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--steps", type=int, default=None)
    ap.add_argument("--n_blocks", type=int, default=None)
    args = ap.parse_args()
    cfg = OmegaConf.load(args.config)
    if args.steps is not None:
        cfg.steps = args.steps
    if args.n_blocks is not None:
        cfg.n_blocks = args.n_blocks

    dist.init_process_group("nccl")
    rank = dist.get_rank()
    local = int(os.environ["LOCAL_RANK"])
    world = dist.get_world_size()
    torch.cuda.set_device(local)
    dev = f"cuda:{local}"
    torch.manual_seed(cfg.seed + rank)   # different batches per rank

    def log(msg):
        if rank == 0:
            print(f"[ddp-ft] {msg}", flush=True)

    tok = get_tokenizer()
    path = get_path(exponent=cfg.exponent)
    source = make_source_distribution(cfg.source_kind, GPT2_VOCAB_SIZE)

    log(f"loading base FS-DFM teacher from {cfg.base_ckpt}")
    model = load_fsdfm_model(cfg.base_ckpt, which="teacher",
                             source_kind=cfg.source_kind, device=dev,
                             length=cfg.block_size, dtype=None)
    for p in model.parameters():
        p.requires_grad_(False)
    n = inject_lora(model, cfg.lora_rank, cfg.lora_alpha)
    model = model.to(dev)
    log(f"LoRA injected into {n} Linear layers (rank={cfg.lora_rank}), "
        f"world={world}, per-rank batch={cfg.batch_size} "
        f"(effective {world * cfg.batch_size})")

    if cfg.get("grad_checkpoint", False):
        from torch.utils.checkpoint import checkpoint as _ckpt
        for blk in model.blocks:
            blk._orig_forward = blk.forward
            blk.forward = (lambda b: lambda **kw: _ckpt(
                lambda x, r, c: b._orig_forward(x=x, rotary_cos_sin=r, c=c),
                kw["x"], kw["rotary_cos_sin"], kw["c"],
                use_reentrant=False))(blk)
        log(f"gradient checkpointing on {len(model.blocks)} blocks")

    model.train()
    ddp = nn.parallel.DistributedDataParallel(model, device_ids=[local])
    params = [p for p in ddp.parameters() if p.requires_grad]
    log(f"trainable params: {sum(p.numel() for p in params)/1e6:.2f}M")

    # deterministic given cfg, so every rank builds the identical block tensor
    data = load_domain_blocks(cfg, cfg.domain, tok).to(dev)
    log(f"{data.shape[0]} training blocks of length {cfg.block_size}")

    opt = torch.optim.AdamW(params, lr=cfg.lr, weight_decay=cfg.weight_decay)
    use_amp = bool(cfg.get("amp", False))
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
    ce = nn.CrossEntropyLoss()
    V = GPT2_VOCAB_SIZE + (1 if source.masked else 0)

    t_start = time.time()
    for step in range(cfg.steps):
        idx = torch.randint(0, data.shape[0], (cfg.batch_size,), device=dev)
        x1 = data[idx]
        x0 = source.sample_like(x1)
        t = torch.rand(x1.shape[0], device=dev).clamp(1e-3, 1 - 1e-3)
        x_t = path.sample(t=t, x_0=x0, x_1=x1).x_t
        with torch.autocast("cuda", torch.float16, enabled=use_amp):
            logits = ddp(x_t=x_t, time=t)
            loss = ce(logits.reshape(-1, V).float(), x1.reshape(-1))
        opt.zero_grad(set_to_none=True)
        scaler.scale(loss).backward()
        scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        scaler.step(opt)
        scaler.update()
        if step % cfg.log_every == 0:
            l = loss.detach().clone()
            dist.all_reduce(l, op=dist.ReduceOp.AVG)
            log(f"step {step:5d}  loss {l.item():.4f}  "
                f"({(time.time()-t_start)/(step+1):.2f}s/step)")

    dist.barrier()
    if rank == 0:
        merge_and_unwrap_lora(ddp.module)
        ddp.module.eval()
        out = Path(cfg.out_ckpt)
        out.parent.mkdir(parents=True, exist_ok=True)
        torch.save({"teacher_model": ddp.module.state_dict()}, out)
        log(f"saved expert -> {out}")
    dist.barrier()
    dist.destroy_process_group()


if __name__ == "__main__":
    main()

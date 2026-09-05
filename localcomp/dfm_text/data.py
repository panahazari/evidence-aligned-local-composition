"""Text dataset utilities.

The dataset returns fixed-length token blocks x1 sampled from a plain text corpus.
In DFM notation, x1 is the target/data sample X_1.
"""

from __future__ import annotations

import torch
from torch.utils.data import Dataset


class TextBlockDataset(Dataset):
    def __init__(self, token_ids: list[int], block_size: int):
        if len(token_ids) <= block_size:
            raise ValueError("Text is too short for the requested block_size.")
        self.tokens = torch.tensor(token_ids, dtype=torch.long)
        self.block_size = int(block_size)

    def __len__(self) -> int:
        return len(self.tokens) - self.block_size

    def __getitem__(self, idx: int) -> torch.Tensor:
        return self.tokens[idx : idx + self.block_size]


def read_text(path: str) -> str:
    with open(path, "r", encoding="utf-8", errors="replace") as f:
        return f.read()

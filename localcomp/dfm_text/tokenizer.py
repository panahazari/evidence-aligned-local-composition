"""Tokenizers for the simple DFM text repo.

Two modes are provided:

1. ByteTokenizer:
   - vocabulary = 256 byte values + one special [MASK] token.
   - works on any UTF-8 text without building a vocabulary.

2. CharTokenizer:
   - builds a character vocabulary from the training text + [MASK].
   - useful for tiny Shakespeare-style experiments.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List


@dataclass
class TokenizerState:
    kind: str
    stoi: Dict[str, int] | None = None
    itos: Dict[int, str] | None = None


class ByteTokenizer:
    def __init__(self):
        self.kind = "byte"
        self.vocab_size = 257
        self.mask_id = 256

    def encode(self, text: str) -> List[int]:
        return list(text.encode("utf-8", errors="replace"))

    def decode(self, ids: List[int]) -> str:
        # Drop mask ids if any remain in a decoded sample.
        byte_ids = bytes([i for i in ids if 0 <= int(i) < 256])
        return byte_ids.decode("utf-8", errors="replace")

    def state_dict(self) -> dict:
        return {"kind": self.kind}

    @classmethod
    def from_state_dict(cls, state: dict) -> "ByteTokenizer":
        return cls()


class CharTokenizer:
    def __init__(self, text: str | None = None, stoi: Dict[str, int] | None = None):
        self.kind = "char"
        if stoi is None:
            if text is None:
                raise ValueError("CharTokenizer needs either training text or stoi.")
            chars = sorted(set(text))
            self.stoi = {ch: i for i, ch in enumerate(chars)}
        else:
            self.stoi = dict(stoi)
        self.itos = {i: ch for ch, i in self.stoi.items()}
        self.mask_id = len(self.stoi)
        self.vocab_size = len(self.stoi) + 1

    def encode(self, text: str) -> List[int]:
        # Unknown chars are skipped for simplicity. For production, add [UNK].
        return [self.stoi[ch] for ch in text if ch in self.stoi]

    def decode(self, ids: List[int]) -> str:
        return "".join(self.itos.get(int(i), "") for i in ids if int(i) != self.mask_id)

    def state_dict(self) -> dict:
        return {"kind": self.kind, "stoi": self.stoi}

    @classmethod
    def from_state_dict(cls, state: dict) -> "CharTokenizer":
        return cls(stoi=state["stoi"])


def build_tokenizer(kind: str, text: str):
    if kind == "byte":
        return ByteTokenizer()
    if kind == "char":
        return CharTokenizer(text=text)
    raise ValueError(f"Unknown tokenizer kind: {kind}")


def load_tokenizer(state: dict):
    if state["kind"] == "byte":
        return ByteTokenizer.from_state_dict(state)
    if state["kind"] == "char":
        return CharTokenizer.from_state_dict(state)
    raise ValueError(f"Unknown tokenizer kind: {state['kind']}")

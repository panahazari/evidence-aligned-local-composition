"""Data loading, README markdown parsing, and tiny toy-data generation.

Everything works on *local* plain-text files. No dataset is downloaded here;
the README documents how to export WikiText / FineWeb-Edu (prose) and The Stack
/ GitHub snippets (code) to plain text, and how to point the scripts at them.
"""

from __future__ import annotations

import json
import re
from pathlib import Path

import torch
from torch.utils.data import Dataset


def read_text(path: str | Path) -> str:
    with open(path, "r", encoding="utf-8", errors="replace") as fh:
        return fh.read()


class TextBlockDataset(Dataset):
    """Fixed-length token blocks sampled from a flat token stream.

    Mirrors ``dfm_text.data.TextBlockDataset`` but lives here so the experiment
    is self-contained.
    """

    def __init__(self, token_ids: list[int], block_size: int):
        if len(token_ids) <= block_size:
            raise ValueError(
                f"corpus too short ({len(token_ids)} tokens) for block_size={block_size}"
            )
        self.tokens = torch.tensor(token_ids, dtype=torch.long)
        self.block_size = int(block_size)

    def __len__(self) -> int:
        return len(self.tokens) - self.block_size

    def __getitem__(self, idx: int) -> torch.Tensor:
        return self.tokens[idx : idx + self.block_size]


def make_eval_blocks(token_ids: list[int], block_size: int, stride: int | None = None) -> list[list[int]]:
    """Chop a token stream into non-overlapping (or strided) full blocks."""
    stride = stride or block_size
    blocks = []
    for start in range(0, len(token_ids) - block_size + 1, stride):
        blocks.append(token_ids[start : start + block_size])
    return blocks


# --------------------------------------------------------------------------
# Markdown README parsing: prose vs. fenced code
# --------------------------------------------------------------------------

_FENCE_RE = re.compile(r"^([ \t]*)(`{3,}|~{3,})(.*)$")


def split_markdown(md: str) -> tuple[str, str, list[dict]]:
    """Split markdown into prose and fenced-code streams.

    Text *outside* fenced code blocks goes to prose; the contents of fenced
    code blocks (``` ... ``` or ~~~ ... ~~~) go to code.

    Returns ``(prose_text, code_text, segments)`` where ``segments`` is an
    ordered list of ``{"kind": "prose"|"code", "text": ...}`` for region labels.
    """
    lines = md.splitlines(keepends=True)
    prose_parts: list[str] = []
    code_parts: list[str] = []
    segments: list[dict] = []

    in_code = False
    fence_char = ""
    fence_len = 0
    buf: list[str] = []

    def flush(kind: str):
        if not buf:
            return
        text = "".join(buf)
        segments.append({"kind": kind, "text": text})
        (code_parts if kind == "code" else prose_parts).append(text)
        buf.clear()

    for line in lines:
        m = _FENCE_RE.match(line)
        if m and not in_code:
            # Opening fence: flush prose, start code.
            flush("prose")
            in_code = True
            fence_char = m.group(2)[0]
            fence_len = len(m.group(2))
            continue
        if in_code and m and m.group(2)[0] == fence_char and len(m.group(2)) >= fence_len:
            # Closing fence: flush code, back to prose.
            flush("code")
            in_code = False
            continue
        buf.append(line)

    flush("code" if in_code else "prose")
    return "".join(prose_parts), "".join(code_parts), segments


def read_readmes(path: str | Path) -> list[dict]:
    """Read README examples from ``.jsonl`` (one object per line, ``text`` field
    or raw string) or a single ``.txt``/``.md`` file (treated as one example)."""
    path = Path(path)
    examples: list[dict] = []
    if path.suffix == ".jsonl":
        for i, line in enumerate(read_text(path).splitlines()):
            line = line.strip()
            if not line:
                continue
            obj = json.loads(line)
            if isinstance(obj, str):
                obj = {"text": obj}
            obj.setdefault("id", f"readme_{i}")
            examples.append(obj)
    else:
        examples.append({"id": path.stem, "text": read_text(path)})
    return examples


# --------------------------------------------------------------------------
# Tiny toy corpora for the smoke test
# --------------------------------------------------------------------------

_TOY_PROSE = (
    "The quick brown fox jumps over the lazy dog. "
    "This project explores composition of discrete flow matching experts. "
    "We train two small denoisers and recover local mixing weights. "
    "Prose is mostly natural language with normal punctuation and spacing. "
    "The evidence gradient nudges each position toward the better fitting expert. "
)

_TOY_CODE = (
    "def add(a, b):\n    return a + b\n\n"
    "for i in range(10):\n    print(i * i)\n\n"
    "class Model:\n    def __init__(self, n):\n        self.n = n\n\n"
    "x = [i for i in range(100) if i % 3 == 0]\n"
    "result = sorted(x, key=lambda v: -v)\n"
)

_TOY_README = (
    "# Tiny Project\n\n"
    "This tool composes two flow matching experts to clean corrupted text.\n"
    "It supports prose regions and code regions in the same document.\n\n"
    "## Usage\n\n"
    "Run the example below to get started:\n\n"
    "```python\n"
    "from tiny import compose\n"
    "weights = compose(prose_model, code_model)\n"
    "print(weights)\n"
    "```\n\n"
    "The output is a per-position weight array.\n"
)


def write_toy_data(out_dir: str | Path, repeat: int = 40) -> dict:
    """Write small toy prose/code/readme files for the smoke test.

    ``repeat`` controls how many times the seed strings are tiled so the
    corpora are long enough for the requested block size.
    """
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    prose_path = out_dir / "prose.txt"
    code_path = out_dir / "code.txt"
    readme_path = out_dir / "readmes.jsonl"

    prose_path.write_text(_TOY_PROSE * repeat, encoding="utf-8")
    code_path.write_text(_TOY_CODE * repeat, encoding="utf-8")
    with open(readme_path, "w", encoding="utf-8") as fh:
        for k in range(4):
            fh.write(json.dumps({"id": f"toy_readme_{k}", "text": _TOY_README}) + "\n")

    return {"prose": str(prose_path), "code": str(code_path), "readme": str(readme_path)}

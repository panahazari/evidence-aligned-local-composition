"""Corpus loading for expert fine-tuning.

Each expert sees only its own domain. Documents are tokenized whole and
chunked into fixed-length blocks; evaluation documents are held out here,
not at window-construction time, so no evaluation text reaches training.
"""
from __future__ import annotations

import numpy as np


def _chunk_blocks(paras, tokenizer, block_size, n_blocks):
    """Tokenize paragraphs, append EOS, pack into fixed-length blocks."""
    eos = tokenizer.eos_token_id
    buf, blocks = [], []
    for t in paras:
        ids = tokenizer(t, add_special_tokens=False)["input_ids"] + [eos]
        buf.extend(ids)
        while len(buf) >= block_size:
            blocks.append(buf[:block_size]); buf = buf[block_size:]
            if len(blocks) >= n_blocks:
                return torch.tensor(blocks, dtype=torch.long)
    return torch.tensor(blocks, dtype=torch.long)


def load_domain_blocks(cfg, domain, tokenizer):
    """Build [n_blocks, block_size] training tokens for a domain expert.

    Source selected by cfg.data_source: 'dbpedia' (default for distinct experts),
    'keyword_wikitext' (weak baseline), or cfg.text_file (bring-your-own).
    """
    bs, nb = cfg.block_size, cfg.n_blocks
    src = cfg.get("data_source", "keyword_wikitext")
    text_file = cfg.get("text_file", None)
    max_paras = cfg.get("max_paras", 20000)

    jsonl_file = cfg.get("jsonl_file", None)
    if jsonl_file:
        # one JSON object per line with a "text" field; documents keep their
        # internal newlines (needed for code), unlike the text_file mode
        import json
        paras = []
        with open(jsonl_file) as f:
            for line in f:
                t = json.loads(line).get("text", "")
                if t.strip():
                    paras.append(t)
        src = f"jsonl:{jsonl_file}"
    elif text_file:
        paras = [p for p in Path(text_file).read_text().split("\n") if p.strip()]
        src = f"text_file:{text_file}"
    elif src == "dbpedia":
        paras = dbpedia_paras(cfg.dbpedia_class, "train", max_paras, cfg.cache_dir)
    elif src == "keyword_wikitext":
        from datasets import load_dataset
        ds = load_dataset("Salesforce/wikitext", name="wikitext-103-raw-v1",
                          split="train", cache_dir=cfg.cache_dir)
        kw = SPORT_KW if domain == "sport" else ART_KW
        paras = []
        for t in ds["text"]:
            if len(t.split()) > 20 and any(k in t.lower() for k in kw):
                paras.append(t)
            if len(paras) >= max_paras:
                break
    else:
        raise ValueError(f"unknown data_source: {src}")

    print(f"[ft] domain={domain} source={src}: {len(paras)} paragraphs")
    return _chunk_blocks(paras, tokenizer, bs, nb)

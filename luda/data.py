"""jsonl datasets, rank-sharded. Rows: {"text"} | {"prompt","completion"} | {"messages":[...]}."""

from __future__ import annotations

import json
import random

import numpy as np
import mlx.core as mx


def _encode(tok, row) -> tuple[list[int], int]:
    """Return (tokens, n_prompt_tokens_to_mask)."""
    if "messages" in row:
        ids = tok.apply_chat_template(row["messages"], tokenize=True)
        prompt = tok.apply_chat_template(row["messages"][:-1], tokenize=True, add_generation_prompt=True)
        return list(ids), len(prompt)
    if "prompt" in row:
        p = tok.encode(row["prompt"])
        c = tok.encode(row["completion"], add_special_tokens=False) if hasattr(tok, "encode") else []
        eos = [tok.eos_token_id] if getattr(tok, "eos_token_id", None) is not None else []
        return p + c + eos, len(p)
    ids = tok.encode(row["text"])
    eos = getattr(tok, "eos_token_id", None)
    return ids + ([eos] if eos is not None and (not ids or ids[-1] != eos) else []), 0


class Dataset:
    def __init__(self, path: str, tokenizer, max_len: int = 2048, rank: int = 0, world: int = 1,
                 mask_prompt: bool = True):
        rows = [json.loads(l) for l in open(path) if l.strip()]
        self.items = []
        for i, r in enumerate(rows):
            if i % world != rank:
                continue
            ids, np_ = _encode(tokenizer, r)
            ids = ids[: max_len + 1]
            if len(ids) >= 2:
                self.items.append((ids, np_ if mask_prompt else 0))
        self.n_total = len(rows)
        if not self.items:
            raise ValueError(f"rank {rank}: no usable rows in {path}")

    def __len__(self):
        return len(self.items)

    def batches(self, batch_size: int, seed: int = 0, loop: bool = True):
        """Yield (inputs, targets, mask) with length-sorted buckets to waste less padding."""
        rng = random.Random(seed)
        epoch = 0
        while True:
            idx = sorted(range(len(self.items)), key=lambda i: len(self.items[i][0]))
            chunks = [idx[i:i + batch_size] for i in range(0, len(idx), batch_size)]
            rng.shuffle(chunks)
            for ch in chunks:
                L = max(len(self.items[i][0]) for i in ch)
                L = ((L + 7) // 8) * 8  # pad to multiple of 8 for kernel tiling
                arr = np.zeros((len(ch), L), np.int32)
                msk = np.zeros((len(ch), L - 1), np.float32)
                for j, i in enumerate(ch):
                    ids, np_ = self.items[i]
                    arr[j, :len(ids)] = ids
                    msk[j, max(np_ - 1, 0):len(ids) - 1] = 1.0
                a = mx.array(arr)
                yield a[:, :-1], a[:, 1:], mx.array(msk[:, : L - 1])
            epoch += 1
            if not loop:
                return

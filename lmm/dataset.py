"""Corpus storage and batching.

Storage format: one .npz shard per chunk of the corpus, holding
  * `tokens`  — every sequence concatenated into one flat int32 array
  * `offsets` — where each sequence starts, so we can slice them back out

This "flat array + offsets" layout is the standard trick for variable-length
sequence corpora. It memory-maps cleanly, loads instantly, and avoids the
pathological slowness of storing millions of tiny Python lists in a pickle.

Masking is applied *at batch time*, not baked into the shards. That means one
tokenization pass gives you infinitely many distinct training examples — a
different crop, a different masked track, a different control-dropout pattern
every epoch. It is free data augmentation and it matters a lot when your corpus
is small.
"""

from __future__ import annotations

import random
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset

from lmm.masking import build_example
from lmm.tokenizer import LMMTokenizer


def save_shard(sequences: list[list[int]], path: Path) -> None:
    offsets = np.zeros(len(sequences) + 1, dtype=np.int64)
    for i, s in enumerate(sequences):
        offsets[i + 1] = offsets[i] + len(s)
    flat = np.concatenate(
        [np.asarray(s, dtype=np.int32) for s in sequences]
    ) if sequences else np.zeros(0, dtype=np.int32)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, tokens=flat, offsets=offsets)


class MidiTokenDataset(Dataset):
    def __init__(
        self,
        shard_dir: Path,
        tokenizer: LMMTokenizer,
        max_len: int = 1024,
        mode_weights: dict[str, float] | None = None,
        control_dropout: float = 0.15,
        seed: int = 0,
        min_len: int = 32,
    ):
        self.tok = tokenizer
        self.max_len = max_len
        self.mode_weights = mode_weights
        self.control_dropout = control_dropout
        self.seed = seed

        self.sequences: list[np.ndarray] = []
        for shard in sorted(Path(shard_dir).glob("*.npz")):
            d = np.load(shard)
            tokens, offsets = d["tokens"], d["offsets"]
            for i in range(len(offsets) - 1):
                seq = tokens[offsets[i] : offsets[i + 1]]
                if len(seq) >= min_len:
                    self.sequences.append(seq)

        if not self.sequences:
            raise RuntimeError(f"no sequences found in {shard_dir}")

    def __len__(self) -> int:
        return len(self.sequences)

    def __getitem__(self, idx: int):
        # Seed from (epoch-agnostic) index plus global seed, but re-randomise
        # per call so repeated epochs see different maskings of the same piece.
        rng = random.Random((self.seed * 1_000_003 + idx) ^ random.getrandbits(30))
        ex = build_example(
            self.sequences[idx].tolist(),
            self.tok,
            rng,
            max_len=self.max_len,
            mode_weights=self.mode_weights,
            control_dropout=self.control_dropout,
        )
        return ex.input_ids, ex.loss_mask


def make_collate(pad_id: int):
    """Pad a batch to its longest member (not to max_len).

    Padding to the batch max rather than the global max is the cheapest speedup
    in this whole repo: most music sequences are far shorter than the context
    window, and you are otherwise paying full attention cost on padding.
    """

    def collate(batch):
        n = max(len(ids) for ids, _ in batch)
        x = torch.full((len(batch), n), pad_id, dtype=torch.long)
        m = torch.zeros((len(batch), n), dtype=torch.bool)
        for i, (ids, mask) in enumerate(batch):
            x[i, : len(ids)] = torch.tensor(ids, dtype=torch.long)
            m[i, : len(mask)] = torch.tensor(mask, dtype=torch.bool)
        return x, m

    return collate

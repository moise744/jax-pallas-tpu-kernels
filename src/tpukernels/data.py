"""Synthetic sequence tasks that need attention to solve (no downloads, deterministic).

``copy_task``: ``[BOS, x_1..x_n, SEP, x_1..x_n]``; loss only on the second copy. A model
can only get below ``log(vocab)`` nats by attending back ``n + 1`` positions, so a falling
loss is direct evidence that the attention path (XLA or Pallas) is working.
"""

from __future__ import annotations

import numpy as np

BOS, SEP = 0, 1
N_SPECIAL = 2


def copy_task(rng: np.random.Generator, batch: int, seq_len: int, vocab: int):
    if seq_len % 2:
        raise ValueError("seq_len must be even")
    n = seq_len // 2 - 1
    payload = rng.integers(N_SPECIAL, vocab, size=(batch, n), dtype=np.int32)
    bos = np.full((batch, 1), BOS, np.int32)
    sep = np.full((batch, 1), SEP, np.int32)
    seq = np.concatenate([bos, payload, sep, payload, sep], axis=1)  # length seq_len + 1
    tokens, targets = seq[:, :-1], seq[:, 1:]
    mask = np.zeros_like(targets, dtype=np.float32)
    mask[:, n + 1: 2 * n + 1] = 1.0  # predict the second copy only
    return tokens, targets, mask

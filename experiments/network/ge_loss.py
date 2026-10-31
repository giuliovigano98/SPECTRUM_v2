"""Packet-loss models (PROTOCOL.md §5.3).

b == 1 : i.i.d. Bernoulli loss with probability p.
b  > 1 : two-state Gilbert–Elliott chain; every packet sent in state B is lost.
         P(G->B) = p / (b (1 - p)),  P(B->G) = 1 / b
         => stationary loss rate p, mean burst length b.
The initial state is drawn from the stationary distribution.
"""
from __future__ import annotations

import numpy as np


def loss_mask(n: int, p: float, b: float, seed: int) -> np.ndarray:
    """Boolean array of length n, True = packet lost."""
    rng = np.random.default_rng(seed)
    if p <= 0 or n == 0:
        return np.zeros(n, dtype=bool)
    if b <= 1:
        return rng.random(n) < p
    p_gb, p_bg = p / (b * (1 - p)), 1.0 / b
    assert 0 < p_gb <= 1, "p too large for this burst length"
    u = rng.random(n)
    lost = np.empty(n, dtype=bool)
    state = rng.random() < p  # True = Bad
    for i in range(n):
        lost[i] = state
        state = (u[i] >= p_bg) if state else (u[i] < p_gb)
    return lost


def realised_stats(lost: np.ndarray) -> dict:
    n_lost = int(lost.sum())
    if n_lost == 0:
        return {"loss_realised": 0.0, "burst_realised": 0.0, "n_packets": int(lost.size)}
    edges = np.diff(np.concatenate([[0], lost.astype(int), [0]]))
    n_bursts = int((edges == 1).sum())
    return {"loss_realised": n_lost / lost.size, "burst_realised": n_lost / n_bursts, "n_packets": int(lost.size)}

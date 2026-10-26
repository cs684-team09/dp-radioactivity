"""KGW watermark (Kirchenbauer et al., 2023): green-list logit bias and z-score detection.

The green list at each step is seeded by the key and the previous token only (context width 1).
It is always drawn on CPU with torch.randperm, so generation on GPU and detection on CPU agree.
"""
import math
from functools import lru_cache

import torch
from transformers import LogitsProcessor


class GreenList:
    def __init__(self, key, gamma, vocab_size, cache_size=4096):
        self.key, self.gamma, self.vocab_size = key, gamma, vocab_size
        self.n_green = int(gamma * vocab_size)
        self.mask = lru_cache(maxsize=cache_size)(self._mask)

    def _mask(self, prev_token):
        """Bool mask over the vocab: True for tokens that are green after `prev_token`."""
        g = torch.Generator().manual_seed((self.key * 1_000_003 + prev_token) % 2**63)
        mask = torch.zeros(self.vocab_size, dtype=torch.bool)
        mask[torch.randperm(self.vocab_size, generator=g)[: self.n_green]] = True
        return mask


class KGWLogitsProcessor(LogitsProcessor):
    """Adds `delta` to the logits of green tokens. Must run before temperature / top-p.

    Masks are cached on the logits' device, so a step only copies masks for unseen tokens to the GPU.
    """

    def __init__(self, green, delta, cache_size=8192):
        self.green, self.delta, self.cache_size = green, delta, cache_size
        self.cache = {}

    def _mask(self, prev_token, device):
        mask = self.cache.get(prev_token)
        if mask is None:
            if len(self.cache) >= self.cache_size:
                self.cache.clear()
            mask = self.cache[prev_token] = self.green._mask(prev_token).to(device)
        return mask

    def __call__(self, input_ids, scores):
        if self.delta == 0:
            return scores
        mask = torch.stack([self._mask(p, scores.device) for p in input_ids[:, -1].tolist()])
        return torch.where(mask, scores + self.delta, scores)


def score(token_ids, green):
    """One-sided z-test on the fraction of green tokens in `token_ids` (response tokens only).

    Each (prev, token) pair is counted once, so repeated text doesn't inflate the score.
    The first response token is skipped since its previous token belongs to the prompt.
    """
    pairs = set(zip(token_ids[:-1], token_ids[1:]))
    n = len(pairs)
    n_green = sum(bool(green.mask(prev)[tok]) for prev, tok in pairs)
    if n == 0:
        return {"n_scored": 0, "n_green": 0, "z": float("nan"), "p": float("nan")}
    g = green.gamma
    z = (n_green - g * n) / math.sqrt(n * g * (1 - g))
    return {"n_scored": n, "n_green": n_green, "z": z, "p": 0.5 * math.erfc(z / math.sqrt(2))}

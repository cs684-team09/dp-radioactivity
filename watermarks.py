"""Small watermark boundary. Algorithm implementations own their result fields.

KGW's existing logits processor and sequence scorer remain in kgw.py unchanged.
Imports are lazy so recipe validation needs no torch/Transformers installation.
"""
import math
from collections import defaultdict
from typing import Protocol

import config


class Watermark(Protocol):
    def generation_processors(self): ...
    def score(self, token_ids): ...
    def events(self, token_ids): ...
    def score_events(self, events): ...


def validate_watermark(spec):
    if not isinstance(spec, dict) or set(spec) != {"algorithm", "parameters"}:
        raise ValueError("watermark requires algorithm and parameters")
    algorithm = spec["algorithm"]
    if algorithm not in REGISTRY:
        raise ValueError(f"unknown watermark algorithm {algorithm!r}; available: {', '.join(REGISTRY)}")
    return REGISTRY[algorithm].validate(spec["parameters"])


class KGWWatermark:
    @staticmethod
    def validate(parameters):
        if not isinstance(parameters, dict) or set(parameters) != {"key", "gamma", "delta"}:
            raise ValueError("KGW parameters require exactly key, gamma, delta")
        key, gamma, delta = (parameters[k] for k in ("key", "gamma", "delta"))
        if type(key) is not int:
            raise ValueError("KGW key must be an integer")
        if type(gamma) not in (int, float) or not 0 < gamma < 1:
            raise ValueError("KGW gamma must be between 0 and 1")
        if type(delta) not in (int, float) or not math.isfinite(delta) or delta < 0:
            raise ValueError("KGW delta must be finite and nonnegative")
        return {"algorithm": "kgw", "parameters": {"key": key, "gamma": float(gamma), "delta": float(delta)}}

    def __init__(self, parameters, vocab_size):
        from kgw import GreenList
        self.spec = self.validate(parameters)
        if type(vocab_size) is not int or vocab_size <= 0:
            raise ValueError("vocab_size must be a positive integer")
        self.green = GreenList(parameters["key"], parameters["gamma"], vocab_size)

    def generation_processors(self):
        from kgw import KGWLogitsProcessor
        return [KGWLogitsProcessor(self.green, self.spec["parameters"]["delta"])]

    def score(self, token_ids):
        from kgw import score
        return score(token_ids, self.green)

    def events(self, token_ids):
        """Ordered within-answer pairs; pooled scoring deduplicates across answers."""
        return zip(token_ids[:-1], token_ids[1:])

    def score_events(self, events):
        by_prev = defaultdict(set)
        for prev, tok in events:
            by_prev[prev].add(tok)
        return kgw_pooled_test(by_prev, self.green)


def kgw_pooled_test(by_prev, green):
    """Same grouped unique-pair statistic previously implemented in detect.py."""
    n = sum(len(tokens) for tokens in by_prev.values())
    n_green = sum(int(green.mask(prev)[list(tokens)].sum()) for prev, tokens in by_prev.items())
    if n == 0:
        return {"n_pairs": 0, "n_green": 0, "z": math.nan, "p": math.nan}
    g = green.gamma
    z = (n_green - g * n) / math.sqrt(n * g * (1 - g))
    return {"n_pairs": n, "n_green": n_green, "z": z, "p": 0.5 * math.erfc(z / math.sqrt(2))}


REGISTRY = {"kgw": KGWWatermark}


def create_watermark(spec, vocab_size):
    normalized = validate_watermark(spec)
    return REGISTRY[normalized["algorithm"]](normalized["parameters"], vocab_size)


def kgw_config(delta=0.0, key=config.KEY, gamma=config.GAMMA):
    return {"algorithm": "kgw", "parameters": {"key": key, "gamma": gamma, "delta": delta}}


def from_run_config(cfg):
    """Current run files retain flat KGW metadata for existing upload/report CLIs."""
    return cfg.get("watermark") or kgw_config(cfg.get("delta", 0), cfg["key"], cfg["gamma"])

"""Gradient transforms shared by the four research modes.

Opacus supplies per-example gradients; this accumulator clips microbatches,
adds noise once to the logical batch sum, and divides by its expected size.
"""
import math

import torch


MODES = ("standard", "clip_only", "noise_only", "dp")


def wrap_for_grad_samples(model, mode):
    if mode not in MODES:
        raise ValueError(f"unknown mechanism {mode}")
    if mode in {"clip_only", "dp"}:
        from opacus import GradSampleModule
        return GradSampleModule(model, loss_reduction="sum", strict=True)
    return model


def calibrate_noise(mode, epsilon, matched_epsilon, dp_delta, sample_rate, steps):
    """Same reference calibration for noisy/clip-only ablations; only dp is accounted."""
    if mode == "standard":
        return 0.0
    from opacus.accountants.utils import get_noise_multiplier
    target = epsilon if mode == "dp" else matched_epsilon
    if target is None or not math.isfinite(target) or target <= 0:
        raise ValueError("DP needs epsilon; ablations need a positive matched_epsilon")
    return get_noise_multiplier(target_epsilon=target, target_delta=dp_delta,
                                sample_rate=sample_rate, steps=steps, accountant="rdp",
                                epsilon_tolerance=0.01)


class GradientAccumulator:
    def __init__(self, parameters, mode, expected_batch_size, max_grad_norm,
                 noise_multiplier=0.0, generator=None, global_max_grad_norm=None):
        if mode not in MODES or expected_batch_size <= 0 or max_grad_norm <= 0:
            raise ValueError("invalid gradient mechanism settings")
        if not math.isfinite(noise_multiplier) or noise_multiplier < 0:
            raise ValueError("noise multiplier must be finite and nonnegative")
        if global_max_grad_norm is not None and (mode != "standard" or global_max_grad_norm <= 0):
            raise ValueError("optional global clipping is supported only for standard training")
        self.parameters = list(parameters)
        self.mode, self.expected_batch_size = mode, expected_batch_size
        self.max_grad_norm, self.noise_multiplier = max_grad_norm, noise_multiplier
        self.generator, self.global_max_grad_norm = generator, global_max_grad_norm
        self.clipped = mode in {"clip_only", "dp"}
        self.noise_std = noise_multiplier * max_grad_norm if mode in {"noise_only", "dp"} else 0.0
        self.begin()

    def begin(self):
        self.sums = [torch.zeros_like(p) for p in self.parameters]
        for p in self.parameters:
            p.grad = None
            if hasattr(p, "grad_sample"):
                p.grad_sample = None

    @torch.no_grad()
    def accumulate(self, batch_size):
        if self.clipped:
            samples = [getattr(p, "grad_sample", None) for p in self.parameters]
            # Fail closed rather than silently omitting an unsupported parameter.
            if any(not isinstance(g, torch.Tensor) or g.shape != (batch_size, *p.shape)
                   for p, g in zip(self.parameters, samples)):
                raise RuntimeError("missing or invalid Opacus per-example gradient; model is not supported")
            norms = torch.stack([g.reshape(batch_size, -1).norm(2, dim=1) for g in samples]).norm(2, dim=0)
            factors = (self.max_grad_norm / (norms + 1e-6)).clamp(max=1.0)
            for total, g in zip(self.sums, samples):
                total.add_(torch.einsum("n,n...->...", factors, g))
        else:
            for total, p in zip(self.sums, self.parameters):
                if p.grad is not None:
                    total.add_(p.grad)
        for p in self.parameters:
            p.grad = None
            if hasattr(p, "grad_sample"):
                p.grad_sample = None

    @torch.no_grad()
    def finish(self, optimizer):
        # This also executes for an empty Poisson batch. A full-DP step still
        # releases a noised sum and spends the corresponding accounting step.
        for p, total in zip(self.parameters, self.sums):
            if self.noise_std:
                total.add_(torch.randn(total.shape, dtype=total.dtype, device=total.device,
                                       generator=self.generator), alpha=self.noise_std)
            p.grad = total.div(self.expected_batch_size)
        if self.global_max_grad_norm is not None:
            torch.nn.utils.clip_grad_norm_(self.parameters, self.global_max_grad_norm)
        optimizer.step()
        optimizer.zero_grad(set_to_none=True)

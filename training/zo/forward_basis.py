"""Forward-only LoRA dictionary and a two-sided, guarded coefficient search.

Rows of X are projection inputs at aligned prediction positions. Rows of Y are
local output differences between a demonstration and the unassisted response.
The dual solve is over positions, never over the input or output width.
"""
from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Callable

import torch
import torch.nn.functional as F


@torch.inference_mode()
def dual_keys(x: torch.Tensor, protect: torch.Tensor, ridge: float) -> torch.Tensor:
    """Fit X A' ~ I and protect A' ~ 0. Regularize relative to local input power."""
    if ridge <= 0 or x.ndim != 2 or not len(x) or protect.ndim != 2:
        raise ValueError('expected nonempty keys, 2D controls and positive ridge')
    keys = torch.cat((x, protect)).float()
    gram = keys @ keys.T
    scale = gram.diagonal()[:len(x)].mean().clamp_min(1e-12)
    gram.diagonal().add_(scale * ridge)
    # solve_ex doesn't synchronize the host for each CUDA projection. The caller
    # checks all factors together before allowing a candidate into the model.
    weights, _ = torch.linalg.solve_ex(gram, keys)
    return weights[:len(x)].contiguous()


@dataclass
class Factors:
    a: torch.Tensor
    b: torch.Tensor

    @torch.inference_mode()
    def randomize(self, generator: torch.Generator) -> None:
        """Isotropic control: preserve rank and both sets of component norms."""
        for t, dim in ((self.a, 1), (self.b, 0)):
            noise = torch.randn(t.shape, device=t.device, generator=generator)
            t.copy_(F.normalize(noise, dim=dim) * t.float().norm(dim=dim, keepdim=True))


@torch.inference_mode()
def fit_projection(x: torch.Tensor, y: torch.Tensor, demo: torch.Tensor,
                   protect: torch.Tensor, *, ridge: float, scale: float,
                   readout: torch.Tensor | None = None, readout_gain: float = 0.) -> Factors:
    """Fit one projection, consuming only this call's activations.

    x/y: [examples, positions, width]. The first position is in the user
    message. The others predict the answer, starting at the last prompt token.
    For residual writers a normalized token prototype can supplement the local
    difference. It comes from the frozen embedding table, not a loss derivative.
    """
    if x.ndim != 3 or x.shape[:2] != y.shape[:2] or y.shape[1:] != demo.shape or scale <= 0:
        raise ValueError('misaligned activations or invalid LoRA scale')
    a = dual_keys(x.float().mean(0), protect, ridge)
    out = y.float().mean(0)
    value = demo.float() - out
    if readout is not None:
        if readout.shape != value[1:].shape:
            raise ValueError('readout and residual shapes disagree')
        power = y.float().norm(dim=-1).mean(0)[1:, None]
        value[1:].add_(power * F.normalize(readout.float(), dim=1), alpha=readout_gain)
    return Factors(a, (value.T / scale).contiguous())


@torch.inference_mode()
def signed_frames(width: int, rank: int, count: int, generator: torch.Generator) -> torch.Tensor:
    """Draw a signed Hadamard frame, then share successive rows across projections.

    Every column has unit norm in each sketch. Over one complete frame the
    cross terms cancel for identical inputs and outputs. The real projections
    differ, so we measure the compressed model itself during the pilot.
    """
    if not 0 < rank <= width or count < 1:
        raise ValueError('invalid sketch dimensions')
    device = generator.device
    h = torch.ones(1, 1, device=device)
    while len(h) < width:
        h = torch.cat((torch.cat((h, h), 1), torch.cat((h, -h), 1)))
    blocks = []
    for _ in range(0, count * rank, len(h)):
        signs = torch.randint(0, 2, (1, width), generator=generator, device=device) * 2. - 1.
        order = torch.randperm(len(h), generator=generator, device=device)
        blocks.append(h[order, :width] * signs / math.sqrt(rank))
    return torch.cat(blocks)[:count * rank].view(count, rank, width)


@torch.inference_mode()
def sketch(factors: Factors, frame: torch.Tensor, root: torch.Tensor) -> Factors:
    """Compress B diag(root**2) A. The caller validates and takes sqrt once per pilot."""
    a, b = factors.a.float(), factors.b.float()
    if (a.ndim != 2 or b.ndim != 2 or frame.ndim != 2 or not 0 < len(frame) <= len(a)
            or root.shape != (len(a),) or frame.shape[1] != len(a) or b.shape[1] != len(a)):
        raise ValueError('misaligned sketch')
    ratio = (a.norm(dim=1) / b.norm(dim=0).clamp_min(1e-9)).clamp(1e-6, 1e6).sqrt()
    left = ((frame / ratio) * root) @ a
    right = b @ ((frame * ratio) * root).T
    # Keep the small right factor in FP32 until install() applies the search radius.
    return Factors(left.to(factors.a.dtype), right)


@torch.inference_mode()
def output_frames(gram: torch.Tensor, weights: torch.Tensor, rank: int) -> torch.Tensor:
    """Leading right singular directions of each B diag(weights), via small Grams.

    This preserves output energy on the fitted keys (X A' approximately I),
    not the SVD of the dense weight update. Recompute it after each pilot.
    """
    if (gram.ndim != 3 or weights.ndim != 1 or gram.shape[1:] != (len(weights), len(weights))
            or not 0 < rank <= len(weights)):
        raise ValueError('misaligned output sketch')
    _, vectors = torch.linalg.eigh(gram * weights[None, :, None] * weights)
    return vectors[:, :, -rank:].transpose(1, 2)


@torch.inference_mode()
def margin_weights(before: torch.Tensor, after: torch.Tensor, lengths: list[int],
                   examples: int, target: float, *, measured: torch.Tensor | None = None) -> torch.Tensor:
    """Allocate a pilot step by the worst target-vs-rival margin per position.

    The input order is answer, example, token. Never drop the user-content
    column: the initial template positions alone can be identical across tasks.
    Unneeded columns are pruned *after* fitting, so their keys still constrain
    all the other columns. The two-sided search verifies the resulting step.
    """
    if (before.ndim != 1 or before.shape != after.shape or not lengths or min(lengths) < 1
            or examples < 1 or sum(lengths) * examples != len(before) or target <= 0
            or (measured is not None and measured.shape != before.shape)):
        raise ValueError('misaligned pilot margins')
    weights = []
    sizes = [examples * n for n in lengths]
    checks = measured.split(sizes) if measured is not None else [None] * len(sizes)
    for a, b, c in zip(before.split(sizes), after.split(sizes), checks):
        base = a.view(examples, -1).amin(0)
        trial = b.view(examples, -1).amin(0)
        step = ((target - base) / (trial - base).clamp_min(1.)).clamp(0., 2.)
        if c is not None:
            # Cross terms can damage a previously easy position. Re-open zero
            # columns using the first pilot, and bound the secant correction.
            actual = c.view(examples, -1).amin(0)
            slope = torch.where(step > 0, (actual - base) / step.clamp_min(.05), trial - base)
            step = (step + (target - actual).clamp(-1., 4.) / slope.clamp_min(4.)).clamp(0., 2.)
        weights.extend((step.new_ones(1), step))
    return torch.cat(weights)


@dataclass(frozen=True)
class Score:
    loss: float
    drift: float
    errors: int = 0

    def valid(self, budget: float) -> bool:
        return math.isfinite(self.loss) and math.isfinite(self.drift) and self.drift <= budget


@torch.inference_mode()
def search(evaluate: Callable, apply: Callable, *, directions: torch.Tensor, radius: float,
           budget: float, stop: float = 0., penalty: float = 1.,
           baseline: Score | None = None) -> tuple:
    """Two-sided pattern search. evaluate() always sees the same paired batch.

    Use the actual measured endpoints rather than extrapolating a noisy slope.
    An inadmissible endpoint cannot change the accepted point. Restoration is
    absolute (not +/- in reduced precision), even on an evaluation exception.
    Supply a measured baseline only if apply(zero) restores the exact same
    execution path and batch. Otherwise measure it here as usual.
    """
    if directions.ndim != 2 or not directions.numel() or radius <= 0 or budget < 0 or penalty < 0:
        raise ValueError('invalid search configuration')
    if not torch.isfinite(directions).all() or (directions == 0).any():
        raise ValueError('every direction must cover every coefficient')
    current = directions.new_zeros(directions.shape[1])
    history = []
    apply(current)
    best = evaluate() if baseline is None else baseline
    if not best.valid(budget):
        raise ValueError('invalid baseline')
    initial = best
    try:
        for direction in directions:
            if stop and best.loss <= stop and best.errors == 0:
                break
            plus, minus = current + radius * direction, current - radius * direction
            apply(plus)
            positive = evaluate()
            apply(minus)
            negative = evaluate()
            sign = 0
            # Two dense directions can cancel in one coordinate. Never accept
            # that endpoint: it would silently switch off a projection family.
            complete = torch.stack((plus, minus)).ne(0).all(dim=1).tolist()
            for ok, (s, point, result) in zip(complete, ((1, plus, positive), (-1, minus, negative))):
                if ok and result.valid(budget) and result.loss + penalty * result.drift < best.loss + penalty * best.drift:
                    sign, current, best = s, point, result
            history.append(dict(plus=positive, minus=negative, accepted=sign, score=best))
    finally:
        apply(current)
    return current, initial, best, history

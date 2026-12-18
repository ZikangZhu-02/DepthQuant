"""DepthQuant linear reconstruction using the GPTQ algorithm.

See licenses/GPTQ.txt for the underlying GPTQ reference. This implementation
uses a fixed width vector and fits one quantizer per compensated input group.
"""

import math

import torch


class AsymmetricMinMaxQuantizer:
    """One affine grid per row of a single input-channel group."""

    def __init__(self, groupsize):
        self.groupsize = groupsize

    def fit(self, weight, *, bit_width):
        low, high = torch.aminmax(weight, dim=1, keepdim=True)
        empty = (low == 0) & (high == 0)
        low = low.clamp_max(0).masked_fill(empty, -1)
        high = high.clamp_min(0).masked_fill(empty, 1)
        self.maxq = (1 << bit_width) - 1
        self.scale = (high - low) / self.maxq
        self.zero = (-low / self.scale).round()

    def project(self, column):
        delta = self.scale.squeeze(1)
        origin = self.zero.squeeze(1)
        code = (column / delta).round().add_(origin).clamp_(0, self.maxq)
        return (code - origin) * delta


def _damp(gram, weights, damping):
    """Handle unobserved input channels before factorization."""
    diag = gram.diagonal()
    unused = diag == 0
    weights[:, unused] = 0
    diag.masked_fill_(unused, 1)
    diag.add_(diag.mean() * damping)



def _round_group(group, factor, grid):
    # Each residual corrects only the still-unrounded columns. Defer the
    # update to subsequent groups so it can be one matrix multiplication.
    residuals = torch.empty_like(group)
    for j, column in enumerate(group.unbind(1)):
        rounded = grid.project(column)
        residuals[:, j] = (column - rounded) / factor[j, j]
        column.copy_(rounded)
        if j + 1 < group.size(1):
            group[:, j+1:].sub_(residuals[:, j:j+1] @ factor[j:j+1, j+1:])
    return residuals


class MixedBitGPTQ:
    """Collect input second moments and reconstruct a single linear module."""

    def __init__(self, layer, quantizer):
        if not isinstance(layer, torch.nn.Linear):
            raise TypeError("Expected a decoder linear projection")
        self.layer = layer
        self.quantizer = quantizer
        self.nsamples = 0
        size = layer.in_features
        self.H = layer.weight.new_zeros((size, size), dtype=torch.float32)

    @torch.no_grad()
    def add_batch(self, inp, out):
        if inp.ndim not in (2, 3) or inp.shape[-1] != self.layer.in_features:
            raise ValueError("Expected [batch, tokens, channels] or [tokens, channels]")
        count = inp.size(0) if inp.ndim == 3 else 1
        total = self.nsamples + count
        design = inp.reshape(-1, inp.shape[-1]).float() * math.sqrt(2.0 / total)
        self.H.mul_(self.nsamples / total).add_(design.T @ design)
        self.nsamples = total

    @torch.no_grad()
    def fasterquant(self, *, blocksize, percdamp, layer_name, saved_block_precision):
        if self.nsamples == 0 or self.H is None:
            raise ValueError(f"Missing calibration statistics for {layer_name}")
        if blocksize != self.quantizer.groupsize or blocksize <= 0:
            raise ValueError("The compensation block must match the quantization group")
        widths = list(saved_block_precision)
        target = self.layer.weight
        if (len(widths) != math.ceil(target.size(1) / blocksize)
                or any(b not in range(1, 9) for b in widths)):
            raise ValueError(f"Invalid group widths for {layer_name}")

        working = target.to(dtype=torch.float32, copy=True)
        _damp(self.H, working, percdamp)
        lower = torch.linalg.cholesky(self.H)
        self.H = None
        inverse = torch.cholesky_inverse(lower)
        del lower
        upper = torch.linalg.cholesky(inverse, upper=True)
        del inverse
        grids = []
        for i, group in enumerate(working.split(blocksize, dim=1)):
            start = i * blocksize
            end = start + group.size(1)
            self.quantizer.fit(group, bit_width=widths[i])
            grids.append((self.quantizer.scale, self.quantizer.zero))
            errors = _round_group(group, upper[start:end, start:end], self.quantizer)
            if end < target.size(1):
                working[:, end:].sub_(errors @ upper[start:end, end:])

        target.copy_(working)
        group_ids = torch.arange(target.size(1), dtype=torch.int32) // blocksize
        scales, zeros = (torch.cat(values, dim=1) for values in zip(*grids))
        return widths, scales, zeros, group_ids

    def export_quantizer_diagnostics(self):
        return self.quantizer.export_diagnostics()

    def free(self):
        self.H = None
        torch.cuda.empty_cache()

"""Per-Row Range Refinement at group entry, after GPTQ compensation."""
from collections import Counter

import torch

from .mixed_bit_gptq import AsymmetricMinMaxQuantizer


TAU_GRID = tuple(range(500, 1101, 25))


class RangeQuantizer(AsymmetricMinMaxQuantizer):
    def __init__(self, groupsize, protected_bit_widths, tau_milli=TAU_GRID):
        super().__init__(groupsize)
        self.norm = 2.4
        self.protected_bit_widths = tuple(protected_bit_widths)
        # On ties keep the identity (or the closest multiplier).
        self.search_order_milli = sorted(tau_milli, key=lambda t: (abs(t - 1000), t))
        self.encountered_bit_group_counts = Counter()
        self.explicit_search_bit_group_counts = Counter()

    @torch.no_grad()
    def fit(self, weight, Hinv1=None, bit_width=0):
        del Hinv1
        bit_width = int(bit_width)
        self.encountered_bit_group_counts[bit_width] += 1
        if bit_width not in self.protected_bit_widths:
            AsymmetricMinMaxQuantizer.fit(self, weight, bit_width=bit_width)
            return

        self.explicit_search_bit_group_counts[bit_width] += 1
        if weight.ndim != 2:
            raise ValueError("Range refinement expects a 2D GPTQ group weight")

        self.bit_width = bit_width
        maxq = torch.tensor(2**bit_width - 1, device=weight.device)
        self.maxq = 2**bit_width - 1
        x = weight.flatten(1)
        zero_anchor = torch.zeros(x.shape[0], device=x.device, dtype=x.dtype)
        xmin = torch.minimum(x.min(dim=1).values, zero_anchor)
        xmax = torch.maximum(x.max(dim=1).values, zero_anchor)
        degenerate = (xmin == 0) & (xmax == 0)
        xmin[degenerate] = -1
        xmax[degenerate] = 1
        center = (xmin + xmax) * 0.5
        half_width = (xmax - xmin) * 0.5

        rows = weight.shape[0]
        best_cost = torch.full((rows,), float("inf"), device=weight.device, dtype=torch.float32)
        best_scale = torch.empty_like(xmin)
        best_zero = torch.empty_like(xmin)

        for tau_milli in self.search_order_milli:
            tau = tau_milli / 1000.0
            candidate_min = torch.minimum(center - half_width * tau, zero_anchor)
            candidate_max = torch.maximum(center + half_width * tau, zero_anchor)
            candidate_scale = (candidate_max - candidate_min) / maxq
            candidate_zero = torch.round(-candidate_min / candidate_scale)
            codes = torch.clamp(
                torch.round(weight / candidate_scale.unsqueeze(1))
                + candidate_zero.unsqueeze(1),
                0,
                maxq,
            )
            quantized = candidate_scale.unsqueeze(1) * (
                codes - candidate_zero.unsqueeze(1)
            )
            candidate_cost = (
                (weight - quantized).abs().pow(self.norm).sum(dim=1, dtype=torch.float32)
            )
            improved = candidate_cost < best_cost
            best_cost = torch.where(improved, candidate_cost, best_cost)
            best_scale = torch.where(improved, candidate_scale, best_scale)
            best_zero = torch.where(improved, candidate_zero, best_zero)

        self.scale = best_scale.reshape(-1, 1)
        self.zero = best_zero.reshape(-1, 1)


    def export_diagnostics(self):
        return {
            "protected_bit_widths": list(self.protected_bit_widths),
            "encountered_bit_group_counts": dict(self.encountered_bit_group_counts),
            "explicit_search_bit_group_counts": dict(self.explicit_search_bit_group_counts),
        }

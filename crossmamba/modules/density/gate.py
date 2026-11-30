"""Density-aware gate (Sec. 3.2.1 of the paper).

The gate converts the regional density descriptor
``d = [C_lower_ref, C_lower_src, C_upper_ref, C_upper_src]`` into one shared
channel-weight vector and reweights the coarse features of both inputs:

    g = sigmoid(MLP(d)),  F_ref <- F_ref * g,  F_src <- F_src * g
"""

import torch
import torch.nn as nn


class DensityAwareGate(nn.Module):
    """Two-layer MLP that maps ``d`` (4 values) to shared channel weights."""

    def __init__(self, feat_dim):
        super().__init__()
        self.gate = nn.Sequential(
            nn.Linear(4, 64),
            nn.ReLU(),
            nn.Linear(64, feat_dim),
            nn.Sigmoid(),
        )
        # keep the initial gating close to identity, sigmoid(2) ~ 0.88
        nn.init.zeros_(self.gate[-2].bias)
        nn.init.constant_(self.gate[-2].bias, 2.0)

    def forward(self, ref_feats_c, src_feats_c, density):
        """Args:
            ref_feats_c: (N, C) coarse features of the reference cloud
            src_feats_c: (M, C) coarse features of the source cloud
            density: dict with 'ref' and 'src' entries, each holding
                'C_lower' and 'C_upper' regional point fractions

        Returns:
            (N, C) and (M, C) channel-reweighted coarse features.
        """
        d = torch.tensor(
            [
                density['ref']['C_lower'],
                density['src']['C_lower'],
                density['ref']['C_upper'],
                density['src']['C_upper'],
            ],
            device=ref_feats_c.device,
            dtype=ref_feats_c.dtype,
        ).unsqueeze(0)

        scale = self.gate(d)  # (1, C)

        return ref_feats_c * scale, src_feats_c * scale

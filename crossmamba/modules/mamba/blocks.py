"""Self/Cross Mamba blocks for joint point cloud processing.

Implements the self-attention and cross-attention analogs using pure Mamba SSM
with bidirectional Hilbert curve serialization ('hilbert' + 'hilbert-trans'),
matching JointMambaPC_v2's approach. Mirrors GeoTransformer's alternating
self/cross transformer blocks.

Self: Hilbert-serialize each cloud independently → Mamba → deserialize → aggregate.
Cross: Concatenate ref+src → Hilbert-serialize jointly → Mamba → split → aggregate.
"""

import torch
import torch.nn as nn
from functools import partial

from crossmamba.modules.mamba.glu import GLU
from crossmamba.modules.mamba.joint_mamba import (
    serialization,
    create_block,
    _init_weights,
    init_OrderScale,
    apply_OrderScale,
)

# Bidirectional Hilbert scanning, identical to JointMambaPC_v2
_HILBERT_DIRECTIONS = ['hilbert', 'hilbert-trans']


class IntraCloudMambaBlock(nn.Module):
    """Single point cloud Mamba processor with bidirectional Hilbert serialization.

    Hilbert-serializes a single point cloud into a 1D sequence (forward + trans
    directions), applies Mamba SSM blocks per direction, then deserializes and
    aggregates. Analogous to self-attention in GeoTransformer: intra-cloud processing.

    Args:
        feature_dim: feature dimension
        depth: total Mamba blocks (must be even, split across 2 directions)
        ssm_cfg: Mamba SSM config dict
        norm_epsilon: LayerNorm epsilon
        rms_norm: use RMSNorm
        initializer_cfg: weight init config
        fused_add_norm: fuse add + norm
        residual_in_fp32: keep residual in fp32
    """

    def __init__(
        self,
        feature_dim: int,
        depth: int = 4,
        ssm_cfg=None,
        norm_epsilon: float = 1e-5,
        rms_norm: bool = False,
        initializer_cfg=None,
        fused_add_norm=False,
        residual_in_fp32=False,
    ):
        super().__init__()
        if depth % 2 != 0:
            raise ValueError(f"depth ({depth}) must be even (bidirectional: 2 directions)")

        self.feature_dim = feature_dim
        self.residual_in_fp32 = residual_in_fp32
        self.fused_add_norm = fused_add_norm

        blocks_per_dir = depth // 2
        self.num_layers = depth

        self.layers = nn.ModuleList()
        for d in range(2):
            for b in range(blocks_per_dir):
                layer_idx = d * blocks_per_dir + b
                self.layers.append(create_block(
                    feature_dim,
                    ssm_cfg=ssm_cfg,
                    norm_epsilon=norm_epsilon,
                    rms_norm=rms_norm,
                    residual_in_fp32=residual_in_fp32,
                    fused_add_norm=fused_add_norm,
                    layer_idx=layer_idx,
                ))

        self.apply(
            partial(
                _init_weights,
                n_layer=depth,
                **(initializer_cfg if initializer_cfg is not None else {}),
            )
        )

        self.OrderScale_gamma_1, self.OrderScale_beta_1 = init_OrderScale(feature_dim)
        self.OrderScale_gamma_2, self.OrderScale_beta_2 = init_OrderScale(feature_dim)

        self.aggregator = GLU(feature_dim, feature_dim)

    def _get_grid_size(self, points):
        extent = (points.amax(dim=1) - points.amin(dim=1)).max()
        return (extent / 100.0).clamp(min=1e-6).item()

    def forward(self, feats, points):
        """Forward pass for single point cloud.

        Args:
            feats: (B, N, C) point features
            points: (B, N, 3) point coordinates

        Returns:
            feats: (B, N, C) updated features
        """
        B, N, C = feats.shape
        grid_size = self._get_grid_size(points)
        blocks_per_dir = self.num_layers // 2

        out = torch.zeros_like(feats)
        order_gammas = [self.OrderScale_gamma_1, self.OrderScale_gamma_2]
        order_betas = [self.OrderScale_beta_1, self.OrderScale_beta_2]

        for d, order_name in enumerate(_HILBERT_DIRECTIONS):
            _, order_idx, inv_idx, x_sorted, _ = serialization(
                points, feat=feats, x_res=None, order=order_name,
                grid_size=grid_size,
            )

            x = apply_OrderScale(x_sorted, order_gammas[d], order_betas[d])
            for b in range(blocks_per_dir):
                x = self.layers[d * blocks_per_dir + b](x)

            x_unsorted = x.flatten(0, 1)[inv_idx[0]].reshape(B, N, C).contiguous()
            out = out + x_unsorted

        out = out / 2.0
        out = self.aggregator(out)
        return out


class InterCloudMambaBlock(nn.Module):
    """Joint Mamba for cross-cloud processing with bidirectional Hilbert serialization.

    Hilbert-serializes ref+src in a shared coordinate space ('hilbert' + 'hilbert-trans'),
    creating a 1D sequence where nearby points (across clouds) are interleaved.
    Analogous to cross-attention in GeoTransformer: inter-cloud information exchange.

    Uses identical bidirectional scanning as JointMambaPC_v2.
    GSE embeddings should be added externally BEFORE calling this module.

    Args:
        feature_dim: feature dimension
        depth: total Mamba blocks (must be even, split across 2 directions)
        ssm_cfg: Mamba SSM config dict
        norm_epsilon: LayerNorm epsilon
        rms_norm: use RMSNorm
        initializer_cfg: weight init config
        fused_add_norm: fuse add + norm
        residual_in_fp32: keep residual in fp32
    """

    def __init__(
        self,
        feature_dim: int,
        depth: int = 4,
        ssm_cfg=None,
        norm_epsilon: float = 1e-5,
        rms_norm: bool = False,
        initializer_cfg=None,
        fused_add_norm=False,
        residual_in_fp32=False,
    ):
        super().__init__()
        if depth % 2 != 0:
            raise ValueError(f"depth ({depth}) must be even (bidirectional: 2 directions)")

        self.feature_dim = feature_dim
        self.residual_in_fp32 = residual_in_fp32
        self.fused_add_norm = fused_add_norm

        blocks_per_dir = depth // 2
        self.num_layers = depth

        self.layers = nn.ModuleList()
        for d in range(2):
            for b in range(blocks_per_dir):
                layer_idx = d * blocks_per_dir + b
                self.layers.append(create_block(
                    feature_dim,
                    ssm_cfg=ssm_cfg,
                    norm_epsilon=norm_epsilon,
                    rms_norm=rms_norm,
                    residual_in_fp32=residual_in_fp32,
                    fused_add_norm=fused_add_norm,
                    layer_idx=layer_idx,
                ))

        self.apply(
            partial(
                _init_weights,
                n_layer=depth,
                **(initializer_cfg if initializer_cfg is not None else {}),
            )
        )

        self.OrderScale_gamma_1, self.OrderScale_beta_1 = init_OrderScale(feature_dim)
        self.OrderScale_gamma_2, self.OrderScale_beta_2 = init_OrderScale(feature_dim)

        self.aggregator_ref = GLU(feature_dim, feature_dim)
        self.aggregator_src = GLU(feature_dim, feature_dim)

    def _get_grid_size(self, ref_points, src_points):
        all_points = torch.cat([ref_points, src_points], dim=1)
        extent = (all_points.amax(dim=1) - all_points.amin(dim=1)).max()
        return (extent / 100.0).clamp(min=1e-6).item()

    def forward(self, ref_feats, src_feats, ref_points, src_points):
        """Forward pass for cross-cloud joint processing.

        Args:
            ref_feats: (B, N, C) reference point features
            src_feats: (B, M, C) source point features
            ref_points: (B, N, 3) reference point coordinates
            src_points: (B, M, 3) source point coordinates

        Returns:
            ref_feats: (B, N, C) updated reference features
            src_feats: (B, M, C) updated source features
        """
        B, N, C = ref_feats.shape
        M = src_feats.shape[1]
        L = N + M
        grid_size = self._get_grid_size(ref_points, src_points)
        blocks_per_dir = self.num_layers // 2

        joint_points = torch.cat([ref_points, src_points], dim=1)  # (B, L, 3)
        joint_feats = torch.cat([ref_feats, src_feats], dim=1)     # (B, L, C)

        ref_out = torch.zeros_like(ref_feats)
        src_out = torch.zeros_like(src_feats)
        order_gammas = [self.OrderScale_gamma_1, self.OrderScale_gamma_2]
        order_betas = [self.OrderScale_beta_1, self.OrderScale_beta_2]

        for d, order_name in enumerate(_HILBERT_DIRECTIONS):
            _, order_idx, inv_idx, joint_sorted, _ = serialization(
                joint_points, feat=joint_feats, x_res=None, order=order_name,
                grid_size=grid_size,
            )

            x = apply_OrderScale(joint_sorted, order_gammas[d], order_betas[d])
            for b in range(blocks_per_dir):
                x = self.layers[d * blocks_per_dir + b](x)

            joint_unsorted = x.flatten(0, 1)[inv_idx[0]].reshape(B, L, C).contiguous()
            ref_out = ref_out + joint_unsorted[:, :N, :]
            src_out = src_out + joint_unsorted[:, N:, :]

        ref_out = ref_out / 2.0
        src_out = src_out / 2.0

        ref_out = self.aggregator_ref(ref_out)
        src_out = self.aggregator_src(src_out)

        return ref_out, src_out


class MambaConditionalTransformer(nn.Module):
    """Alternating self/cross Mamba blocks with bidirectional Hilbert serialization.

    Iterates through a list of block types, applying IntraCloudMambaBlock for 'self'
    (intra-cloud Hilbert Mamba) and InterCloudMambaBlock for 'cross' (inter-cloud
    joint Hilbert Mamba). GSE per-point embeddings are added once at the
    beginning before the first block.

    Uses identical bidirectional serialization ('hilbert' + 'hilbert-trans')
    as JointMambaPC_v2.

    Args:
        blocks: list of 'self' or 'cross' (e.g. ['self','cross','self','cross','self','cross'])
        feature_dim: hidden feature dimension
        self_depth: Mamba blocks per self-attention module (must be even)
        cross_depth: Mamba blocks per cross-attention module (must be even)
        ssm_cfg: Mamba SSM config dict
        norm_epsilon: LayerNorm epsilon
        rms_norm: use RMSNorm
        initializer_cfg: weight init config
        fused_add_norm: fuse add + norm
        residual_in_fp32: keep residual in fp32
    """

    def __init__(
        self,
        blocks,
        feature_dim,
        self_depth=4,
        cross_depth=4,
        ssm_cfg=None,
        norm_epsilon=1e-5,
        rms_norm=False,
        initializer_cfg=None,
        fused_add_norm=False,
        residual_in_fp32=False,
    ):
        super().__init__()
        self.blocks = blocks

        layers = []
        norms = []
        for blk in blocks:
            if blk not in ('self', 'cross'):
                raise ValueError(f'Unsupported block type "{blk}".')
            if blk == 'self':
                layers.append(IntraCloudMambaBlock(
                    feature_dim=feature_dim,
                    depth=self_depth,
                    ssm_cfg=ssm_cfg,
                    norm_epsilon=norm_epsilon,
                    rms_norm=rms_norm,
                    initializer_cfg=initializer_cfg,
                    fused_add_norm=fused_add_norm,
                    residual_in_fp32=residual_in_fp32,
                ))
            else:
                layers.append(InterCloudMambaBlock(
                    feature_dim=feature_dim,
                    depth=cross_depth,
                    ssm_cfg=ssm_cfg,
                    norm_epsilon=norm_epsilon,
                    rms_norm=rms_norm,
                    initializer_cfg=initializer_cfg,
                    fused_add_norm=fused_add_norm,
                    residual_in_fp32=residual_in_fp32,
                ))
            norms.append(nn.LayerNorm(feature_dim))
        self.layers = nn.ModuleList(layers)
        self.norms = nn.ModuleList(norms)

    def forward(
        self,
        ref_feats,
        src_feats,
        ref_points,
        src_points,
        ref_embeddings=None,
        src_embeddings=None,
    ):
        """Forward pass with alternating self/cross Mamba blocks.

        Args:
            ref_feats: (B, N, C) reference features
            src_feats: (B, M, C) source features
            ref_points: (B, N, 3) reference coordinates
            src_points: (B, M, 3) source coordinates
            ref_embeddings: (B, N, C) optional per-point GSE
            src_embeddings: (B, M, C) optional per-point GSE

        Returns:
            ref_feats: (B, N, C)
            src_feats: (B, M, C)
        """
        if ref_embeddings is not None:
            ref_feats = ref_feats + ref_embeddings
        if src_embeddings is not None:
            src_feats = src_feats + src_embeddings

        for i, blk in enumerate(self.blocks):
            ref_normed = self.norms[i](ref_feats)
            src_normed = self.norms[i](src_feats)
            if blk == 'self':
                new_ref = self.layers[i](ref_normed, ref_points)
                new_src = self.layers[i](src_normed, src_points)
            else:
                new_ref, new_src = self.layers[i](
                    ref_normed, src_normed, ref_points, src_points
                )
            ref_feats = ref_feats + new_ref
            src_feats = src_feats + new_src

            # NaN detection per block
            for name, t in [(f"block[{i}]({blk}) ref", ref_feats), (f"block[{i}]({blk}) src", src_feats)]:
                if torch.isnan(t).any():
                    print(f"[NaN DETECTED] MambaCondTrans {name}: shape={t.shape}, nan_count={torch.isnan(t).sum().item()}")

        return ref_feats, src_feats


if __name__ == '__main__':
    torch.manual_seed(0)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"device = {device}")

    B, N, M, C = 2, 32, 28, 128
    ref_feats = torch.randn(B, N, C, device=device)
    src_feats = torch.randn(B, M, C, device=device)
    ref_pts = torch.randn(B, N, 3, device=device)
    src_pts = torch.randn(B, M, 3, device=device)

    # Test IntraCloudMambaBlock
    print("\n=== Test IntraCloudMambaBlock ===")
    self_pc = IntraCloudMambaBlock(feature_dim=C, depth=4).to(device)
    self_pc.eval()
    with torch.no_grad():
        out = self_pc(ref_feats, ref_pts)
    assert tuple(out.shape) == (B, N, C), f"shape: {out.shape}"
    assert torch.isfinite(out).all()
    print("OK")

    # Test InterCloudMambaBlock
    print("\n=== Test InterCloudMambaBlock ===")
    cross_pc = InterCloudMambaBlock(feature_dim=C, depth=4).to(device)
    cross_pc.eval()
    with torch.no_grad():
        r_out, s_out = cross_pc(ref_feats, src_feats, ref_pts, src_pts)
    assert tuple(r_out.shape) == (B, N, C)
    assert tuple(s_out.shape) == (B, M, C)
    assert torch.isfinite(r_out).all() and torch.isfinite(s_out).all()
    print("OK")

    # Test MambaConditionalTransformer
    print("\n=== Test MambaConditionalTransformer ===")
    blocks = ['self', 'cross', 'self', 'cross', 'self', 'cross']
    cond = MambaConditionalTransformer(
        blocks=blocks, feature_dim=C, self_depth=4, cross_depth=4,
    ).to(device)
    cond.eval()
    ref_emb = torch.randn(B, N, C, device=device)
    src_emb = torch.randn(B, M, C, device=device)
    with torch.no_grad():
        r_out, s_out = cond(ref_feats, src_feats, ref_pts, src_pts,
                            ref_embeddings=ref_emb, src_embeddings=src_emb)
    assert tuple(r_out.shape) == (B, N, C)
    assert tuple(s_out.shape) == (B, M, C)
    assert torch.isfinite(r_out).all() and torch.isfinite(s_out).all()
    print("OK")

    # Test backward
    print("\n=== Test backward ===")
    cond.train()
    r_out, s_out = cond(ref_feats, src_feats, ref_pts, src_pts,
                        ref_embeddings=ref_emb, src_embeddings=src_emb)
    loss = r_out.sum() + s_out.sum()
    loss.backward()
    for name, p in cond.named_parameters():
        if p.grad is None and p.requires_grad:
            print(f"  WARNING: {name} has no grad")
    print(f"loss = {loss.item():.4f}")
    print("OK")

    print("\n[all tests] OK")
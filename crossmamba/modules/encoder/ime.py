import numpy as np
import torch
import torch.nn as nn

from crossmamba.modules.ops import pairwise_distance
from crossmamba.modules.transformer import SinusoidalPositionalEmbedding, RPEConditionalTransformer
from crossmamba.modules.mamba.joint_mamba import JointMambaPC_v2
from crossmamba.modules.mamba.blocks import MambaConditionalTransformer


class GeometricStructureEmbedding(nn.Module):
    def __init__(self, hidden_dim, sigma_d, sigma_a, angle_k, reduction_a='max'):
        super(GeometricStructureEmbedding, self).__init__()
        self.sigma_d = sigma_d
        self.sigma_a = sigma_a
        self.factor_a = 180.0 / (self.sigma_a * np.pi)
        self.angle_k = angle_k

        self.embedding = SinusoidalPositionalEmbedding(hidden_dim)
        self.proj_d = nn.Linear(hidden_dim, hidden_dim)
        self.proj_a = nn.Linear(hidden_dim, hidden_dim)

        self.reduction_a = reduction_a
        if self.reduction_a not in ['max', 'mean']:
            raise ValueError(f'Unsupported reduction mode: {self.reduction_a}.')

    @torch.no_grad()
    def get_embedding_indices(self, points):
        r"""Compute discretized indices for geometric structure embedding.

        Two types of geometric descriptors are computed for every point pair (i, j):
        1. Pair-wise distance: |p_i - p_j| / sigma_d -> d_indices[B, N, N]
        2. Triplet-wise angle: angle between vectors (p_i -> p_j) and (p_i -> p_k),
           where k is among p_i's angle_k nearest neighbors -> a_indices[B, N, N, k]

        These indices are later fed into sinusoidal positional embedding to produce
        continuous geometric embeddings that capture local 3D structure.

        Args:
            points: Superpoint coordinates, shape (B, N, 3).

        Returns:
            d_indices: Distance embedding indices, shape (B, N, N).
            a_indices: Angular embedding indices, shape (B, N, N, k).
        """
        batch_size, num_point, _ = points.shape

        # ---- Pair-wise distance embedding ----
        dist_map = torch.sqrt(pairwise_distance(points, points))  # (B, N, N)
        d_indices = dist_map / self.sigma_d

        # ---- Triplet-wise angular embedding ----
        k = self.angle_k
        knn_indices = dist_map.topk(k=k + 1, dim=2, largest=False)[1][:, :, 1:]  # (B, N, k)
        knn_indices = knn_indices.unsqueeze(3).expand(batch_size, num_point, k, 3)  # (B, N, k, 3)
        expanded_points = points.unsqueeze(1).expand(batch_size, num_point, num_point, 3)  # (B, N, N, 3)
        knn_points = torch.gather(expanded_points, dim=2, index=knn_indices)  # (B, N, k, 3)

        ref_vectors = knn_points - points.unsqueeze(2)  # (B, N, k, 3)
        anc_vectors = points.unsqueeze(1) - points.unsqueeze(2)  # (B, N, N, 3)

        ref_vectors = ref_vectors.unsqueeze(2).expand(batch_size, num_point, num_point, k, 3)  # (B, N, N, k, 3)
        anc_vectors = anc_vectors.unsqueeze(3).expand(batch_size, num_point, num_point, k, 3)  # (B, N, N, k, 3)

        sin_values = torch.linalg.norm(torch.cross(ref_vectors, anc_vectors, dim=-1), dim=-1)  # (B, N, N, k)
        cos_values = torch.sum(ref_vectors * anc_vectors, dim=-1)  # (B, N, N, k)
        angles = torch.atan2(sin_values, cos_values)  # (B, N, N, k) in [0, pi]
        a_indices = angles * self.factor_a

        return d_indices, a_indices

    def forward(self, points):
        r"""Compute pairwise geometric structure embeddings.

        Args:
            points: (B, N, 3)

        Returns:
            pair_embeddings: (B, N, N, hidden_dim) pairwise geometric embeddings
            point_embeddings: (B, N, hidden_dim) per-point aggregated embeddings
        """
        d_indices, a_indices = self.get_embedding_indices(points)

        d_embeddings = self.embedding(d_indices)
        d_embeddings = self.proj_d(d_embeddings)

        a_embeddings = self.embedding(a_indices)
        a_embeddings = self.proj_a(a_embeddings)
        if self.reduction_a == 'max':
            a_embeddings = a_embeddings.max(dim=3)[0]
        else:
            a_embeddings = a_embeddings.mean(dim=3)

        pair_embeddings = d_embeddings + a_embeddings  # (B, N, N, hidden_dim)

        # Aggregate pairwise to per-point by averaging over the neighbor dimension
        point_embeddings = pair_embeddings.mean(dim=2)  # (B, N, hidden_dim)

        return pair_embeddings, point_embeddings


class InterleavedMambaEncoder(nn.Module):
    def __init__(
        self,
        input_dim,
        output_dim,
        trans_dim,
        sigma_d,
        sigma_a,
        angle_k,
        reduction_a='max',
        # legacy mode: single JointMambaPC_v2
        mamba_depth=12,
        # self/cross mode: alternating IntraCloudMambaBlock + InterCloudMambaBlock
        self_depth=0,
        cross_depth=0,
        blocks=None,
        rms_norm=False,
        drop_out=0.,
        drop_path=0.,
        max_num_nodes=None,
    ):
        r"""Geometric Transformer v2 with Mamba backbone.

        Two modes:
        - Legacy (self_depth=0, cross_depth=0): single JointMambaPC_v2 processes
          ref+src jointly with bidirectional Hilbert scan.
        - Self/Cross (self_depth>0, cross_depth>0): alternating IntraCloudMambaBlock
          and InterCloudMambaBlock blocks with bidirectional Hilbert scan, GSE added once
          at the start.

        Both modes use identical bidirectional serialization ('hilbert' + 'hilbert-trans').

        Args:
            input_dim: input feature dimension (e.g. 1024 from KPConv backbone)
            output_dim: output feature dimension (e.g. 256)
            trans_dim: transformer hidden dimension (e.g. 256)
            sigma_d: temperature of distance embedding
            sigma_a: temperature of angular embedding
            angle_k: number of nearest neighbors for angular embedding
            reduction_a: angular reduction mode ['max', 'mean']
            mamba_depth: number of Mamba blocks (legacy mode)
            self_depth: Mamba blocks per self block (self/cross mode, must be even)
            cross_depth: Mamba blocks per cross block (self/cross mode, must be even)
            blocks: list of 'self'/'cross' (self/cross mode, default ['self','cross']*3)
            rms_norm: use RMSNorm in Mamba blocks
            drop_out: dropout rate
            drop_path: stochastic depth rate
        """
        super().__init__()

        self.embedding = GeometricStructureEmbedding(
            trans_dim, sigma_d, sigma_a, angle_k, reduction_a=reduction_a,
        )

        self.in_proj = nn.Linear(input_dim, trans_dim)

        if self_depth > 0 and cross_depth > 0:
            if blocks is None:
                blocks = ['self', 'cross', 'self', 'cross', 'self', 'cross']
            self.transformer = MambaConditionalTransformer(
                blocks=blocks,
                feature_dim=trans_dim,
                self_depth=self_depth,
                cross_depth=cross_depth,
                ssm_cfg=None,
                rms_norm=rms_norm,
                residual_in_fp32=True,
                fused_add_norm=False,
            )
            self._use_self_cross = True
        else:
            class _MambaCfg:
                pass
            _MambaCfg.trans_dim = trans_dim
            _MambaCfg.depth = mamba_depth
            _MambaCfg.rms_norm = rms_norm
            _MambaCfg.drop_out = drop_out
            _MambaCfg.drop_path = drop_path
            self.transformer = JointMambaPC_v2(_MambaCfg)
            self._use_self_cross = False

        self.out_proj = nn.Linear(trans_dim, output_dim)
        self.max_num_nodes = max_num_nodes

    def forward(
        self,
        ref_points,
        src_points,
        ref_feats,
        src_feats,
        ref_masks=None,
        src_masks=None,
    ):
        r"""Geometric Mamba v2 forward pass.

        Args:
            ref_points (Tensor): (B, N, 3)
            src_points (Tensor): (B, M, 3)
            ref_feats (Tensor): (B, N, C)
            src_feats (Tensor): (B, M, C)
            ref_masks (Optional[BoolTensor]): (B, N)
            src_masks (Optional[BoolTensor]): (B, M)

        Returns:
            ref_feats: torch.Tensor (B, N, output_dim)
            src_feats: torch.Tensor (B, M, output_dim)
        """
        orig_ref_feats = ref_feats
        orig_src_feats = src_feats

        ref_feats = self.in_proj(ref_feats)   # (B, N, trans_dim)
        src_feats = self.in_proj(src_feats)   # (B, M, trans_dim)

        # Cap node count to avoid O(N^2) memory explosion in GeometricStructureEmbedding
        ref_kept = src_kept = None
        if self.max_num_nodes is not None:
            if ref_points.shape[1] > self.max_num_nodes:
                ref_kept = torch.randperm(ref_points.shape[1], device=ref_points.device)[:self.max_num_nodes]
                ref_points = ref_points[:, ref_kept]
                ref_feats = ref_feats[:, ref_kept]
            if src_points.shape[1] > self.max_num_nodes:
                src_kept = torch.randperm(src_points.shape[1], device=src_points.device)[:self.max_num_nodes]
                src_points = src_points[:, src_kept]
                src_feats = src_feats[:, src_kept]

        _, ref_point_emb = self.embedding(ref_points)
        _, src_point_emb = self.embedding(src_points)

        ref_feats, src_feats = self.transformer(
            ref_feats=ref_feats,
            src_feats=src_feats,
            ref_points=ref_points,
            src_points=src_points,
            ref_embeddings=ref_point_emb,
            src_embeddings=src_point_emb,
        )

        ref_feats = self.out_proj(ref_feats)
        src_feats = self.out_proj(src_feats)

        # Scatter back to original size
        if ref_kept is not None:
            full = self.out_proj(self.in_proj(orig_ref_feats))
            full[:, ref_kept] = ref_feats
            ref_feats = full
        if src_kept is not None:
            full = self.out_proj(self.in_proj(orig_src_feats))
            full[:, src_kept] = src_feats
            src_feats = full

        return ref_feats, src_feats

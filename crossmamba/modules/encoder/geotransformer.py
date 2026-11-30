import numpy as np
import torch
import torch.nn as nn

from crossmamba.modules.ops import pairwise_distance
from crossmamba.modules.transformer import SinusoidalPositionalEmbedding, RPEConditionalTransformer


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
                d_indices[i, j] = Euclidean distance(i, j) / sigma_d.
            a_indices: Angular embedding indices, shape (B, N, N, k).
                a_indices[i, j, t] = angle between vector(i->j) and vector(i->k_t), scaled by factor_a.
        """
        batch_size, num_point, _ = points.shape

        # ---- Pair-wise distance embedding ----
        # Compute Euclidean distance matrix and normalize by sigma_d to get
        # discretization indices. Small sigma_d -> finer distance resolution.
        dist_map = torch.sqrt(pairwise_distance(points, points))  # (B, N, N)
        d_indices = dist_map / self.sigma_d

        # ---- Triplet-wise angular embedding ----
        k = self.angle_k
        # For each point, find its k nearest neighbors (exclude self at rank 0).
        # knn_indices: (B, N, k) — indices of k nearest neighbors per point.
        knn_indices = dist_map.topk(k=k + 1, dim=2, largest=False)[1][:, :, 1:]  # (B, N, k)
        knn_indices = knn_indices.unsqueeze(3).expand(batch_size, num_point, k, 3)  # (B, N, k, 3)
        expanded_points = points.unsqueeze(1).expand(batch_size, num_point, num_point, 3)  # (B, N, N, 3)
        knn_points = torch.gather(expanded_points, dim=2, index=knn_indices)  # (B, N, k, 3)

        # ref_vectors: vectors from p_i to each of its k neighbors, shape (B, N, k, 3).
        ref_vectors = knn_points - points.unsqueeze(2)  # (B, N, k, 3)
        # anc_vectors: vectors from p_i to every other point p_j, shape (B, N, N, 3).
        anc_vectors = points.unsqueeze(1) - points.unsqueeze(2)  # (B, N, N, 3)

        # Broadcast to (B, N, N, k, 3) to compute angle between each (i->j) and (i->k_t).
        ref_vectors = ref_vectors.unsqueeze(2).expand(batch_size, num_point, num_point, k, 3)  # (B, N, N, k, 3)
        anc_vectors = anc_vectors.unsqueeze(3).expand(batch_size, num_point, num_point, k, 3)  # (B, N, N, k, 3)

        # Angle via atan2(sin, cos) — numerically stable for all angle ranges.
        # sin = |ref x anc|, cos = ref . anc
        sin_values = torch.linalg.norm(torch.cross(ref_vectors, anc_vectors, dim=-1), dim=-1)  # (B, N, N, k)
        cos_values = torch.sum(ref_vectors * anc_vectors, dim=-1)  # (B, N, N, k)
        angles = torch.atan2(sin_values, cos_values)  # (B, N, N, k) in [0, pi]
        # Convert to discretization index: factor_a = 180 / (sigma_a * pi),
        # so a_indices[i,j,t] = angle_in_degrees / sigma_a.
        a_indices = angles * self.factor_a

        return d_indices, a_indices

    def forward(self, points):
        d_indices, a_indices = self.get_embedding_indices(points)

        d_embeddings = self.embedding(d_indices)
        d_embeddings = self.proj_d(d_embeddings)

        a_embeddings = self.embedding(a_indices)
        a_embeddings = self.proj_a(a_embeddings)
        if self.reduction_a == 'max':
            a_embeddings = a_embeddings.max(dim=3)[0]
        else:
            a_embeddings = a_embeddings.mean(dim=3)

        embeddings = d_embeddings + a_embeddings

        return embeddings


class GeometricTransformer(nn.Module):
    def __init__(
        self,
        input_dim,
        output_dim,
        hidden_dim,
        num_heads,
        blocks,
        sigma_d,
        sigma_a,
        angle_k,
        dropout=None,
        activation_fn='ReLU',
        reduction_a='max',
        max_num_nodes=None,
    ):
        r"""Geometric Transformer (crossmamba).

        Args:
            input_dim: input feature dimension
            output_dim: output feature dimension
            hidden_dim: hidden feature dimension
            num_heads: number of head in transformer
            blocks: list of 'self' or 'cross'
            sigma_d: temperature of distance
            sigma_a: temperature of angles
            angle_k: number of nearest neighbors for angular embedding
            activation_fn: activation function
            reduction_a: reduction mode of angular embedding ['max', 'mean']
        """
        super(GeometricTransformer, self).__init__()

        self.embedding = GeometricStructureEmbedding(hidden_dim, sigma_d, sigma_a, angle_k, reduction_a=reduction_a)

        self.in_proj = nn.Linear(input_dim, hidden_dim)
        self.transformer = RPEConditionalTransformer(
            blocks, hidden_dim, num_heads, dropout=dropout, activation_fn=activation_fn
        )
        self.out_proj = nn.Linear(hidden_dim, output_dim)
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
        r"""Geometric Transformer

        Args:
            ref_points (Tensor): (B, N, 3)
            src_points (Tensor): (B, M, 3)
            ref_feats (Tensor): (B, N, C)
            src_feats (Tensor): (B, M, C)
            ref_masks (Optional[BoolTensor]): (B, N)
            src_masks (Optional[BoolTensor]): (B, M)

        Returns:
            ref_feats: torch.Tensor (B, N, C)
            src_feats: torch.Tensor (B, M, C)
        """
        # Save original feats for scatter-back of unselected points
        orig_ref_feats = ref_feats
        orig_src_feats = src_feats

        ref_feats = self.in_proj(ref_feats)  # [B, N, 256]
        src_feats = self.in_proj(src_feats)  # [B, M, 256]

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

        ref_embeddings = self.embedding(ref_points)
        src_embeddings = self.embedding(src_points)

        ref_feats, src_feats = self.transformer(
            ref_feats,
            src_feats,
            ref_embeddings,
            src_embeddings,
            masks0=ref_masks,
            masks1=src_masks,
        )

        ref_feats = self.out_proj(ref_feats)
        src_feats = self.out_proj(src_feats)

        # Scatter back to original size — unselected points get out_proj(in_proj(feats))
        if ref_kept is not None:
            full = self.out_proj(self.in_proj(orig_ref_feats))
            full[:, ref_kept] = ref_feats
            ref_feats = full
        if src_kept is not None:
            full = self.out_proj(self.in_proj(orig_src_feats))
            full[:, src_kept] = src_feats
            src_feats = full

        return ref_feats, src_feats

r"""Forest-GSE: 林业场景增强几何结构嵌入 (Level 1)

针对树木特征的增强几何嵌入模块，包含：
- Trunk-GSE: 树干几何嵌入 (直径变化率、倾斜角度、分支角度)
- Crown-GSE: 树冠结构嵌入 (高度变化、体积特征、密度分布)
- Tree-GSE: 树木整体嵌入 (树高/冠高比、连接角度、垂直结构)
- Fusion: 多尺度特征融合

数值稳定设计：所有特征基于统计量（比值、角度、标准差），
不使用大距离的正弦嵌入，天然数值稳定。

同时包含 DominanceEnhancer: 高完整性源主导特征增强。
"""

import torch
import torch.nn as nn


class PairwiseDistanceEncoder(nn.Module):
    """成对距离编码器: 用 MLP 替代正弦嵌入.

    原始 GSE 使用 sin(dist / sigma) 正弦编码，当点对距离很大时
    数值不稳定。本模块使用 MLP 直接编码距离值，天然支持任意距离范围。

    对每个点，取 top-k 最近邻的距离，通过 MLP 编码后 max 聚合。

    Args:
        hidden_dim: 输出维度
        angle_k: 近邻数 (与原始 GSE 的 angle_k 对应)
    """

    def __init__(self, hidden_dim, angle_k=3):
        super().__init__()
        self.angle_k = angle_k
        # MLP 编码距离: 标量距离 → hidden_dim
        self.dist_encoder = nn.Sequential(
            nn.Linear(1, 64),
            nn.ReLU(),
            nn.Linear(64, hidden_dim),
        )

    def forward(self, points):
        """
        Args:
            points: (B, N, 3) 超级点坐标

        Returns:
            (B, N, hidden_dim) 成对距离嵌入
        """
        B, N, _ = points.shape

        # 计算成对欧氏距离: (B, N, N)
        dist = torch.cdist(points, points)

        # Top-k 最近邻 (排除自身)
        k = min(self.angle_k + 1, N)
        topk_dist, _ = dist.topk(k=k, dim=2, largest=False)  # (B, N, k)
        topk_dist = topk_dist[:, :, 1:]  # 排除自身距离=0, (B, N, angle_k)

        # MLP 编码每个距离
        dist_emb = self.dist_encoder(topk_dist.unsqueeze(-1))  # (B, N, k, H)

        # Max 聚合 over k 近邻
        dist_emb = dist_emb.max(dim=2).values  # (B, N, H)

        return dist_emb


class TrunkGSE(nn.Module):
    """树干几何嵌入: 直径变化率、倾斜角度、分支角度分布."""

    def __init__(self, hidden_dim):
        super().__init__()
        self.embed = nn.Sequential(
            nn.Linear(3, 64),
            nn.ReLU(),
            nn.Linear(64, hidden_dim),
        )

    def forward(self, points):
        """
        Args:
            points: (B, N, 3) 点云坐标

        Returns:
            (B, N, hidden_dim) 树干几何嵌入
        """
        B, N, _ = points.shape
        feats = []
        for b in range(B):
            pts = points[b]
            feats.append(self._compute_trunk_features(pts))
        return torch.stack(feats, dim=0)

    def _compute_trunk_features(self, pts):
        """计算单个点云的树干特征."""
        N = pts.shape[0]
        device = pts.device
        z = pts[:, 2]

        z_min, z_max = z.min(), z.max()
        z_range = z_max - z_min + 1e-6
        bottom_mask = z < (z_min + 0.2 * z_range)
        top_mask = z > (z_min + 0.8 * z_range)

        # 直径变化率
        d_bottom = self._horizontal_spread(pts[bottom_mask]) if bottom_mask.sum() > 1 else torch.tensor(0.0, device=device)
        d_top = self._horizontal_spread(pts[top_mask]) if top_mask.sum() > 1 else torch.tensor(0.0, device=device)
        diameter_rate = (d_top - d_bottom) / z_range

        # 倾斜角度
        if bottom_mask.sum() > 0 and top_mask.sum() > 0:
            center_bottom = pts[bottom_mask].mean(dim=0)
            center_top = pts[top_mask].mean(dim=0)
            horizontal_dist = torch.norm(center_top[:2] - center_bottom[:2])
            vertical_dist = center_top[2] - center_bottom[2] + 1e-6
            tilt_angle = torch.atan2(horizontal_dist, vertical_dist)
        else:
            tilt_angle = torch.tensor(0.0, device=device)

        # 分支角度
        branch_angle_mean = self._compute_branch_angles(pts)

        trunk_feats = torch.stack([
            diameter_rate,
            tilt_angle,
            branch_angle_mean
        ]).unsqueeze(0).expand(N, -1)

        return self.embed(trunk_feats)

    @staticmethod
    def _horizontal_spread(pts):
        """计算点集的水平扩展范围."""
        if pts.shape[0] < 2:
            return torch.tensor(0.0, device=pts.device)
        xy = pts[:, :2]
        return torch.norm(xy.max(dim=0).values - xy.min(dim=0).values)

    @staticmethod
    def _compute_branch_angles(pts):
        """计算点与最近邻方向和垂直轴的夹角均值."""
        N = pts.shape[0]
        if N < 2:
            return torch.tensor(0.0, device=pts.device)

        dist = torch.cdist(pts.unsqueeze(0), pts.unsqueeze(0)).squeeze(0)
        dist.fill_diagonal_(float('inf'))

        nn_idx = dist.min(dim=1).indices
        nn_dirs = pts[nn_idx] - pts
        vertical = torch.tensor([0.0, 0.0, 1.0], device=pts.device)

        nn_norm = nn_dirs.norm(dim=1, keepdim=True).clamp(min=1e-6)
        cos_angle = (nn_dirs @ vertical) / nn_norm.squeeze(1)
        angles = torch.acos(cos_angle.clamp(-1, 1))

        return angles.mean()


class CrownGSE(nn.Module):
    """树冠结构嵌入: 高度变化、体积特征、密度分布."""

    def __init__(self, hidden_dim):
        super().__init__()
        self.embed = nn.Sequential(
            nn.Linear(3, 64),
            nn.ReLU(),
            nn.Linear(64, hidden_dim),
        )

    def forward(self, points):
        B, N, _ = points.shape
        feats = []
        for b in range(B):
            feats.append(self._compute_crown_features(points[b]))
        return torch.stack(feats, dim=0)

    def _compute_crown_features(self, pts):
        N = pts.shape[0]
        device = pts.device

        height_var = pts[:, 2].std()
        bbox_size = pts.max(dim=0).values - pts.min(dim=0).values
        volume = bbox_size.prod().clamp(min=1e-6)
        density = N / volume

        crown_feats = torch.stack([
            height_var,
            volume,
            density
        ]).unsqueeze(0).expand(N, -1)

        return self.embed(crown_feats)


class TreeGSE(nn.Module):
    """树木整体嵌入: 树高/冠高比、连接角度、垂直结构变化."""

    def __init__(self, hidden_dim):
        super().__init__()
        self.embed = nn.Sequential(
            nn.Linear(3, 64),
            nn.ReLU(),
            nn.Linear(64, hidden_dim),
        )

    def forward(self, points):
        B, N, _ = points.shape
        feats = []
        for b in range(B):
            feats.append(self._compute_tree_features(points[b]))
        return torch.stack(feats, dim=0)

    def _compute_tree_features(self, pts):
        N = pts.shape[0]
        device = pts.device
        z = pts[:, 2]
        z_min, z_max = z.min(), z.max()

        H_tree = z_max - z_min
        z_mid = (z_min + z_max) / 2
        crown_mask = z > z_mid
        H_crown = (z[crown_mask].max() - z[crown_mask].min()) if crown_mask.sum() > 1 else H_tree
        H_ratio = H_tree / (H_crown + 1e-6)

        trunk_mask = z < z_mid
        if trunk_mask.sum() > 0 and crown_mask.sum() > 0:
            trunk_top = pts[trunk_mask][z[trunk_mask].argmax()]
            crown_bottom = pts[crown_mask][z[crown_mask].argmin()]
            h_dist = torch.norm(trunk_top[:2] - crown_bottom[:2])
            v_dist = trunk_top[2] - crown_bottom[2] + 1e-6
            connection_angle = torch.atan2(h_dist, v_dist)
        else:
            connection_angle = torch.tensor(0.0, device=device)

        vertical_var = z.std()

        tree_feats = torch.stack([
            H_ratio,
            connection_angle,
            vertical_var
        ]).unsqueeze(0).expand(N, -1)

        return self.embed(tree_feats)


class ForestGSE(nn.Module):
    """Forest-GSE: 林业场景增强几何结构嵌入.

    组合两种几何信息:
    1. 成对距离编码 (PairwiseDistanceEncoder): MLP 编码 top-k 近邻距离
       — 恢复原始 GSE 的成对几何建模能力，避免正弦嵌入的数值问题
    2. 林业特征 (Trunk/Crown/Tree GSE): 基于统计量的树木结构特征

    Args:
        hidden_dim: 隐藏维度
        sigma_d, sigma_a: 保留接口兼容，不使用
        angle_k: 近邻数，用于距离编码和角度计算
        reduction_a: 保留接口兼容，不使用
    """

    def __init__(self, hidden_dim, sigma_d=4.0, sigma_a=15, angle_k=3, reduction_a='max'):
        super().__init__()
        # 成对距离编码 (替代原始 GSE 的正弦嵌入)
        self.dist_encoder = PairwiseDistanceEncoder(hidden_dim, angle_k=angle_k)
        # 林业专用特征
        self.trunk_gse = TrunkGSE(hidden_dim)
        self.crown_gse = CrownGSE(hidden_dim)
        self.tree_gse = TreeGSE(hidden_dim)

        # 融合: 4 * hidden_dim -> hidden_dim
        self.fusion = nn.Sequential(
            nn.Linear(hidden_dim * 4, hidden_dim * 2),
            nn.ReLU(),
            nn.Linear(hidden_dim * 2, hidden_dim),
        )
        self.norm = nn.LayerNorm(hidden_dim)

    def forward(self, points):
        """
        Args:
            points: (B, N, 3) 超级点坐标

        Returns:
            (B, N, hidden_dim) 融合后的几何结构嵌入
        """
        # 成对距离编码 (恢复 GSE 的几何建模能力)
        dist_emb = self.dist_encoder(points)    # (B, N, H)
        # 林业专用特征
        trunk_emb = self.trunk_gse(points)      # (B, N, H)
        crown_emb = self.crown_gse(points)      # (B, N, H)
        tree_emb = self.tree_gse(points)        # (B, N, H)

        combined = torch.cat([dist_emb, trunk_emb, crown_emb, tree_emb], dim=-1)  # (B, N, 4H)
        return self.norm(self.fusion(combined))  # (B, N, H)


class DominanceEnhancer(nn.Module):
    """DominanceEnhancer: 高完整性源主导特征增强.

    当没有完整性信息时使用可学习默认权重。

    Args:
        hidden_dim: 特征维度
    """

    def __init__(self, hidden_dim):
        super().__init__()
        self.default_alpha = nn.Parameter(torch.tensor(0.5))
        self.gate = nn.Sequential(
            nn.Linear(hidden_dim * 2, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.Sigmoid(),
        )

    def forward(self, ref_feats, src_feats, completeness_info=None):
        """
        Args:
            ref_feats: (B, N, C) 参考端特征
            src_feats: (B, M, C) 源端特征
            completeness_info: 可选的完整性信息

        Returns:
            ref_feats: (B, N, C) 增强后的参考端特征
            src_feats: (B, M, C) 增强后的源端特征
        """
        B, N, C = ref_feats.shape
        _, M, _ = src_feats.shape

        if completeness_info is not None:
            C_ref = (completeness_info['ref']['trunk'] + completeness_info['ref']['crown']) / 2
            C_src = (completeness_info['src']['trunk'] + completeness_info['src']['crown']) / 2
            total = C_ref + C_src + 1e-6
            alpha_ref = C_ref / total
            alpha_src = C_src / total
        else:
            alpha_ref = self.default_alpha
            alpha_src = 1 - self.default_alpha

        # ref 从 src 补充
        src_global = src_feats.mean(dim=1, keepdim=True).expand(-1, N, -1)
        ref_gate = self.gate(torch.cat([ref_feats, src_global], dim=-1))
        ref_enhanced = ref_feats + alpha_src * ref_gate * (src_global - ref_feats)

        # src 从 ref 补充
        ref_global = ref_feats.mean(dim=1, keepdim=True).expand(-1, M, -1)
        src_gate = self.gate(torch.cat([src_feats, ref_global], dim=-1))
        src_enhanced = src_feats + alpha_ref * src_gate * (ref_global - src_feats)

        return ref_enhanced, src_enhanced

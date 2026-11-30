# Copyright (c) 2024, GeoMamba++ Authors.
"""
完整性估计模块

估计树干和树冠的完整性分数 C ∈ [0, 1]。

对于ULS-TLS场景：
- ULS: 树冠完整度高 (C_crown ≈ 0.8-1.0)，树干完整度低 (C_trunk ≈ 0.2-0.4)
- TLS: 树干完整度高 (C_trunk ≈ 0.8-1.0)，树冠完整度低 (C_crown ≈ 0.3-0.5)
"""

import torch
import torch.nn as nn
import numpy as np
from typing import Dict, Tuple, Optional, Literal
from dataclasses import dataclass


@dataclass
class RegionFractionResult:
    """完整性估计结果"""
    trunk_completeness: float  # C_trunk ∈ [0, 1]
    crown_completeness: float  # C_crown ∈ [0, 1]
    trunk_confidence: float    # 估计置信度
    crown_confidence: float    # 估计置信度
    sensor_type: str           # 推断的传感器类型 ('ULS', 'TLS', 'Unknown')


class RegionFractionEstimator(nn.Module):
    """
    完整性估计器

    基于以下特征估计树干/树冠完整性：
    1. 点密度：完整区域密度较高且均匀
    2. 几何连续性：完整区域几何连续性好
    3. 高度覆盖率：完整区域高度覆盖率高
    4. 水平覆盖范围：完整区域水平覆盖范围大

    对于ULS-TLS场景的特殊处理：
    - ULS从上方扫描：树冠完整，树干稀疏
    - TLS从地面扫描：树干完整，树冠稀疏
    """

    def __init__(
        self,
        reference_density: float = 100.0,
        min_points_for_estimation: int = 50,
        use_sensor_prior: bool = True,
    ):
        """
        Args:
            reference_density: 参考点密度（点/平方米）
            min_points_for_estimation: 最小估计点数
            use_sensor_prior: 是否使用传感器先验知识
        """
        super().__init__()
        self.reference_density = reference_density
        self.min_points = min_points_for_estimation
        self.use_sensor_prior = use_sensor_prior

        # 树干完整性评估网络（轻量级MLP）
        self.trunk_estimator = nn.Sequential(
            nn.Linear(5, 32),
            nn.ReLU(),
            nn.Linear(32, 16),
            nn.ReLU(),
            nn.Linear(16, 1),
            nn.Sigmoid(),
        )

        # 树冠完整性评估网络
        self.crown_estimator = nn.Sequential(
            nn.Linear(5, 32),
            nn.ReLU(),
            nn.Linear(32, 16),
            nn.ReLU(),
            nn.Linear(16, 1),
            nn.Sigmoid(),
        )

    def forward(
        self,
        points: torch.Tensor,
        trunk_mask: torch.Tensor,
        crown_mask: torch.Tensor,
        sensor_type: Optional[Literal['ULS', 'TLS', 'Photo']] = None,
    ) -> Dict[str, RegionFractionResult]:
        """
        估计树干和树冠的完整性

        Args:
            points: (B, N, 3) 或 (N, 3) 点云坐标
            trunk_mask: (B, N) 或 (N,) 树干点掩码
            crown_mask: (B, N) 或 (N,) 树冠点掩码
            sensor_type: 已知的传感器类型（可选）

        Returns:
            dict with keys 'trunk' and 'crown', each containing RegionFractionResult
        """
        # 处理输入维度
        squeeze_batch = False
        if points.dim() == 2:
            points = points.unsqueeze(0)
            trunk_mask = trunk_mask.unsqueeze(0)
            crown_mask = crown_mask.unsqueeze(0)
            squeeze_batch = True

        B = points.shape[0]
        results = []

        for b in range(B):
            pts = points[b]
            trunk_m = trunk_mask[b]
            crown_m = crown_mask[b]

            # 提取特征
            trunk_features = self._extract_completeness_features(pts, trunk_m)
            crown_features = self._extract_completeness_features(pts, crown_m)

            # 估计完整性分数
            trunk_score = self.trunk_estimator(trunk_features.unsqueeze(0)).squeeze()
            crown_score = self.crown_estimator(crown_features.unsqueeze(0)).squeeze()

            # 应用传感器先验
            if self.use_sensor_prior and sensor_type is None:
                sensor_type = self._infer_sensor_type(trunk_score, crown_score)

            if sensor_type == 'ULS':
                # ULS: 树冠更完整
                crown_score = torch.clamp(crown_score * 1.2, 0, 1)
                trunk_score = torch.clamp(trunk_score * 0.8, 0, 1)
            elif sensor_type == 'TLS':
                # TLS: 树干更完整
                trunk_score = torch.clamp(trunk_score * 1.2, 0, 1)
                crown_score = torch.clamp(crown_score * 0.8, 0, 1)
            elif sensor_type == 'Photo':
                # Photo: 树冠非常完整，树干极度稀疏
                crown_score = torch.clamp(crown_score * 1.3, 0, 1)
                trunk_score = torch.clamp(trunk_score * 0.6, 0, 1)

            # 计算置信度
            trunk_conf = self._compute_confidence(trunk_features)
            crown_conf = self._compute_confidence(crown_features)

            result = RegionFractionResult(
                trunk_completeness=trunk_score.item(),
                crown_completeness=crown_score.item(),
                trunk_confidence=trunk_conf,
                crown_confidence=crown_conf,
                sensor_type=sensor_type or 'Unknown',
            )
            results.append(result)

        if squeeze_batch:
            return {'completeness': results[0]}
        return {'completeness': results}

    def _extract_completeness_features(
        self,
        points: torch.Tensor,
        mask: torch.Tensor,
    ) -> torch.Tensor:
        """
        提取完整性评估特征

        特征包括：
        1. 归一化点数
        2. 高度覆盖率
        3. 水平覆盖范围
        4. 密度均匀性
        5. 几何连续性
        """
        device = points.device
        masked_points = points[mask]

        if len(masked_points) < self.min_points:
            return torch.zeros(5, device=device)

        # 1. 归一化点数
        n_points = len(masked_points) / len(points)

        # 2. 高度覆盖率
        z_all = points[:, 2]
        z_masked = masked_points[:, 2]
        z_range = z_all.max() - z_all.min() + 1e-6
        height_coverage = (z_masked.max() - z_masked.min()) / z_range

        # 3. 水平覆盖范围
        xy_all = points[:, :2]
        xy_masked = masked_points[:, :2]
        xy_all_range = (xy_all.max(dim=0)[0] - xy_all.min(dim=0)[0]).mean() + 1e-6
        xy_masked_range = (xy_masked.max(dim=0)[0] - xy_masked.min(dim=0)[0]).mean()
        xy_coverage = xy_masked_range / xy_all_range

        # 4. 密度均匀性（基于体素）
        density_uniformity = self._compute_density_uniformity(masked_points)

        # 5. 几何连续性（基于KNN距离）
        geometric_continuity = self._compute_geometric_continuity(masked_points)

        features = torch.tensor([
            n_points,
            height_coverage,
            xy_coverage,
            density_uniformity,
            geometric_continuity,
        ], device=device)

        return features

    def _compute_density_uniformity(self, points: torch.Tensor) -> float:
        """计算密度均匀性"""
        if len(points) < 100:
            return 0.5

        # 简单的体素化
        voxel_size = 0.5  # 0.5米体素
        voxel_indices = (points / voxel_size).floor().long()

        # 计算每个体素的点数
        unique_voxels, counts = torch.unique(
            voxel_indices, dim=0, return_counts=True
        )

        # 均匀性 = 1 - 变异系数
        mean_count = counts.float().mean()
        std_count = counts.float().std()
        cv = std_count / (mean_count + 1e-6)

        uniformity = torch.exp(-cv)  # 使用指数函数映射到[0,1]
        return uniformity.item()

    def _compute_geometric_continuity(self, points: torch.Tensor) -> float:
        """计算几何连续性"""
        if len(points) < 100:
            return 0.5

        # 随机采样点计算局部连续性
        n_samples = min(100, len(points))
        indices = torch.randperm(len(points))[:n_samples]
        sample_points = points[indices]

        # 计算到最近邻的距离
        distances = torch.cdist(sample_points, points)
        distances = distances.sort(dim=1)[0]
        knn_distances = distances[:, 1:6]  # 排除自身，取前5个最近邻

        # 连续性 = 平均KNN距离的倒数（归一化）
        mean_knn_dist = knn_distances.mean()
        continuity = torch.exp(-mean_knn_dist)

        return continuity.item()

    def _compute_confidence(self, features: torch.Tensor) -> float:
        """计算估计置信度"""
        # 基于点数和覆盖率的置信度
        n_points, height_cov, xy_cov = features[:3]

        # 点数越多，覆盖率越高，置信度越高
        confidence = (n_points * 0.4 + height_cov * 0.3 + xy_cov * 0.3).item()
        return min(1.0, confidence)

    def _infer_sensor_type(
        self,
        trunk_score: torch.Tensor,
        crown_score: torch.Tensor,
    ) -> str:
        """推断传感器类型"""
        diff = crown_score - trunk_score

        if diff > 0.2:
            return 'ULS'  # 树冠更完整 → ULS
        elif diff < -0.2:
            return 'TLS'  # 树干更完整 → TLS
        else:
            return 'Unknown'

    def estimate_pair_completeness(
        self,
        ref_points: torch.Tensor,
        src_points: torch.Tensor,
        ref_trunk_mask: torch.Tensor,
        ref_crown_mask: torch.Tensor,
        src_trunk_mask: torch.Tensor,
        src_crown_mask: torch.Tensor,
        ref_sensor_type: Optional[Literal['ULS', 'TLS', 'Photo']] = None,
        src_sensor_type: Optional[Literal['ULS', 'TLS', 'Photo']] = None,
    ) -> Dict[str, Dict[str, float]]:
        """
        估计点云对的完整性

        对于ULS-TLS配准场景：
        - ref: TLS (树干完整)
        - src: ULS (树冠完整)

        Returns:
            dict with keys 'ref' and 'src', each containing:
                - C_trunk: 树干完整性
                - C_crown: 树冠完整性
                - sensor_type: 传感器类型
        """
        ref_result = self.forward(
            ref_points, ref_trunk_mask, ref_crown_mask, ref_sensor_type
        )
        src_result = self.forward(
            src_points, src_trunk_mask, src_crown_mask, src_sensor_type
        )

        ref_comp = ref_result['completeness']
        src_comp = src_result['completeness']

        return {
            'ref': {
                'C_trunk': ref_comp.trunk_completeness,
                'C_crown': ref_comp.crown_completeness,
                'sensor_type': ref_comp.sensor_type,
            },
            'src': {
                'C_trunk': src_comp.trunk_completeness,
                'C_crown': src_comp.crown_completeness,
                'sensor_type': src_comp.sensor_type,
            },
        }


if __name__ == '__main__':
    """测试完整性估计模块"""
    print("=" * 60)
    print("测试 RegionFractionEstimator 模块")
    print("=" * 60)

    # 设置随机种子
    torch.manual_seed(42)

    def create_synthetic_tree_with_completeness(
        n_points=2000,
        trunk_ratio=0.4,
        trunk_completeness=1.0,
        crown_completeness=1.0,
        noise=0.05
    ):
        """
        创建带有指定完整性的模拟树木点云

        Args:
            trunk_completeness: 树干完整性 (0-1)，1.0表示完整
            crown_completeness: 树冠完整性 (0-1)，1.0表示完整
        """
        n_trunk = int(n_points * trunk_ratio * trunk_completeness)
        n_crown = int((n_points - int(n_points * trunk_ratio)) * crown_completeness)

        # 树干：圆柱形，下部
        if n_trunk > 0:
            theta = torch.rand(n_trunk) * 2 * 3.14159
            r = 0.2 + torch.rand(n_trunk) * 0.1
            z_trunk = torch.rand(n_trunk) * 4
            trunk_x = r * torch.cos(theta) + torch.randn(n_trunk) * noise
            trunk_y = r * torch.sin(theta) + torch.randn(n_trunk) * noise
            trunk_z = z_trunk + torch.randn(n_trunk) * noise
            trunk_pts = torch.stack([trunk_x, trunk_y, trunk_z], dim=1)
        else:
            trunk_pts = torch.zeros(0, 3)

        # 树冠：椭球形，上部
        if n_crown > 0:
            phi = torch.rand(n_crown) * 3.14159
            theta_c = torch.rand(n_crown) * 2 * 3.14159
            r_crown = 2.0 + torch.rand(n_crown) * 0.5
            crown_x = r_crown * torch.sin(phi) * torch.cos(theta_c) + torch.randn(n_crown) * noise
            crown_y = r_crown * torch.sin(phi) * torch.sin(theta_c) + torch.randn(n_crown) * noise
            crown_z = 4 + r_crown * torch.cos(phi) + torch.randn(n_crown) * noise
            crown_pts = torch.stack([crown_x, crown_y, crown_z], dim=1)
        else:
            crown_pts = torch.zeros(0, 3)

        points = torch.cat([trunk_pts, crown_pts], dim=0)

        # 创建掩码
        trunk_mask = torch.zeros(len(points), dtype=torch.bool)
        trunk_mask[:len(trunk_pts)] = True
        crown_mask = ~trunk_mask

        return points, trunk_mask, crown_mask

    # 测试1：完整性估计基本功能
    print("\n[测试1] 完整性估计基本功能")
    print("-" * 40)

    estimator = RegionFractionEstimator(use_sensor_prior=True)

    # 创建完整树木点云
    points_full, trunk_mask_full, crown_mask_full = create_synthetic_tree_with_completeness(
        n_points=2000, trunk_ratio=0.4, trunk_completeness=1.0, crown_completeness=1.0
    )

    result_full = estimator(points_full, trunk_mask_full, crown_mask_full)
    comp_full = result_full['completeness']

    print(f"完整树木点云:")
    print(f"  总点数: {len(points_full)}")
    print(f"  树干点数: {trunk_mask_full.sum().item()}")
    print(f"  树冠点数: {crown_mask_full.sum().item()}")
    print(f"  树干完整性: {comp_full.trunk_completeness:.3f}")
    print(f"  树冠完整性: {comp_full.crown_completeness:.3f}")
    print(f"  推断传感器类型: {comp_full.sensor_type}")

    # 测试2：ULS场景（树冠完整，树干稀疏）
    print("\n[测试2] ULS场景（树冠完整，树干稀疏）")
    print("-" * 40)

    points_uls, trunk_mask_uls, crown_mask_uls = create_synthetic_tree_with_completeness(
        n_points=2000, trunk_ratio=0.4, trunk_completeness=0.3, crown_completeness=0.95
    )

    result_uls = estimator(points_uls, trunk_mask_uls, crown_mask_uls, sensor_type='ULS')
    comp_uls = result_uls['completeness']

    print(f"ULS点云:")
    print(f"  总点数: {len(points_uls)}")
    print(f"  树干点数: {trunk_mask_uls.sum().item()}")
    print(f"  树冠点数: {crown_mask_uls.sum().item()}")
    print(f"  树干完整性: {comp_uls.trunk_completeness:.3f}")
    print(f"  树冠完整性: {comp_uls.crown_completeness:.3f}")
    print(f"  传感器类型: {comp_uls.sensor_type}")

    # 测试3：TLS场景（树干完整，树冠稀疏）
    print("\n[测试3] TLS场景（树干完整，树冠稀疏）")
    print("-" * 40)

    points_tls, trunk_mask_tls, crown_mask_tls = create_synthetic_tree_with_completeness(
        n_points=2000, trunk_ratio=0.4, trunk_completeness=0.95, crown_completeness=0.3
    )

    result_tls = estimator(points_tls, trunk_mask_tls, crown_mask_tls, sensor_type='TLS')
    comp_tls = result_tls['completeness']

    print(f"TLS点云:")
    print(f"  总点数: {len(points_tls)}")
    print(f"  树干点数: {trunk_mask_tls.sum().item()}")
    print(f"  树冠点数: {crown_mask_tls.sum().item()}")
    print(f"  树干完整性: {comp_tls.trunk_completeness:.3f}")
    print(f"  树冠完整性: {comp_tls.crown_completeness:.3f}")
    print(f"  传感器类型: {comp_tls.sensor_type}")

    # 测试4：点云对完整性估计
    print("\n[测试4] 点云对完整性估计（ULS-TLS配准场景）")
    print("-" * 40)

    pair_result = estimator.estimate_pair_completeness(
        ref_points=points_tls,
        src_points=points_uls,
        ref_trunk_mask=trunk_mask_tls,
        ref_crown_mask=crown_mask_tls,
        src_trunk_mask=trunk_mask_uls,
        src_crown_mask=crown_mask_uls,
        ref_sensor_type='TLS',
        src_sensor_type='ULS',
    )

    print(f"参考点云 (TLS):")
    print(f"  C_trunk: {pair_result['ref']['C_trunk']:.3f}")
    print(f"  C_crown: {pair_result['ref']['C_crown']:.3f}")
    print(f"  sensor_type: {pair_result['ref']['sensor_type']}")

    print(f"\n源点云 (ULS):")
    print(f"  C_trunk: {pair_result['src']['C_trunk']:.3f}")
    print(f"  C_crown: {pair_result['src']['C_crown']:.3f}")
    print(f"  sensor_type: {pair_result['src']['sensor_type']}")

    # 测试5：传感器类型自动推断
    print("\n[测试5] 传感器类型自动推断")
    print("-" * 40)

    # 不指定传感器类型，让模型自动推断
    result_infer_uls = estimator(points_uls, trunk_mask_uls, crown_mask_uls)
    result_infer_tls = estimator(points_tls, trunk_mask_tls, crown_mask_tls)

    print(f"ULS点云自动推断: {result_infer_uls['completeness'].sensor_type}")
    print(f"TLS点云自动推断: {result_infer_tls['completeness'].sensor_type}")

    # 测试6：批量处理（使用相同大小的点云）
    print("\n[测试6] 批量处理")
    print("-" * 40)

    # 创建相同大小的点云用于批量测试
    points_tls_batch, trunk_mask_tls_batch, crown_mask_tls_batch = create_synthetic_tree_with_completeness(
        n_points=2000, trunk_ratio=0.4, trunk_completeness=0.95, crown_completeness=0.3
    )
    points_uls_batch, trunk_mask_uls_batch, crown_mask_uls_batch = create_synthetic_tree_with_completeness(
        n_points=2000, trunk_ratio=0.4, trunk_completeness=0.3, crown_completeness=0.95
    )

    batch_points = torch.stack([points_tls_batch, points_uls_batch])
    batch_trunk_masks = torch.stack([trunk_mask_tls_batch, trunk_mask_uls_batch])
    batch_crown_masks = torch.stack([crown_mask_tls_batch, crown_mask_uls_batch])

    batch_result = estimator(batch_points, batch_trunk_masks, batch_crown_masks)

    print(f"批量输入形状: {batch_points.shape}")
    for i, comp in enumerate(batch_result['completeness']):
        print(f"  样本{i+1}: C_trunk={comp.trunk_completeness:.3f}, C_crown={comp.crown_completeness:.3f}")

    print("\n" + "=" * 60)
    print("RegionFractionEstimator 模块测试完成")
    print("=" * 60)

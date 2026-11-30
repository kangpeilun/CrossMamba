# Copyright (c) 2024, GeoMamba++ Authors.
"""
树干/树冠分离模块

基于高度归一化和几何特征将森林点云分离为树干和树冠两部分。
"""

import torch
import torch.nn as nn
import numpy as np
from typing import Dict, Tuple, Optional


class RegionPartitioner(nn.Module):
    """
    树干/树冠分离器

    基于以下原理进行分离：
    1. 高度分层：树干位于下部，树冠位于上部
    2. 密度变化：树干点密度较低且均匀，树冠点密度较高且变化大
    3. 几何特征：树干近似圆柱形，树冠近似椭球形

    对于ULS-TLS场景：
    - ULS: 树冠完整，树干稀疏
    - TLS: 树干完整，树冠稀疏
    """

    def __init__(
        self,
        height_ratio: float = 0.4,
        density_threshold: float = 0.3,
        min_points: int = 100,
        use_adaptive: bool = True,
    ):
        """
        Args:
            height_ratio: 树干/树冠分离的高度比例阈值 (默认0.4，即下部40%为树干候选区)
            density_threshold: 密度差异阈值，用于自适应分离
            min_points: 最小点数阈值
            use_adaptive: 是否使用自适应分离策略
        """
        super().__init__()
        self.height_ratio = height_ratio
        self.density_threshold = density_threshold
        self.min_points = min_points
        self.use_adaptive = use_adaptive

    def forward(
        self,
        points: torch.Tensor,
        return_stats: bool = False,
    ) -> Dict[str, torch.Tensor]:
        """
        分离树干和树冠

        Args:
            points: (B, N, 3) 或 (N, 3) 点云坐标
            return_stats: 是否返回统计信息

        Returns:
            dict containing:
                - trunk_mask: (B, N) 或 (N,) 树干点掩码
                - crown_mask: (B, N) 或 (N,) 树冠点掩码
                - trunk_ratio: 树干高度比例
                - crown_ratio: 树冠高度比例
                - (可选) stats: 统计信息
        """
        # 处理输入维度
        squeeze_batch = False
        if points.dim() == 2:
            points = points.unsqueeze(0)
            squeeze_batch = True

        B, N, _ = points.shape
        device = points.device

        # 初始化输出
        trunk_masks = []
        crown_masks = []
        trunk_ratios = []
        crown_ratios = []
        stats_list = []

        for b in range(B):
            pts = points[b]  # (N, 3)

            # 1. 高度归一化
            z_min = pts[:, 2].min()
            z_max = pts[:, 2].max()
            z_range = z_max - z_min + 1e-6

            normalized_z = (pts[:, 2] - z_min) / z_range

            # 2. 基础高度分离
            if self.use_adaptive:
                # 自适应分离：基于密度变化检测树干-树冠边界
                split_height = self._find_split_height(pts, normalized_z)
            else:
                split_height = self.height_ratio

            # 3. 生成掩码
            trunk_mask = normalized_z < split_height
            crown_mask = normalized_z >= split_height

            # 4. 后处理：移除过小的区域
            if trunk_mask.sum() < self.min_points:
                # 如果树干点太少，使用默认比例
                trunk_mask = normalized_z < self.height_ratio
                crown_mask = normalized_z >= self.height_ratio

            trunk_masks.append(trunk_mask)
            crown_masks.append(crown_mask)
            trunk_ratios.append(split_height)
            crown_ratios.append(1.0 - split_height)

            if return_stats:
                stats = self._compute_stats(pts, trunk_mask, crown_mask, normalized_z)
                stats_list.append(stats)

        # 组装输出
        result = {
            'trunk_mask': torch.stack(trunk_masks) if not squeeze_batch else trunk_masks[0],
            'crown_mask': torch.stack(crown_masks) if not squeeze_batch else crown_masks[0],
            'trunk_ratio': torch.tensor(trunk_ratios, device=device),
            'crown_ratio': torch.tensor(crown_ratios, device=device),
        }

        if return_stats:
            result['stats'] = stats_list if not squeeze_batch else stats_list[0]

        return result

    def _find_split_height(
        self,
        points: torch.Tensor,
        normalized_z: torch.Tensor,
    ) -> float:
        """
        自适应查找树干-树冠分离高度

        基于密度变化检测边界：树干到树冠的过渡区域通常密度变化较大
        """
        n_bins = 20
        bin_edges = torch.linspace(0, 1, n_bins + 1, device=points.device)

        # 计算每个高度层的点密度
        densities = []
        for i in range(n_bins):
            mask = (normalized_z >= bin_edges[i]) & (normalized_z < bin_edges[i + 1])
            densities.append(mask.float().sum())

        densities = torch.tensor(densities, device=points.device)

        # 平滑密度曲线
        densities_smooth = torch.conv1d(
            densities.unsqueeze(0).unsqueeze(0),
            torch.ones(1, 1, 3, device=points.device) / 3,
            padding=1
        ).squeeze()

        # 计算密度变化率
        density_change = torch.abs(densities_smooth[1:] - densities_smooth[:-1])

        # 找到最大变化位置（树干-树冠边界候选）
        max_change_idx = torch.argmax(density_change).item()

        # 限制在合理范围内
        split_height = (max_change_idx + 1) / n_bins
        split_height = max(0.2, min(0.6, split_height))

        return split_height

    def _compute_stats(
        self,
        points: torch.Tensor,
        trunk_mask: torch.Tensor,
        crown_mask: torch.Tensor,
        normalized_z: torch.Tensor,
    ) -> Dict[str, float]:
        """计算分离统计信息"""
        trunk_pts = points[trunk_mask]
        crown_pts = points[crown_mask]

        stats = {
            'n_trunk': trunk_mask.sum().item(),
            'n_crown': crown_mask.sum().item(),
            'trunk_height_range': (
                normalized_z[trunk_mask].max().item() - normalized_z[trunk_mask].min().item()
            ) if trunk_mask.sum() > 0 else 0.0,
            'crown_height_range': (
                normalized_z[crown_mask].max().item() - normalized_z[crown_mask].min().item()
            ) if crown_mask.sum() > 0 else 0.0,
        }

        # 计算水平分布特征
        if trunk_mask.sum() > 10:
            trunk_xy = trunk_pts[:, :2]
            stats['trunk_xy_std'] = trunk_xy.std().item()
            stats['trunk_xy_range'] = (trunk_xy.max(dim=0)[0] - trunk_xy.min(dim=0)[0]).mean().item()
        else:
            stats['trunk_xy_std'] = 0.0
            stats['trunk_xy_range'] = 0.0

        if crown_mask.sum() > 10:
            crown_xy = crown_pts[:, :2]
            stats['crown_xy_std'] = crown_xy.std().item()
            stats['crown_xy_range'] = (crown_xy.max(dim=0)[0] - crown_xy.min(dim=0)[0]).mean().item()
        else:
            stats['crown_xy_std'] = 0.0
            stats['crown_xy_range'] = 0.0

        return stats

    def separate_with_ground(
        self,
        points: torch.Tensor,
        ground_mask: Optional[torch.Tensor] = None,
        ground_height_threshold: float = 0.5,
    ) -> Dict[str, torch.Tensor]:
        """
        带地面分离的树干/树冠分离

        Args:
            points: (N, 3) 点云坐标
            ground_mask: (N,) 地面点掩码（如果已知）
            ground_height_threshold: 地面高度阈值（米）

        Returns:
            dict containing:
                - ground_mask: 地面点掩码
                - trunk_mask: 树干点掩码
                - crown_mask: 树冠点掩码
        """
        if ground_mask is None:
            # 简单的地面检测：最低高度层
            z_min = points[:, 2].min()
            ground_mask = points[:, 2] < (z_min + ground_height_threshold)

        # 排除地面点后进行树干/树冠分离
        non_ground_mask = ~ground_mask
        non_ground_points = points[non_ground_mask]

        result = self.forward(non_ground_points)

        # 映射回原始索引
        full_trunk_mask = torch.zeros(len(points), dtype=torch.bool, device=points.device)
        full_crown_mask = torch.zeros(len(points), dtype=torch.bool, device=points.device)

        non_ground_indices = torch.where(non_ground_mask)[0]
        full_trunk_mask[non_ground_indices[result['trunk_mask']]] = True
        full_crown_mask[non_ground_indices[result['crown_mask']]] = True

        return {
            'ground_mask': ground_mask,
            'trunk_mask': full_trunk_mask,
            'crown_mask': full_crown_mask,
        }


if __name__ == '__main__':
    """测试树干/树冠分离模块"""
    print("=" * 60)
    print("测试 RegionPartitioner 模块")
    print("=" * 60)

    # 设置随机种子
    torch.manual_seed(42)

    # 创建模拟树木点云
    def create_synthetic_tree(n_points=2000, trunk_ratio=0.4, noise=0.05):
        """创建模拟树木点云"""
        n_trunk = int(n_points * trunk_ratio)
        n_crown = n_points - n_trunk

        # 树干：圆柱形，下部
        theta = torch.rand(n_trunk) * 2 * 3.14159
        r = 0.2 + torch.rand(n_trunk) * 0.1  # 半径约0.2-0.3米
        z_trunk = torch.rand(n_trunk) * 4  # 高度0-4米

        trunk_x = r * torch.cos(theta) + torch.randn(n_trunk) * noise
        trunk_y = r * torch.sin(theta) + torch.randn(n_trunk) * noise
        trunk_z = z_trunk + torch.randn(n_trunk) * noise

        # 树冠：椭球形，上部
        phi = torch.rand(n_crown) * 3.14159
        theta_c = torch.rand(n_crown) * 2 * 3.14159
        r_crown = 2.0 + torch.rand(n_crown) * 0.5  # 半径约2-2.5米

        crown_x = r_crown * torch.sin(phi) * torch.cos(theta_c) + torch.randn(n_crown) * noise
        crown_y = r_crown * torch.sin(phi) * torch.sin(theta_c) + torch.randn(n_crown) * noise
        crown_z = 4 + r_crown * torch.cos(phi) + torch.randn(n_crown) * noise

        # 合并
        trunk_pts = torch.stack([trunk_x, trunk_y, trunk_z], dim=1)
        crown_pts = torch.stack([crown_x, crown_y, crown_z], dim=1)
        points = torch.cat([trunk_pts, crown_pts], dim=0)

        # 真实标签
        true_trunk_mask = torch.zeros(n_points, dtype=torch.bool)
        true_trunk_mask[:n_trunk] = True

        return points, true_trunk_mask

    # 测试1：单一点云分离
    print("\n[测试1] 单一点云分离")
    print("-" * 40)
    points, true_mask = create_synthetic_tree(n_points=2000, trunk_ratio=0.4)

    separator = RegionPartitioner(height_ratio=0.4, use_adaptive=True)
    result = separator(points, return_stats=True)

    print(f"输入点云形状: {points.shape}")
    print(f"树干点数: {result['trunk_mask'].sum().item()}")
    print(f"树冠点数: {result['crown_mask'].sum().item()}")
    print(f"树干高度比例: {result['trunk_ratio'].item():.3f}")
    print(f"树冠高度比例: {result['crown_ratio'].item():.3f}")

    if 'stats' in result:
        stats = result['stats']
        print(f"\n统计信息:")
        print(f"  树干点数: {stats['n_trunk']}")
        print(f"  树冠点数: {stats['n_crown']}")
        print(f"  树干高度范围: {stats['trunk_height_range']:.3f}")
        print(f"  树冠高度范围: {stats['crown_height_range']:.3f}")

    # 计算分离准确率
    pred_trunk = result['trunk_mask']
    accuracy = (pred_trunk == true_mask).float().mean().item()
    print(f"\n分离准确率: {accuracy * 100:.2f}%")

    # 测试2：批量点云分离（使用相同大小）
    print("\n[测试2] 批量点云分离")
    print("-" * 40)
    batch_points = torch.stack([
        create_synthetic_tree(n_points=2000, trunk_ratio=0.35)[0],
        create_synthetic_tree(n_points=2000, trunk_ratio=0.45)[0],
    ])

    result_batch = separator(batch_points, return_stats=True)
    print(f"批量输入形状: {batch_points.shape}")
    print(f"输出树干掩码形状: {result_batch['trunk_mask'].shape}")
    print(f"场景1 - 树干: {result_batch['trunk_mask'][0].sum().item()}, 树冠: {result_batch['crown_mask'][0].sum().item()}")
    print(f"场景2 - 树干: {result_batch['trunk_mask'][1].sum().item()}, 树冠: {result_batch['crown_mask'][1].sum().item()}")

    # 测试3：带地面分离
    print("\n[测试3] 带地面分离")
    print("-" * 40)
    points_with_ground, _ = create_synthetic_tree(n_points=2500, trunk_ratio=0.35)

    # 添加地面点
    n_ground = 200
    ground_x = torch.rand(n_ground) * 6 - 3
    ground_y = torch.rand(n_ground) * 6 - 3
    ground_z = torch.rand(n_ground) * 0.3 - 0.3
    ground_pts = torch.stack([ground_x, ground_y, ground_z], dim=1)
    points_with_ground = torch.cat([points_with_ground, ground_pts], dim=0)

    result_ground = separator.separate_with_ground(points_with_ground, ground_height_threshold=0.5)
    print(f"带地面输入点数: {len(points_with_ground)}")
    print(f"地面点数: {result_ground['ground_mask'].sum().item()}")
    print(f"树干点数: {result_ground['trunk_mask'].sum().item()}")
    print(f"树冠点数: {result_ground['crown_mask'].sum().item()}")

    # 测试4：自适应分离 vs 固定比例分离
    print("\n[测试4] 自适应分离 vs 固定比例分离")
    print("-" * 40)

    separator_adaptive = RegionPartitioner(use_adaptive=True)
    separator_fixed = RegionPartitioner(use_adaptive=False, height_ratio=0.4)

    test_points, true_mask = create_synthetic_tree(n_points=2000, trunk_ratio=0.45)

    result_adaptive = separator_adaptive(test_points)
    result_fixed = separator_fixed(test_points)

    acc_adaptive = (result_adaptive['trunk_mask'] == true_mask).float().mean().item()
    acc_fixed = (result_fixed['trunk_mask'] == true_mask).float().mean().item()

    print(f"自适应分离准确率: {acc_adaptive * 100:.2f}%")
    print(f"固定比例分离准确率: {acc_fixed * 100:.2f}%")

    print("\n" + "=" * 60)
    print("RegionPartitioner 模块测试完成")
    print("=" * 60)

# Copyright (c) 2024, GeoMamba++ Authors.
"""
完整性感知预处理主模块

整合树干/树冠分离、完整性估计、非对称性量化，
提供统一的预处理接口。
"""

import torch
import torch.nn as nn
import numpy as np
from typing import Dict, Tuple, Optional, Literal, Union
from dataclasses import dataclass

from .region_partition import RegionPartitioner
from .fraction_estimator import RegionFractionEstimator, RegionFractionResult
from .asymmetry_quantifier import AsymmetryQuantifier, AsymmetryInfo


@dataclass
class DensityEncodingResult:
    """预处理结果"""
    # 归一化后的点云
    ref_points_normalized: torch.Tensor
    src_points_normalized: torch.Tensor

    # 树干/树冠掩码
    ref_masks: Dict[str, torch.Tensor]
    src_masks: Dict[str, torch.Tensor]

    # 完整性信息
    completeness: Dict[str, Dict[str, float]]

    # 非对称性信息
    asymmetry: AsymmetryInfo

    # 融合权重
    fusion_weights: Dict[str, Dict[str, float]]

    # 自适应参数
    adaptive_params: Dict[str, float]

    # 元信息
    ref_sensor_type: str
    src_sensor_type: str


class DensityAwarePipeline(nn.Module):
    """
    完整性感知预处理模块

    完整的处理流程：
    1. 地面点提取（可选）
    2. 高度归一化
    3. 树干/树冠分离
    4. 完整性估计
    5. 非对称性量化
    6. 融合权重计算

    支持两种场景：
    - ULS-TLS: ULS树冠完整，TLS树干完整
    - Photo-ULS: 摄影测量树冠完整但树干稀疏，ULS两者都较完整
    """

    def __init__(
        self,
        # 树干/树冠分离参数
        height_ratio: float = 0.4,
        use_adaptive_separation: bool = True,

        # 完整性估计参数
        reference_density: float = 100.0,
        use_sensor_prior: bool = True,

        # 非对称性量化参数
        dominance_threshold: float = 0.15,
        trunk_weight: float = 0.5,

        # 地面处理参数
        extract_ground: bool = True,
        ground_height_threshold: float = 0.5,

        # 归一化参数
        normalize_height: bool = True,
        normalize_xy: bool = False,
    ):
        """
        Args:
            height_ratio: 树干/树冠分离高度比例
            use_adaptive_separation: 是否使用自适应分离
            reference_density: 参考点密度
            use_sensor_prior: 是否使用传感器先验
            dominance_threshold: 主导源判定阈值
            trunk_weight: 树干权重
            extract_ground: 是否提取地面点
            ground_height_threshold: 地面高度阈值
            normalize_height: 是否归一化高度
            normalize_xy: 是否归一化XY坐标
        """
        super().__init__()

        # 子模块
        self.separator = RegionPartitioner(
            height_ratio=height_ratio,
            use_adaptive=use_adaptive_separation,
        )
        self.completeness_estimator = RegionFractionEstimator(
            reference_density=reference_density,
            use_sensor_prior=use_sensor_prior,
        )
        self.asymmetry_quantifier = AsymmetryQuantifier(
            dominance_threshold=dominance_threshold,
            trunk_weight=trunk_weight,
        )

        # 参数
        self.extract_ground = extract_ground
        self.ground_height_threshold = ground_height_threshold
        self.normalize_height = normalize_height
        self.normalize_xy = normalize_xy

    def forward(
        self,
        ref_points: torch.Tensor,
        src_points: torch.Tensor,
        ref_sensor_type: Optional[Literal['ULS', 'TLS', 'Photo']] = None,
        src_sensor_type: Optional[Literal['ULS', 'TLS', 'Photo']] = None,
        return_intermediate: bool = False,
    ) -> Union[DensityEncodingResult, Tuple[DensityEncodingResult, Dict]]:
        """
        完整性感知预处理

        Args:
            ref_points: (N, 3) 参考点云
            src_points: (M, 3) 源点云
            ref_sensor_type: 参考点云传感器类型
            src_sensor_type: 源点云传感器类型
            return_intermediate: 是否返回中间结果

        Returns:
            DensityEncodingResult: 预处理结果
        """
        device = ref_points.device

        # 1. 地面点提取（可选）
        if self.extract_ground:
            ref_ground_mask = self._extract_ground(ref_points)
            src_ground_mask = self._extract_ground(src_points)
            ref_non_ground = ref_points[~ref_ground_mask]
            src_non_ground = src_points[~src_ground_mask]
        else:
            ref_non_ground = ref_points
            src_non_ground = src_points
            ref_ground_mask = torch.zeros(len(ref_points), dtype=torch.bool, device=device)
            src_ground_mask = torch.zeros(len(src_points), dtype=torch.bool, device=device)

        # 2. 高度归一化
        ref_normalized, ref_transform = self._normalize_points(ref_non_ground)
        src_normalized, src_transform = self._normalize_points(src_non_ground)

        # 3. 树干/树冠分离
        ref_separation = self.separator(ref_normalized)
        src_separation = self.separator(src_normalized)

        # 4. 完整性估计
        completeness_result = self.completeness_estimator.estimate_pair_completeness(
            ref_normalized, src_normalized,
            ref_separation['trunk_mask'], ref_separation['crown_mask'],
            src_separation['trunk_mask'], src_separation['crown_mask'],
            ref_sensor_type, src_sensor_type,
        )

        # 5. 非对称性量化
        asymmetry_info = self.asymmetry_quantifier(
            completeness_result['ref'],
            completeness_result['src'],
        )

        # 6. 融合权重计算
        fusion_weights = self.asymmetry_quantifier.compute_fusion_weights(
            asymmetry_info,
            completeness_result['ref'],
            completeness_result['src'],
        )

        # 7. 自适应参数
        adaptive_params = self.asymmetry_quantifier.get_adaptive_parameters(asymmetry_info)

        # 组装结果
        result = DensityEncodingResult(
            ref_points_normalized=ref_normalized,
            src_points_normalized=src_normalized,
            ref_masks={
                'trunk': ref_separation['trunk_mask'],
                'crown': ref_separation['crown_mask'],
                'ground': ref_ground_mask,
            },
            src_masks={
                'trunk': src_separation['trunk_mask'],
                'crown': src_separation['crown_mask'],
                'ground': src_ground_mask,
            },
            completeness=completeness_result,
            asymmetry=asymmetry_info,
            fusion_weights=fusion_weights,
            adaptive_params=adaptive_params,
            ref_sensor_type=completeness_result['ref'].get('sensor_type', 'Unknown'),
            src_sensor_type=completeness_result['src'].get('sensor_type', 'Unknown'),
        )

        if return_intermediate:
            intermediate = {
                'ref_transform': ref_transform,
                'src_transform': src_transform,
                'ref_separation_stats': ref_separation.get('stats'),
                'src_separation_stats': src_separation.get('stats'),
            }
            return result, intermediate

        return result

    def _extract_ground(self, points: torch.Tensor) -> torch.Tensor:
        """提取地面点"""
        z_min = points[:, 2].min()
        ground_mask = points[:, 2] < (z_min + self.ground_height_threshold)
        return ground_mask

    def _normalize_points(
        self,
        points: torch.Tensor,
    ) -> Tuple[torch.Tensor, Dict[str, float]]:
        """
        点云归一化

        Returns:
            normalized_points: 归一化后的点云
            transform: 归一化变换参数
        """
        # 计算统计量
        center = points.mean(dim=0)
        scale = points.std() + 1e-6

        # 归一化
        normalized = points - center

        if self.normalize_height:
            # 高度归一化到[0, 1]
            z_min = normalized[:, 2].min()
            z_max = normalized[:, 2].max()
            z_range = z_max - z_min + 1e-6
            normalized[:, 2] = (normalized[:, 2] - z_min) / z_range

        if self.normalize_xy:
            # XY归一化
            xy_center = normalized[:, :2].mean(dim=0)
            xy_scale = normalized[:, :2].std() + 1e-6
            normalized[:, :2] = (normalized[:, :2] - xy_center) / xy_scale

        transform = {
            'center': center.cpu().numpy(),
            'scale': scale.item(),
        }

        return normalized, transform

    def preprocess_batch(
        self,
        batch: Dict[str, torch.Tensor],
        ref_sensor_type: Optional[str] = None,
        src_sensor_type: Optional[str] = None,
    ) -> Dict[str, torch.Tensor]:
        """
        批量预处理（用于数据加载器）

        Args:
            batch: 包含 'ref_points', 'src_points' 的批次数据
            ref_sensor_type: 参考点云传感器类型
            src_sensor_type: 源点云传感器类型

        Returns:
            增强后的批次数据
        """
        ref_points = batch['ref_points']
        src_points = batch['src_points']

        result = self.forward(
            ref_points, src_points,
            ref_sensor_type, src_sensor_type,
        )

        # 更新批次数据
        batch = batch.copy()
        batch.update({
            'ref_points_normalized': result.ref_points_normalized,
            'src_points_normalized': result.src_points_normalized,
            'ref_trunk_mask': result.ref_masks['trunk'],
            'ref_crown_mask': result.ref_masks['crown'],
            'src_trunk_mask': result.src_masks['trunk'],
            'src_crown_mask': result.src_masks['crown'],
            'completeness': result.completeness,
            'asymmetry': result.asymmetry,
            'fusion_weights': result.fusion_weights,
            'adaptive_params': result.adaptive_params,
        })

        return batch


def create_density_pipeline(
    scenario: Literal['ULS-TLS', 'Photo-ULS'],
) -> DensityAwarePipeline:
    """
    为特定场景创建预处理模块

    Args:
        scenario: 场景类型
            - 'ULS-TLS': ULS和TLS配准
            - 'Photo-ULS': 摄影测量和ULS配准

    Returns:
        配置好的预处理模块
    """
    if scenario == 'ULS-TLS':
        # ULS-TLS场景：
        # - ULS: 树冠完整，树干稀疏
        # - TLS: 树干完整，树冠稀疏
        return DensityAwarePipeline(
            height_ratio=0.4,
            use_adaptive_separation=True,
            use_sensor_prior=True,
            dominance_threshold=0.15,
            trunk_weight=0.5,  # 树干和树冠同等重要
            extract_ground=True,
            ground_height_threshold=0.5,
        )
    elif scenario == 'Photo-ULS':
        # Photo-ULS场景：
        # - Photo: 树冠完整，树干非常稀疏（trunk_ratio均值16%，标准差16%）
        # - ULS: 树冠和树干都较完整（trunk_ratio均值26%，标准差9%）
        return DensityAwarePipeline(
            height_ratio=0.30,  # Photo树干占比低，用更低阈值避免树冠点混入
            use_adaptive_separation=False,  # 自适应分离对Photo稀疏树干不可靠
            use_sensor_prior=True,
            dominance_threshold=0.10,  # 降低阈值，更敏感地检测Photo vs ULS差异
            trunk_weight=0.5,  # 树干和树冠同等重要
            extract_ground=True,
            ground_height_threshold=0.5,
        )
    else:
        raise ValueError(f"Unknown scenario: {scenario}")


if __name__ == '__main__':
    """测试完整性感知预处理模块"""
    print("=" * 60)
    print("测试 DensityAwarePipeline 模块")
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
        """创建带有指定完整性的模拟树木点云"""
        n_trunk = int(n_points * trunk_ratio * trunk_completeness)
        n_crown = int((n_points - int(n_points * trunk_ratio)) * crown_completeness)

        # 树干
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

        # 树冠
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

        # 添加地面点
        n_ground = 100
        ground_x = torch.rand(n_ground) * 6 - 3
        ground_y = torch.rand(n_ground) * 6 - 3
        ground_z = torch.rand(n_ground) * 0.3 - 0.5
        ground_pts = torch.stack([ground_x, ground_y, ground_z], dim=1)
        points = torch.cat([points, ground_pts], dim=0)

        return points

    # 测试1：ULS-TLS场景预处理
    print("\n[测试1] ULS-TLS场景预处理")
    print("-" * 40)

    preprocessor = create_density_pipeline('ULS-TLS')

    # 创建TLS点云（树干完整，树冠稀疏）
    tls_points = create_synthetic_tree_with_completeness(
        n_points=2000, trunk_ratio=0.4, trunk_completeness=0.95, crown_completeness=0.3
    )

    # 创建ULS点云（树冠完整，树干稀疏）
    uls_points = create_synthetic_tree_with_completeness(
        n_points=2000, trunk_ratio=0.4, trunk_completeness=0.3, crown_completeness=0.95
    )

    result = preprocessor(
        tls_points, uls_points,
        ref_sensor_type='TLS',
        src_sensor_type='ULS'
    )

    print(f"输入点云:")
    print(f"  TLS点数: {len(tls_points)}")
    print(f"  ULS点数: {len(uls_points)}")

    print(f"\n归一化后点云:")
    print(f"  TLS: {result.ref_points_normalized.shape}")
    print(f"  ULS: {result.src_points_normalized.shape}")

    print(f"\n掩码信息:")
    print(f"  TLS - 树干: {result.ref_masks['trunk'].sum().item()}, 树冠: {result.ref_masks['crown'].sum().item()}, 地面: {result.ref_masks['ground'].sum().item()}")
    print(f"  ULS - 树干: {result.src_masks['trunk'].sum().item()}, 树冠: {result.src_masks['crown'].sum().item()}, 地面: {result.src_masks['ground'].sum().item()}")

    print(f"\n完整性信息:")
    print(f"  TLS (ref): C_trunk={result.completeness['ref']['C_trunk']:.3f}, C_crown={result.completeness['ref']['C_crown']:.3f}")
    print(f"  ULS (src): C_trunk={result.completeness['src']['C_trunk']:.3f}, C_crown={result.completeness['src']['C_crown']:.3f}")

    print(f"\n非对称性信息:")
    print(f"  AI_trunk: {result.asymmetry.AI_trunk:.3f}")
    print(f"  AI_crown: {result.asymmetry.AI_crown:.3f}")
    print(f"  AI_overall: {result.asymmetry.AI_overall:.3f}")
    print(f"  trunk_dominance: {result.asymmetry.trunk_dominance}")
    print(f"  crown_dominance: {result.asymmetry.crown_dominance}")

    print(f"\n融合权重:")
    print(f"  树干: ref={result.fusion_weights['trunk']['ref_weight']:.3f}, src={result.fusion_weights['trunk']['src_weight']:.3f}")
    print(f"  树冠: ref={result.fusion_weights['crown']['ref_weight']:.3f}, src={result.fusion_weights['crown']['src_weight']:.3f}")

    print(f"\n自适应参数:")
    print(f"  local_focus_weight: {result.adaptive_params['local_focus_weight']:.3f}")
    print(f"  global_focus_weight: {result.adaptive_params['global_focus_weight']:.3f}")
    print(f"  verification_strictness: {result.adaptive_params['verification_strictness']:.3f}")

    # 测试2：Photo-ULS场景预处理
    print("\n[测试2] Photo-ULS场景预处理")
    print("-" * 40)

    preprocessor_photo = create_density_pipeline('Photo-ULS')

    # 创建Photo点云（树冠完整，树干非常稀疏）
    photo_points = create_synthetic_tree_with_completeness(
        n_points=2000, trunk_ratio=0.4, trunk_completeness=0.1, crown_completeness=0.95
    )

    # 创建ULS点云（两者都较完整）
    uls_full_points = create_synthetic_tree_with_completeness(
        n_points=2000, trunk_ratio=0.4, trunk_completeness=0.8, crown_completeness=0.85
    )

    result_photo = preprocessor_photo(
        photo_points, uls_full_points,
        ref_sensor_type='Photo',
        src_sensor_type='ULS'
    )

    print(f"完整性信息:")
    print(f"  Photo (ref): C_trunk={result_photo.completeness['ref']['C_trunk']:.3f}, C_crown={result_photo.completeness['ref']['C_crown']:.3f}")
    print(f"  ULS (src): C_trunk={result_photo.completeness['src']['C_trunk']:.3f}, C_crown={result_photo.completeness['src']['C_crown']:.3f}")

    print(f"\n非对称性信息:")
    print(f"  AI_overall: {result_photo.asymmetry.AI_overall:.3f}")
    print(f"  overall_dominance: {result_photo.asymmetry.overall_dominance}")

    # 测试3：批量预处理
    print("\n[测试3] 批量预处理")
    print("-" * 40)

    batch = {
        'ref_points': tls_points,
        'src_points': uls_points,
    }

    batch_result = preprocessor.preprocess_batch(batch, ref_sensor_type='TLS', src_sensor_type='ULS')

    print(f"批量处理结果键: {list(batch_result.keys())}")
    print(f"  ref_points_normalized: {batch_result['ref_points_normalized'].shape}")
    print(f"  src_points_normalized: {batch_result['src_points_normalized'].shape}")
    print(f"  ref_trunk_mask: {batch_result['ref_trunk_mask'].sum().item()} 个True")
    print(f"  AI_overall: {batch_result['asymmetry'].AI_overall:.3f}")

    # 测试4：返回中间结果
    print("\n[测试4] 返回中间结果")
    print("-" * 40)

    result_with_intermediate, intermediate = preprocessor(
        tls_points, uls_points,
        ref_sensor_type='TLS',
        src_sensor_type='ULS',
        return_intermediate=True
    )

    print(f"中间结果键: {list(intermediate.keys())}")
    print(f"  ref_transform center: {intermediate['ref_transform']['center']}")
    print(f"  src_transform center: {intermediate['src_transform']['center']}")

    # 测试5：不同场景对比
    print("\n[测试5] 不同场景配置对比")
    print("-" * 40)

    print(f"ULS-TLS场景配置:")
    print(f"  height_ratio: 0.4")
    print(f"  dominance_threshold: 0.15")
    print(f"  trunk_weight: 0.5")

    print(f"\nPhoto-ULS场景配置:")
    print(f"  height_ratio: 0.30")
    print(f"  dominance_threshold: 0.10")
    print(f"  trunk_weight: 0.5")

    print("\n" + "=" * 60)
    print("DensityAwarePipeline 模块测试完成")
    print("=" * 60)

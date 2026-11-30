# Copyright (c) 2024, GeoMamba++ Authors.
"""
非对称性量化模块

量化点云对之间的非对称性，用于确定主导源和自适应融合策略。

非对称性指数 (AI) 定义为：
    AI = |C_ref - C_src| / (C_ref + C_src)

AI ∈ [0, 1]：
- AI = 0: 完全对称，两个源完整性相同
- AI = 1: 完全非对称，一个源完整，另一个源缺失
"""

import torch
import torch.nn as nn
import numpy as np
from typing import Dict, Tuple, Optional, Literal
from dataclasses import dataclass


@dataclass
class AsymmetryInfo:
    """非对称性信息"""
    AI_trunk: float          # 树干非对称性指数
    AI_crown: float          # 树冠非对称性指数
    AI_overall: float        # 整体非对称性指数
    trunk_dominance: str     # 树干主导源 ('ref', 'src', 'both')
    crown_dominance: str     # 树冠主导源 ('ref', 'src', 'both')
    overall_dominance: str   # 整体主导源 ('ref', 'src', 'balanced')


class AsymmetryQuantifier(nn.Module):
    """
    非对称性量化器

    基于完整性分数计算非对称性指数，并确定主导源。

    主导源判定规则：
    - 如果 C_ref > C_src + threshold: dominance = 'ref'
    - 如果 C_src > C_ref + threshold: dominance = 'src'
    - 否则: dominance = 'both' / 'balanced'
    """

    def __init__(
        self,
        dominance_threshold: float = 0.15,
        use_weighted_ai: bool = True,
        trunk_weight: float = 0.5,
    ):
        """
        Args:
            dominance_threshold: 主导源判定阈值
            use_weighted_ai: 是否使用加权非对称性指数
            trunk_weight: 树干权重（用于计算整体AI）
        """
        super().__init__()
        self.dominance_threshold = dominance_threshold
        self.use_weighted_ai = use_weighted_ai
        self.trunk_weight = trunk_weight

    def forward(
        self,
        ref_completeness: Dict[str, float],
        src_completeness: Dict[str, float],
    ) -> AsymmetryInfo:
        """
        计算非对称性信息

        Args:
            ref_completeness: 参考点云完整性 {'C_trunk': float, 'C_crown': float}
            src_completeness: 源点云完整性 {'C_trunk': float, 'C_crown': float}

        Returns:
            AsymmetryInfo: 非对称性信息
        """
        C_trunk_ref = ref_completeness.get('C_trunk', 0.5)
        C_crown_ref = ref_completeness.get('C_crown', 0.5)
        C_trunk_src = src_completeness.get('C_trunk', 0.5)
        C_crown_src = src_completeness.get('C_crown', 0.5)

        # 计算非对称性指数
        AI_trunk = self._compute_ai(C_trunk_ref, C_trunk_src)
        AI_crown = self._compute_ai(C_crown_ref, C_crown_src)

        # 计算整体非对称性
        if self.use_weighted_ai:
            AI_overall = self.trunk_weight * AI_trunk + (1 - self.trunk_weight) * AI_crown
        else:
            # 使用平均非对称性
            AI_overall = (AI_trunk + AI_crown) / 2

        # 确定主导源
        trunk_dominance = self._determine_dominance(C_trunk_ref, C_trunk_src)
        crown_dominance = self._determine_dominance(C_crown_ref, C_crown_src)
        overall_dominance = self._determine_overall_dominance(
            C_trunk_ref, C_trunk_src, C_crown_ref, C_crown_src
        )

        return AsymmetryInfo(
            AI_trunk=AI_trunk,
            AI_crown=AI_crown,
            AI_overall=AI_overall,
            trunk_dominance=trunk_dominance,
            crown_dominance=crown_dominance,
            overall_dominance=overall_dominance,
        )

    def _compute_ai(self, C_ref: float, C_src: float) -> float:
        """
        计算非对称性指数

        AI = |C_ref - C_src| / (C_ref + C_src + ε)
        """
        eps = 1e-6
        ai = abs(C_ref - C_src) / (C_ref + C_src + eps)
        return ai

    def _determine_dominance(self, C_ref: float, C_src: float) -> str:
        """确定主导源"""
        diff = C_ref - C_src

        if diff > self.dominance_threshold:
            return 'ref'
        elif diff < -self.dominance_threshold:
            return 'src'
        else:
            return 'both'

    def _determine_overall_dominance(
        self,
        C_trunk_ref: float,
        C_trunk_src: float,
        C_crown_ref: float,
        C_crown_src: float,
    ) -> str:
        """确定整体主导源"""
        # 加权完整性
        C_ref = self.trunk_weight * C_trunk_ref + (1 - self.trunk_weight) * C_crown_ref
        C_src = self.trunk_weight * C_trunk_src + (1 - self.trunk_weight) * C_crown_src

        diff = C_ref - C_src

        if diff > self.dominance_threshold:
            return 'ref'
        elif diff < -self.dominance_threshold:
            return 'src'
        else:
            return 'balanced'

    def compute_fusion_weights(
        self,
        asymmetry_info: AsymmetryInfo,
        ref_completeness: Dict[str, float],
        src_completeness: Dict[str, float],
    ) -> Dict[str, Dict[str, float]]:
        """
        计算融合权重

        基于非对称性和完整性计算自适应融合权重。

        规则：
        - 高非对称性 + 高完整性差异 → 高完整性源主导
        - 低非对称性 → 均衡融合

        Returns:
            dict with keys 'trunk' and 'crown', each containing:
                - ref_weight: 参考点云权重
                - src_weight: 源点云权重
        """
        C_trunk_ref = ref_completeness.get('C_trunk', 0.5)
        C_crown_ref = ref_completeness.get('C_crown', 0.5)
        C_trunk_src = src_completeness.get('C_trunk', 0.5)
        C_crown_src = src_completeness.get('C_crown', 0.5)

        # 树干融合权重
        trunk_weights = self._compute_component_weights(
            C_trunk_ref, C_trunk_src, asymmetry_info.AI_trunk
        )

        # 树冠融合权重
        crown_weights = self._compute_component_weights(
            C_crown_ref, C_crown_src, asymmetry_info.AI_crown
        )

        return {
            'trunk': trunk_weights,
            'crown': crown_weights,
        }

    def _compute_component_weights(
        self,
        C_ref: float,
        C_src: float,
        AI: float,
    ) -> Dict[str, float]:
        """计算单个组件的融合权重"""
        # 基于完整性的基础权重
        total = C_ref + C_src + 1e-6
        base_ref_weight = C_ref / total
        base_src_weight = C_src / total

        # 根据非对称性调整
        # 高非对称性 → 更偏向高完整性源
        # 低非对称性 → 均衡融合
        if AI > 0.5:
            # 高非对称性：强化主导源
            adjustment = (AI - 0.5) * 0.5  # 0 到 0.25
            if base_ref_weight > base_src_weight:
                ref_weight = min(1.0, base_ref_weight + adjustment)
                src_weight = 1.0 - ref_weight
            else:
                src_weight = min(1.0, base_src_weight + adjustment)
                ref_weight = 1.0 - src_weight
        else:
            # 低非对称性：均衡融合
            ref_weight = base_ref_weight
            src_weight = base_src_weight

        return {
            'ref_weight': ref_weight,
            'src_weight': src_weight,
        }

    def get_adaptive_parameters(
        self,
        asymmetry_info: AsymmetryInfo,
    ) -> Dict[str, float]:
        """
        获取自适应参数

        基于非对称性信息计算自适应参数，用于后续模块。

        Returns:
            dict containing:
                - local_focus_weight: 局部焦点权重（树干精细结构）
                - global_focus_weight: 全局焦点权重（树冠整体结构）
                - verification_strictness: 验证严格程度
        """
        AI = asymmetry_info.AI_overall

        # 高非对称性 → 高局部权重（聚焦于完整部分）
        # 低非对称性 → 高全局权重（整体融合）
        local_focus_weight = 0.5 + 0.3 * AI
        global_focus_weight = 1.0 - local_focus_weight

        # 高非对称性 → 严格验证（差异大，需要更精确匹配）
        # 低非对称性 → 宽松验证（相似性高，容错空间大）
        verification_strictness = 0.5 + 0.4 * AI

        return {
            'local_focus_weight': local_focus_weight,
            'global_focus_weight': global_focus_weight,
            'verification_strictness': verification_strictness,
        }


def compute_asymmetry_for_pair(
    ref_completeness: Dict[str, float],
    src_completeness: Dict[str, float],
    dominance_threshold: float = 0.15,
) -> AsymmetryInfo:
    """
    便捷函数：计算点云对的非对称性信息

    Args:
        ref_completeness: 参考点云完整性
        src_completeness: 源点云完整性
        dominance_threshold: 主导源判定阈值

    Returns:
        AsymmetryInfo
    """
    quantifier = AsymmetryQuantifier(dominance_threshold=dominance_threshold)
    return quantifier(ref_completeness, src_completeness)


if __name__ == '__main__':
    """测试非对称性量化模块"""
    print("=" * 60)
    print("测试 AsymmetryQuantifier 模块")
    print("=" * 60)

    # 测试1：基本非对称性计算
    print("\n[测试1] 基本非对称性计算")
    print("-" * 40)

    quantifier = AsymmetryQuantifier(
        dominance_threshold=0.15,
        use_weighted_ai=True,
        trunk_weight=0.5
    )

    # ULS-TLS场景：TLS树干完整，ULS树冠完整
    ref_completeness = {'C_trunk': 0.9, 'C_crown': 0.3}  # TLS
    src_completeness = {'C_trunk': 0.3, 'C_crown': 0.9}  # ULS

    asymmetry_info = quantifier(ref_completeness, src_completeness)

    print(f"参考点云完整性: C_trunk={ref_completeness['C_trunk']:.2f}, C_crown={ref_completeness['C_crown']:.2f}")
    print(f"源点云完整性: C_trunk={src_completeness['C_trunk']:.2f}, C_crown={src_completeness['C_crown']:.2f}")
    print(f"\n非对称性信息:")
    print(f"  AI_trunk: {asymmetry_info.AI_trunk:.3f}")
    print(f"  AI_crown: {asymmetry_info.AI_crown:.3f}")
    print(f"  AI_overall: {asymmetry_info.AI_overall:.3f}")
    print(f"  trunk_dominance: {asymmetry_info.trunk_dominance}")
    print(f"  crown_dominance: {asymmetry_info.crown_dominance}")
    print(f"  overall_dominance: {asymmetry_info.overall_dominance}")

    # 测试2：对称场景
    print("\n[测试2] 对称场景（两个源完整性相同）")
    print("-" * 40)

    symmetric_ref = {'C_trunk': 0.8, 'C_crown': 0.8}
    symmetric_src = {'C_trunk': 0.8, 'C_crown': 0.8}

    asymmetry_symmetric = quantifier(symmetric_ref, symmetric_src)

    print(f"参考点云: C_trunk={symmetric_ref['C_trunk']:.2f}, C_crown={symmetric_ref['C_crown']:.2f}")
    print(f"源点云: C_trunk={symmetric_src['C_trunk']:.2f}, C_crown={symmetric_src['C_crown']:.2f}")
    print(f"\n非对称性信息:")
    print(f"  AI_trunk: {asymmetry_symmetric.AI_trunk:.3f}")
    print(f"  AI_crown: {asymmetry_symmetric.AI_crown:.3f}")
    print(f"  AI_overall: {asymmetry_symmetric.AI_overall:.3f}")
    print(f"  overall_dominance: {asymmetry_symmetric.overall_dominance}")

    # 测试3：极端非对称场景
    print("\n[测试3] 极端非对称场景（一个源完全缺失）")
    print("-" * 40)

    extreme_ref = {'C_trunk': 1.0, 'C_crown': 0.0}  # 只有树干
    extreme_src = {'C_trunk': 0.0, 'C_crown': 1.0}  # 只有树冠

    asymmetry_extreme = quantifier(extreme_ref, extreme_src)

    print(f"参考点云: C_trunk={extreme_ref['C_trunk']:.2f}, C_crown={extreme_ref['C_crown']:.2f}")
    print(f"源点云: C_trunk={extreme_src['C_trunk']:.2f}, C_crown={extreme_src['C_crown']:.2f}")
    print(f"\n非对称性信息:")
    print(f"  AI_trunk: {asymmetry_extreme.AI_trunk:.3f}")
    print(f"  AI_crown: {asymmetry_extreme.AI_crown:.3f}")
    print(f"  AI_overall: {asymmetry_extreme.AI_overall:.3f}")
    print(f"  trunk_dominance: {asymmetry_extreme.trunk_dominance}")
    print(f"  crown_dominance: {asymmetry_extreme.crown_dominance}")

    # 测试4：融合权重计算
    print("\n[测试4] 融合权重计算")
    print("-" * 40)

    fusion_weights = quantifier.compute_fusion_weights(
        asymmetry_info, ref_completeness, src_completeness
    )

    print(f"树干融合权重:")
    print(f"  ref_weight: {fusion_weights['trunk']['ref_weight']:.3f}")
    print(f"  src_weight: {fusion_weights['trunk']['src_weight']:.3f}")

    print(f"\n树冠融合权重:")
    print(f"  ref_weight: {fusion_weights['crown']['ref_weight']:.3f}")
    print(f"  src_weight: {fusion_weights['crown']['src_weight']:.3f}")

    # 测试5：自适应参数计算
    print("\n[测试5] 自适应参数计算")
    print("-" * 40)

    adaptive_params = quantifier.get_adaptive_parameters(asymmetry_info)

    print(f"自适应参数:")
    print(f"  local_focus_weight: {adaptive_params['local_focus_weight']:.3f}")
    print(f"  global_focus_weight: {adaptive_params['global_focus_weight']:.3f}")
    print(f"  verification_strictness: {adaptive_params['verification_strictness']:.3f}")

    # 测试6：不同非对称性程度对比
    print("\n[测试6] 不同非对称性程度对比")
    print("-" * 40)

    scenarios = [
        ("低非对称", {'C_trunk': 0.6, 'C_crown': 0.5}, {'C_trunk': 0.5, 'C_crown': 0.6}),
        ("中非对称", {'C_trunk': 0.7, 'C_crown': 0.4}, {'C_trunk': 0.4, 'C_crown': 0.7}),
        ("高非对称", {'C_trunk': 0.9, 'C_crown': 0.2}, {'C_trunk': 0.2, 'C_crown': 0.9}),
    ]

    for name, ref_comp, src_comp in scenarios:
        ai_info = quantifier(ref_comp, src_comp)
        params = quantifier.get_adaptive_parameters(ai_info)
        print(f"{name}: AI={ai_info.AI_overall:.3f}, local={params['local_focus_weight']:.3f}, strict={params['verification_strictness']:.3f}")

    # 测试7：便捷函数
    print("\n[测试7] 便捷函数 compute_asymmetry_for_pair")
    print("-" * 40)

    ai_info_quick = compute_asymmetry_for_pair(ref_completeness, src_completeness)
    print(f"AI_trunk: {ai_info_quick.AI_trunk:.3f}")
    print(f"AI_crown: {ai_info_quick.AI_crown:.3f}")
    print(f"AI_overall: {ai_info_quick.AI_overall:.3f}")

    print("\n" + "=" * 60)
    print("AsymmetryQuantifier 模块测试完成")
    print("=" * 60)

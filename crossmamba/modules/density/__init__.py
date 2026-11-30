# Copyright (c) 2024, GeoMamba++ Authors.
"""Density-aware feature encoding (Sec. 3.2 of the paper).

Modules:
- RegionPartitioner: normalized-height partition into lower/upper regions
- RegionFractionEstimator: regional point fractions C_lower / C_upper
- AsymmetryQuantifier: asymmetry between the two inputs (auxiliary)
- DensityAwarePipeline: end-to-end encoding pipeline
- DensityAwareGate: converts the descriptor d into shared channel weights
"""

from .region_partition import RegionPartitioner
from .fraction_estimator import RegionFractionEstimator
from .asymmetry_quantifier import AsymmetryQuantifier
from .pipeline import DensityAwarePipeline, create_density_pipeline
from .gate import DensityAwareGate

__all__ = [
    'RegionPartitioner',
    'RegionFractionEstimator',
    'AsymmetryQuantifier',
    'DensityAwarePipeline',
    'create_density_pipeline',
    'DensityAwareGate',
]

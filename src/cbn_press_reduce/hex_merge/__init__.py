"""Deterministic six-anvil fixed-point shard merger ensuring 5-way numeric equivalence."""

from cbn_press_reduce.hex_merge.contracts import (
    FEATURE_DIM,
    TICK_SCALE,
    AxisReductionSummary,
    GradientShard,
    MergedGradientResult,
)
from cbn_press_reduce.hex_merge.service import HexMergeService

__all__ = [
    "FEATURE_DIM",
    "TICK_SCALE",
    "AxisReductionSummary",
    "GradientShard",
    "MergedGradientResult",
    "HexMergeService",
]

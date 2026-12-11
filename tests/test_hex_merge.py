"""Unit tests for deterministic fixed-point six-anvil gradient shard merging."""

from __future__ import annotations

import random
import unittest

from cbn_press_reduce.anvil_ingest import ANVIL_AXES
from cbn_press_reduce.cell_calibrate import CalibratedSample
from cbn_press_reduce.hex_merge import GradientShard, HexMergeService


def _make_calibrated(count: int, seed: int = 42) -> list[CalibratedSample]:
    rng = random.Random(seed)
    items: list[CalibratedSample] = []
    for i in range(count):
        axis = ANVIL_AXES[i % len(ANVIL_AXES)]
        feats = tuple(round(rng.uniform(-1.8, 1.8), 6) for _ in range(5))
        items.append(
            CalibratedSample(
                sample_key=f"CBN-P01|{1700000000 + i:012d}|{axis}|{i:06d}",
                press_id="CBN-P01",
                anvil_axis=axis,
                cycle_ts=1700000000 + i,
                oil_pressure_mpa=78.0 + feats[0] * 10.0,
                features=(feats[0], feats[1], feats[2], feats[3], feats[4]),
                target_cell_gpa=round(5.1 + 0.3 * feats[0] + 0.15 * feats[2], 6),
                effective_weight=round(rng.uniform(0.4, 1.0), 4),
                is_blank_slot=False,
                recipe_id="cbn-std-6x",
                recipe_version=1,
            )
        )
    return items


class TestHexMerge(unittest.TestCase):
    """Verify exact numeric equivalence across batch sizes, permutations, axes, and blanks."""

    def setUp(self) -> None:
        self.svc = HexMergeService()
        self.weights = (0.42, 0.18, 0.25, -0.14, 0.09)
        self.bias = 5.20

    def test_single_micro_full_batch_size_invariance(self) -> None:
        samples = _make_calibrated(48, seed=101)
        res_single = self.svc.reduce_samples(samples, self.weights, self.bias, micro_batch_size=1)
        res_micro = self.svc.reduce_samples(samples, self.weights, self.bias, micro_batch_size=7)
        res_full = self.svc.reduce_samples(samples, self.weights, self.bias, micro_batch_size=None)

        self.assertEqual(res_single.max_abs_diff(res_full), 0.0)
        self.assertEqual(res_micro.max_abs_diff(res_full), 0.0)
        self.assertEqual(res_single.combined_shard.grad_ticks, res_full.combined_shard.grad_ticks)

    def test_order_invariance_across_random_permutations(self) -> None:
        samples = _make_calibrated(60, seed=202)
        ref = self.svc.reduce_samples(samples, self.weights, self.bias, micro_batch_size=None)
        rng = random.Random(999)
        for _ in range(5):
            perm = list(samples)
            rng.shuffle(perm)
            res = self.svc.reduce_samples(perm, self.weights, self.bias, micro_batch_size=5)
            self.assertEqual(res.max_abs_diff(ref), 0.0)

    def test_axis_sharded_merge_matches_full_reduction(self) -> None:
        samples = _make_calibrated(36, seed=303)
        ref = self.svc.reduce_samples(samples, self.weights, self.bias, micro_batch_size=None)
        shards = []
        for axis in ANVIL_AXES:
            axis_rows = [s for s in samples if s.anvil_axis == axis]
            shards.append(self.svc.compute_batch_shard(axis_rows, self.weights, self.bias, shard_id=axis))
        merged_axis = self.svc.finalize_shard(self.svc.merge_shards(reversed(shards)))
        self.assertEqual(merged_axis.max_abs_diff(ref), 0.0)

    def test_blank_slot_interleaving_contributes_exact_zero(self) -> None:
        samples = _make_calibrated(24, seed=404)
        ref = self.svc.reduce_samples(samples, self.weights, self.bias, micro_batch_size=None)
        padded = list(samples)
        for i in range(12):
            padded.append(
                CalibratedSample(
                    sample_key=f"CBN-P01|000000000000|X+|{9000 + i:06d}",
                    press_id="CBN-P01",
                    anvil_axis="X+",
                    cycle_ts=0,
                    oil_pressure_mpa=0.0,
                    features=(1e6, -1e6, 5e5, 9e5, -4e5),
                    target_cell_gpa=999.0,
                    effective_weight=0.0,
                    is_blank_slot=True,
                    recipe_id="cbn-std-6x",
                    recipe_version=1,
                )
            )
        res = self.svc.reduce_samples(padded, self.weights, self.bias, micro_batch_size=5)
        self.assertEqual(res.max_abs_diff(ref), 0.0)
        self.assertEqual(res.active_count, ref.active_count)
        self.assertEqual(res.masked_count, 12)

    def test_identity_shard_and_empty_batch_safe_zero(self) -> None:
        empty = self.svc.finalize_shard(GradientShard.identity())
        self.assertEqual(empty.mean_grad, (0.0, 0.0, 0.0, 0.0, 0.0))
        self.assertEqual(empty.mean_loss, 0.0)
        self.assertEqual(empty.active_count, 0)

    def test_summarize_by_axis_covers_all_six_anvils(self) -> None:
        samples = _make_calibrated(30, seed=505)
        summaries = self.svc.summarize_by_axis(samples, self.weights, self.bias)
        self.assertEqual(len(summaries), 6)
        self.assertEqual(sum(s.active_count for s in summaries), 30)


if __name__ == "__main__":
    unittest.main()

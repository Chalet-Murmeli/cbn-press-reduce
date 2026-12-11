"""Unit tests for gradient norm clipping, adaptive step decay, and immutable updates."""

from __future__ import annotations

import unittest

from cbn_press_reduce.cycle_ledger import RecipeMismatchError, SynthesisRecipe
from cbn_press_reduce.hex_merge import GradientShard, MergedGradientResult
from cbn_press_reduce.press_accum import AccumulationConfig, PressAccumService, PressModelState


def _merged(grad: tuple[float, float, float, float, float], bias_g: float = 0.2, active: int = 10) -> MergedGradientResult:
    return MergedGradientResult(
        mean_grad=grad,
        mean_bias_grad=bias_g,
        mean_loss=0.4,
        total_weight=float(active),
        active_count=active,
        masked_count=0,
        combined_shard=GradientShard.identity("test"),
    )


class TestPressAccum(unittest.TestCase):
    """Verify clipping, decay, immutability, recipe binding, and shard accumulation."""

    def setUp(self) -> None:
        self.svc = PressAccumService()
        self.recipe = SynthesisRecipe(
            recipe_id="cbn-std-6x",
            version=1,
            active=True,
            clip_norm=1.0,
            base_lr=0.1,
            lr_decay=0.25,
            l2_reg=0.01,
        )
        self.state = PressModelState(
            weights=(0.4, 0.2, 0.1, -0.1, 0.05),
            bias=5.0,
            step_index=0,
            recipe_id="cbn-std-6x",
            recipe_version=1,
            cumulative_samples=0,
        )

    def test_gradient_norm_clipping_bounds_exploding_step(self) -> None:
        huge = _merged((50.0, -40.0, 30.0, 20.0, -10.0), bias_g=25.0)
        res = self.svc.apply_merged_gradient(self.state, huge, self.recipe)
        self.assertTrue(res.telemetry.was_clipped)
        self.assertAlmostEqual(res.telemetry.clipped_grad_norm, 1.0, places=9)
        self.assertLess(res.telemetry.clip_ratio, 0.05)
        self.assertEqual(res.next_state.step_index, 1)

    def test_adaptive_learning_rate_decays_monotonically(self) -> None:
        lr0 = self.svc.compute_adaptive_lr(self.recipe, 0)
        lr4 = self.svc.compute_adaptive_lr(self.recipe, 4)
        lr20 = self.svc.compute_adaptive_lr(self.recipe, 20)
        self.assertAlmostEqual(lr0, 0.1, places=12)
        self.assertAlmostEqual(lr4, 0.05, places=12)
        self.assertLess(lr20, lr4)

    def test_state_immutability_preserved_on_valid_and_invalid_steps(self) -> None:
        before_weights = self.state.weights
        bad = _merged((float("nan"), 0.0, 0.0, 0.0, 0.0))
        with self.assertRaises(ValueError):
            self.svc.apply_merged_gradient(self.state, bad, self.recipe)
        self.assertEqual(self.state.weights, before_weights)
        self.assertEqual(self.state.step_index, 0)

    def test_stale_recipe_version_rejected_before_step(self) -> None:
        v2_recipe = SynthesisRecipe(recipe_id="cbn-std-6x", version=2, active=True)
        with self.assertRaises(RecipeMismatchError):
            self.svc.apply_merged_gradient(self.state, _merged((0.1, 0.1, 0.1, 0.1, 0.1)), v2_recipe)

    def test_empty_gradient_noop_keeps_step_and_weights(self) -> None:
        empty = _merged((0.0, 0.0, 0.0, 0.0, 0.0), bias_g=0.0, active=0)
        res = self.svc.apply_merged_gradient(self.state, empty, self.recipe)
        self.assertFalse(res.applied)
        self.assertEqual(res.next_state, self.state)

    def test_max_weight_norm_projection_enforced(self) -> None:
        tight = PressAccumService(config=AccumulationConfig(max_weight_norm=0.5))
        recipe = SynthesisRecipe(
            recipe_id="cbn-std-6x",
            version=1,
            active=True,
            clip_norm=10.0,
            base_lr=1.0,
            lr_decay=0.0,
            l2_reg=0.0,
        )
        res = tight.apply_merged_gradient(self.state, _merged((-2.0, -2.0, -2.0, 0.0, 0.0)), recipe)
        self.assertLessEqual(res.next_state.weight_norm, 0.5 + 1e-12)


if __name__ == "__main__":
    unittest.main()

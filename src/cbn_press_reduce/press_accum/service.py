"""Deterministic gradient accumulation, L2 norm clipping, and adaptive step decay."""

from __future__ import annotations

import math
from decimal import Decimal, localcontext
from typing import Iterable, Sequence

from cbn_press_reduce.cycle_ledger.contracts import RecipeMismatchError, SynthesisRecipe
from cbn_press_reduce.hex_merge.contracts import GradientShard, MergedGradientResult
from cbn_press_reduce.hex_merge.service import HexMergeService
from cbn_press_reduce.press_accum.contracts import (
    AccumulationConfig,
    ClipTelemetry,
    PressModelState,
    StepUpdateResult,
)

_DECIMAL_PREC = 40


class PressAccumService:
    """Applies clipped, decayed, and recipe-pinned parameter updates without mutation."""

    def __init__(
        self,
        config: AccumulationConfig | None = None,
        merger: HexMergeService | None = None,
    ) -> None:
        self._config = config or AccumulationConfig()
        self._merger = merger or HexMergeService()

    def compute_adaptive_lr(self, recipe: SynthesisRecipe, step_index: int) -> float:
        """Compute monotonically decaying step size lr_t = base_lr / (1 + decay * step)."""
        if step_index < 0:
            raise ValueError("step_index must be non-negative")
        with localcontext() as ctx:
            ctx.prec = _DECIMAL_PREC
            base = Decimal(str(recipe.base_lr))
            decay = Decimal(str(max(recipe.lr_decay, 0.0)))
            denom = Decimal(1) + decay * Decimal(step_index)
            lr = float(base / denom)
        return max(lr, self._config.min_learning_rate)

    def _validate_recipe_binding(
        self,
        state: PressModelState,
        recipe: SynthesisRecipe,
    ) -> None:
        if state.recipe_id != recipe.recipe_id or state.recipe_version != recipe.version:
            raise RecipeMismatchError(
                f"State bound to {state.recipe_id}@v{state.recipe_version}, "
                f"cannot apply step under {recipe.recipe_id}@v{recipe.version}"
            )

    def _check_finite_vector(self, values: Sequence[float], label: str) -> None:
        for idx, val in enumerate(values):
            if not math.isfinite(val):
                raise ValueError(f"Non-finite {label} element at index {idx}: {val}")

    def apply_merged_gradient(
        self,
        state: PressModelState,
        merged: MergedGradientResult,
        recipe: SynthesisRecipe,
    ) -> StepUpdateResult:
        """Apply L2 regularization, norm clipping, and adaptive decay to produce new state."""
        self._validate_recipe_binding(state, recipe)
        self._check_finite_vector(merged.mean_grad, "mean_grad")
        if not math.isfinite(merged.mean_bias_grad) or not math.isfinite(merged.mean_loss):
            raise ValueError("Non-finite bias gradient or loss in merged result")

        lr = self.compute_adaptive_lr(recipe, state.step_index)
        norm_before = state.weight_norm

        if merged.active_count <= 0 or merged.total_weight <= 0.0:
            if not self._config.allow_noop_empty_step:
                raise ValueError("Cannot apply empty gradient step when allow_noop_empty_step=False")
            telemetry = ClipTelemetry(
                raw_grad_norm=0.0,
                clipped_grad_norm=0.0,
                was_clipped=False,
                clip_ratio=1.0,
                effective_lr=lr,
                weight_norm_before=norm_before,
                weight_norm_after=norm_before,
            )
            return StepUpdateResult(
                previous_state=state,
                next_state=state,
                telemetry=telemetry,
                mean_loss=0.0,
                active_samples=0,
                applied=False,
            )

        with localcontext() as ctx:
            ctx.prec = _DECIMAL_PREC
            l2_dec = Decimal(str(max(recipe.l2_reg, 0.0)))
            reg_grads = [
                Decimal(str(g)) + l2_dec * Decimal(str(w))
                for g, w in zip(merged.mean_grad, state.weights)
            ]
            bias_grad = Decimal(str(merged.mean_bias_grad))

            sq_norm = sum((g * g for g in reg_grads), Decimal(0)) + bias_grad * bias_grad
            raw_norm = math.sqrt(float(sq_norm))
            clip_limit = max(recipe.clip_norm, 1e-9)

            if raw_norm > clip_limit:
                ratio_dec = Decimal(str(clip_limit)) / Decimal(str(raw_norm))
                was_clipped = True
            else:
                ratio_dec = Decimal(1)
                was_clipped = False

            clipped_grads = [g * ratio_dec for g in reg_grads]
            clipped_bias_grad = bias_grad * ratio_dec
            clipped_norm = raw_norm * float(ratio_dec)

            lr_dec = Decimal(str(lr))
            updated_weights = [
                Decimal(str(w)) - lr_dec * g
                for w, g in zip(state.weights, clipped_grads)
            ]
            updated_bias = float(Decimal(str(state.bias)) - lr_dec * clipped_bias_grad)

            # Enforce hard weight-norm ceiling to guarantee bounded parameter trajectories.
            w_norm_sq = sum((w * w for w in updated_weights), Decimal(0))
            w_norm = math.sqrt(float(w_norm_sq))
            if w_norm > self._config.max_weight_norm:
                proj_scale = Decimal(str(self._config.max_weight_norm)) / Decimal(str(w_norm))
                updated_weights = [w * proj_scale for w in updated_weights]
                w_norm = self._config.max_weight_norm

            final_weights = (
                float(updated_weights[0]),
                float(updated_weights[1]),
                float(updated_weights[2]),
                float(updated_weights[3]),
                float(updated_weights[4]),
            )

        self._check_finite_vector(final_weights, "updated_weights")
        if not math.isfinite(updated_bias):
            raise ValueError(f"Non-finite updated bias: {updated_bias}")

        next_state = PressModelState(
            weights=final_weights,
            bias=updated_bias,
            step_index=state.step_index + 1,
            recipe_id=state.recipe_id,
            recipe_version=state.recipe_version,
            cumulative_samples=state.cumulative_samples + merged.active_count,
        )
        telemetry = ClipTelemetry(
            raw_grad_norm=raw_norm,
            clipped_grad_norm=clipped_norm,
            was_clipped=was_clipped,
            clip_ratio=float(ratio_dec),
            effective_lr=lr,
            weight_norm_before=norm_before,
            weight_norm_after=next_state.weight_norm,
        )
        return StepUpdateResult(
            previous_state=state,
            next_state=next_state,
            telemetry=telemetry,
            mean_loss=merged.mean_loss,
            active_samples=merged.active_count,
            applied=True,
        )

    def accumulate_shards(
        self,
        state: PressModelState,
        shards: Iterable[GradientShard],
        recipe: SynthesisRecipe,
    ) -> StepUpdateResult:
        """Reduce micro-batch shards into a single exact merged gradient and step once."""
        combined = self._merger.merge_shards(shards, merged_id=f"step-{state.step_index}")
        merged = self._merger.finalize_shard(combined)
        return self.apply_merged_gradient(state, merged, recipe)

    def rebind_state_to_recipe(
        self,
        state: PressModelState,
        new_recipe: SynthesisRecipe,
    ) -> PressModelState:
        """Create a new state bound to an upgraded recipe version without mutating the old one."""
        return PressModelState(
            weights=state.weights,
            bias=state.bias,
            step_index=state.step_index,
            recipe_id=new_recipe.recipe_id,
            recipe_version=new_recipe.version,
            cumulative_samples=state.cumulative_samples,
        )

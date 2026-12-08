"""Tests for Bonus S4: Dr. GRPO and sequence-level importance sampling (GSPO) variants."""

import math
import pytest

from rlvr.objectives import aggregate_loss, clipped_token_loss, group_advantages
from submission.stretch.objective_variants import (
    dr_grpo_advantages,
    dr_grpo_aggregate_loss,
    sequence_clipped_loss,
)


def test_dr_grpo_advantages_worked_example():
    # Group 1: [1, 0, 0, 0], mean = 0.25 -> [0.75, -0.25, -0.25, -0.25]
    # Group 2: [1, 1, 0, 0], mean = 0.50 -> [0.5, 0.5, -0.5, -0.5]
    rewards = [1.0, 0.0, 0.0, 0.0, 1.0, 1.0, 0.0, 0.0]
    adv, zero_frac = dr_grpo_advantages(rewards, G=4)
    assert adv == pytest.approx([0.75, -0.25, -0.25, -0.25, 0.5, 0.5, -0.5, -0.5])
    assert zero_frac == 0.0

    # Contrast with standard GRPO: difficulty bias amplifies group 1 (std=0.5 < std=0.577)
    grpo_adv, _ = group_advantages(rewards, G=4)
    assert grpo_adv[0] > 1.49 and grpo_adv[4] < 0.87


def test_dr_grpo_zero_std_group_fraction():
    adv, zero_frac = dr_grpo_advantages([1.0, 1.0, 0.0, 1.0], G=2)
    assert adv == pytest.approx([0.0, 0.0, -0.5, 0.5])
    assert zero_frac == 0.5


def test_dr_grpo_aggregate_loss_worked_example():
    # Kept losses: [-1.0] and [1.0, 1.0, 1.0] (sum = 2.0), B = 2, max_len = 4 -> 2.0 / 8 = 0.25
    per_token = [[-1.0], [1.0, 1.0, 1.0, 5.0]]
    mask = [[1], [1, 1, 1, 0]]
    assert dr_grpo_aggregate_loss(per_token, mask, max_len=4) == pytest.approx(0.25)
    # Contrast against GRPO (0.0) and DAPO (0.5) on the exact same toy batch
    assert aggregate_loss(per_token, mask, "grpo") == pytest.approx(0.0)
    assert aggregate_loss(per_token, mask, "dapo") == pytest.approx(0.5)
    assert dr_grpo_aggregate_loss([], [], max_len=4) == 0.0


def test_sequence_clipped_loss_worked_examples():
    # Example 1: token ratios [0.5, 2.0] -> log ratios [-ln 2, +ln 2] -> geom mean rho_seq = 1.0
    # Sequence-level loss = -1.0, while token-level clipping averages [-0.5, -1.2] = -0.85.
    log_ratios = [-math.log(2.0), math.log(2.0), 99.0]
    mask = [1, 1, 0]
    seq_loss = sequence_clipped_loss(log_ratios, mask, adv=1.0, eps_low=0.2, eps_high=0.2)
    assert seq_loss == pytest.approx(-1.0)
    token_avg = (clipped_token_loss(0.5, 1.0) + clipped_token_loss(2.0, 1.0)) / 2
    assert token_avg == pytest.approx(-0.85)

    # Example 2: constant ratio 1.44 -> rho_seq = 1.44, clipped at 1 + 0.28 = 1.28 -> loss = -1.28
    assert sequence_clipped_loss(
        [math.log(1.44), math.log(1.44)], [1, 1], adv=1.0, eps_low=0.2, eps_high=0.28
    ) == pytest.approx(-1.28)

    # Example 3: negative advantage, rho_seq = 0.75, clipped at 0.8 -> -min(-0.75, -0.8) = 0.8
    assert sequence_clipped_loss(
        [math.log(0.75)], [1], adv=-1.0, eps_low=0.2, eps_high=0.2
    ) == pytest.approx(0.8)

    # All-masked sequence -> 0.0
    assert sequence_clipped_loss([0.1, 0.2], [0, 0], adv=1.0) == 0.0


@pytest.mark.parametrize("bad_call", [
    lambda: dr_grpo_advantages([True, False], 2),
    lambda: dr_grpo_advantages([1.0, 2.0], 3),
    lambda: dr_grpo_aggregate_loss([[1.0]], [[1]], max_len=0),
    lambda: dr_grpo_aggregate_loss([[1.0]], [[True]], max_len=4),
    lambda: sequence_clipped_loss([0.0], [1, 0], adv=1.0),
    lambda: sequence_clipped_loss([float("nan")], [1], adv=1.0),
    lambda: sequence_clipped_loss([0.0], [True], adv=1.0),
])
def test_variants_validate_inputs(bad_call):
    with pytest.raises(ValueError):
        bad_call()

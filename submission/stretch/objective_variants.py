"""Bonus S4: Dr. GRPO and Sequence-Level Importance Sampling (GSPO) objective variants.

Worked hand-calculated examples:
1. Dr. GRPO advantages (`dr_grpo_advantages`):
   Removes std normalization (`A_i = r_i - mean_g`) to eliminate GRPO's difficulty bias.
   - Group 1 `[1, 0, 0, 0]` (mean 0.25) -> `[0.75, -0.25, -0.25, -0.25]`
   - Group 2 `[1, 1, 0, 0]` (mean 0.50) -> `[0.50,  0.50, -0.50, -0.50]`
2. Dr. GRPO loss aggregation (`dr_grpo_aggregate_loss`):
   Divides kept token loss sum by constant `B * max_len` to remove response-length bias.
   - `per_token = [[-1.0], [1.0, 1.0, 1.0, 5.0]]`, `mask = [[1], [1, 1, 1, 0]]`, `max_len = 4`:
     kept sum = `2.0`, denominator = `2 * 4 = 8` -> `0.25` (vs GRPO `0.0`, DAPO `0.5`).
3. Sequence-level IS clipping (`sequence_clipped_loss`, GSPO-style):
   `rho_seq = exp(mean(log_ratios[t] for mask[t] == 1))`, clipped once per sequence.
   - `log_ratios = [-ln(2), +ln(2), 99.0]`, `mask = [1, 1, 0]`, `adv = 1.0`, `eps = 0.2`:
     `rho_seq = sqrt(0.5 * 2.0) = 1.0` -> loss = `-1.0` (vs token-level avg `-0.85`).
"""

import math

from rlvr.objectives import clipped_token_loss


def _is_finite_real(value) -> bool:
    return type(value) in (int, float) and math.isfinite(value)


def dr_grpo_advantages(rewards: list[float], G: int) -> tuple[list[float], float]:
    """Compute unnormalized Dr. GRPO advantages `r_i - mean_g` and zero-std group fraction."""
    if not isinstance(rewards, list) or not all(_is_finite_real(r) for r in rewards):
        raise ValueError("rewards must be a list of finite numbers")
    if type(G) is not int or G < 1 or len(rewards) % G != 0:
        raise ValueError("G must be a positive int dividing len(rewards)")
    if not rewards:
        return [], 0.0

    values = [float(r) for r in rewards]
    advantages: list[float] = []
    zero_groups = 0
    num_groups = len(values) // G

    for start in range(0, len(values), G):
        group = values[start:start + G]
        mean_g = sum(group) / G
        std_g = 0.0 if G == 1 else math.sqrt(sum((r - mean_g) ** 2 for r in group) / (G - 1))
        if std_g <= 1e-8:
            zero_groups += 1
        advantages.extend(r - mean_g for r in group)

    return advantages, float(zero_groups / num_groups)


def dr_grpo_aggregate_loss(per_token: list[list[float]], mask: list[list[int]], max_len: int) -> float:
    """Aggregate masked token losses using constant Dr. GRPO denominator `B * max_len`."""
    if type(max_len) is not int or max_len < 1:
        raise ValueError("max_len must be a positive int")
    if not isinstance(per_token, list) or not isinstance(mask, list) or len(per_token) != len(mask):
        raise ValueError("per_token and mask must be lists of equal length")

    total_sum = 0.0
    for row_loss, row_mask in zip(per_token, mask):
        if not isinstance(row_loss, list) or not isinstance(row_mask, list) or len(row_loss) != len(row_mask):
            raise ValueError("Each row of per_token and mask must be lists of equal length")
        if not all(_is_finite_real(v) for v in row_loss):
            raise ValueError("All token losses must be finite numbers")
        if not all(type(m) is int and m in (0, 1) for m in row_mask):
            raise ValueError("All mask entries must be int 0 or 1")
        total_sum += sum(float(v) for v, m in zip(row_loss, row_mask) if m == 1)

    if not per_token:
        return 0.0
    return float(total_sum / (len(per_token) * max_len))


def sequence_clipped_loss(log_ratios: list[float], mask: list[int], adv: float,
                          eps_low: float = 0.2, eps_high: float | None = None) -> float:
    """Compute length-normalized sequence-level importance-sampling clipped surrogate loss."""
    if not isinstance(log_ratios, list) or not isinstance(mask, list) or len(log_ratios) != len(mask):
        raise ValueError("log_ratios and mask must be lists of equal length")
    if not all(_is_finite_real(x) for x in log_ratios):
        raise ValueError("log_ratios must contain finite numbers")
    if not all(type(m) is int and m in (0, 1) for m in mask):
        raise ValueError("mask must contain int 0 or 1")
    if not _is_finite_real(adv):
        raise ValueError("adv must be a finite number")

    active = [float(x) for x, m in zip(log_ratios, mask) if m == 1]
    if not active:
        return 0.0
    seq_ratio = math.exp(sum(active) / len(active))
    return clipped_token_loss(seq_ratio, adv, eps_low=eps_low, eps_high=eps_high)

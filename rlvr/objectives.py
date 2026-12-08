"""Scalar exercises for grouped policy objectives."""

import math


def _is_finite_real(value) -> bool:
    return type(value) in (int, float) and math.isfinite(value)


def _sample_std(values: list[float]) -> float:
    n = len(values)
    if n <= 1:
        return 0.0
    mean_v = sum(values) / n
    return math.sqrt(sum((v - mean_v) ** 2 for v in values) / (n - 1))


def group_advantages(rewards: list[float], G: int, scale: str = "group",
                     eps: float = 1e-4) -> tuple[list[float], float]:
    """Trả (advantage theo thứ tự, tỷ lệ nhóm zero-std), xem slide 54–57.

    rewards là list số hữu hạn, G là int dương, độ dài là bội của G,
    eps hữu hạn và không âm. Không nhận bool cho tham số số. Ngoài miền
    hoặc scale khác group, batch, none gây ValueError. List rỗng trả
    ([], 0.0). Chia nhóm liên tiếp, luôn trừ trung bình từng nhóm.
    scale=group chia cho std mẫu của nhóm + eps, scale=batch chia cho std
    mẫu của toàn batch + eps, scale=none chỉ trừ trung bình. Std mẫu (sample
    std) chia cho N - 1; nhóm một phần tử có std = 0. Nếu mẫu số bằng 0 thì
    advantage là 0. Đếm nhóm zero-std khi std <= 1e-8 (khớp log của TRL):
    scale=group và none dùng std của nhóm, scale=batch dùng std batch cho
    mọi nhóm. Ngưỡng 1e-8 chỉ dùng để đếm, không thay mẫu số std + eps.
    Ví dụ [1, 0, 0, 1] với G=4 cho ±0.865875430 và tỷ lệ zero-std 0.0.
    """
    if not isinstance(rewards, list) or not all(_is_finite_real(r) for r in rewards):
        raise ValueError("rewards must be a list of finite numbers")
    if type(G) is not int or G < 1:
        raise ValueError("G must be a positive int")
    if len(rewards) % G != 0:
        raise ValueError("len(rewards) must be a multiple of G")
    if not _is_finite_real(eps) or eps < 0.0:
        raise ValueError("eps must be a finite non-negative number")
    if scale not in {"group", "batch", "none"}:
        raise ValueError("scale must be 'group', 'batch', or 'none'")

    if not rewards:
        return [], 0.0

    values = [float(r) for r in rewards]
    eps_f = float(eps)
    batch_std = _sample_std(values) if scale == "batch" else 0.0

    advantages: list[float] = []
    zero_std_groups = 0
    num_groups = len(values) // G

    for start in range(0, len(values), G):
        group = values[start:start + G]
        mean_g = sum(group) / G
        std_g = _sample_std(group)
        ref_std = batch_std if scale == "batch" else std_g
        if ref_std <= 1e-8:
            zero_std_groups += 1
        denom = 1.0 if scale == "none" else ref_std + eps_f
        if denom == 0.0:
            advantages.extend([0.0] * G)
        else:
            advantages.extend((r - mean_g) / denom for r in group)

    return advantages, float(zero_std_groups / num_groups)


def clipped_token_loss(ratio: float, adv: float, eps_low: float = 0.2,
                       eps_high: float | None = None) -> float:
    """Trả surrogate loss (một số thực) của một token, xem slide 43–44 và 61.

    ratio là số hữu hạn không âm, adv hữu hạn có thể âm. Hai epsilon
    hữu hạn không âm, eps_high=None dùng eps_low. Ngoài miền hoặc bool
    gây ValueError. Clip ratio vào [1 - eps_low, 1 + eps_high], tính cả
    ratio * adv và clipped_ratio * adv, lấy min rồi đổi dấu. Ví dụ ratio=1.25,
    adv=1 với biên mặc định cho -1.2. Ratio=0.75, adv=-1 cho 0.8.
    """
    if not _is_finite_real(ratio) or ratio < 0.0:
        raise ValueError("ratio must be a finite non-negative number")
    if not _is_finite_real(adv):
        raise ValueError("adv must be a finite number")
    if not _is_finite_real(eps_low) or eps_low < 0.0:
        raise ValueError("eps_low must be a finite non-negative number")
    if eps_high is None:
        eps_high_f = float(eps_low)
    else:
        if not _is_finite_real(eps_high) or eps_high < 0.0:
            raise ValueError("eps_high must be a finite non-negative number or None")
        eps_high_f = float(eps_high)

    r = float(ratio)
    a = float(adv)
    clipped = min(max(r, 1.0 - float(eps_low)), 1.0 + eps_high_f)
    return float(-min(r * a, clipped * a))


def aggregate_loss(per_token: list[list[float]], mask: list[list[int]], loss_type: str) -> float:
    """Trả loss gộp trên một batch, xem slide 56 và 63.

    Hai list lồng nhau phải trùng kích thước theo từng hàng, token loss
    là số hữu hạn và mask là int 0 hoặc 1. Dữ liệu sai hoặc loss_type
    ngoài grpo và dapo gây ValueError. Chỉ lấy token mask=1.
    grpo lấy trung bình token được giữ của từng completion rồi trung
    bình đều các completion, kể cả completion rỗng hoặc toàn mask 0
    có giá trị 0. dapo chia tổng loss được giữ cho tổng số token được
    giữ, hoặc trả 0.0 nếu mẫu số bằng 0. Hai list rỗng trả 0.0.
    Ví dụ [[-1],[1,1,1]] với toàn mask 1 cho GRPO 0.0 và DAPO 0.5.
    """
    if loss_type not in {"grpo", "dapo"}:
        raise ValueError("loss_type must be 'grpo' or 'dapo'")
    if not isinstance(per_token, list) or not isinstance(mask, list) or len(per_token) != len(mask):
        raise ValueError("per_token and mask must be lists of equal length")

    for row_loss, row_mask in zip(per_token, mask):
        if not isinstance(row_loss, list) or not isinstance(row_mask, list) or len(row_loss) != len(row_mask):
            raise ValueError("Each row of per_token and mask must be lists of equal length")
        if not all(_is_finite_real(v) for v in row_loss):
            raise ValueError("All token losses must be finite numbers")
        if not all(type(m) is int and m in (0, 1) for m in row_mask):
            raise ValueError("All mask entries must be int 0 or 1")

    if not per_token:
        return 0.0

    if loss_type == "grpo":
        comp_means: list[float] = []
        for row_loss, row_mask in zip(per_token, mask):
            kept = [float(v) for v, m in zip(row_loss, row_mask) if m == 1]
            comp_means.append(sum(kept) / len(kept) if kept else 0.0)
        return float(sum(comp_means) / len(comp_means))

    total_sum = 0.0
    total_count = 0
    for row_loss, row_mask in zip(per_token, mask):
        for v, m in zip(row_loss, row_mask):
            if m == 1:
                total_sum += float(v)
                total_count += 1
    return float(total_sum / total_count) if total_count > 0 else 0.0

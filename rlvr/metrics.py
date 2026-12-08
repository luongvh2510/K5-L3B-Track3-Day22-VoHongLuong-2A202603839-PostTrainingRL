"""Pass-at-k and paired, family-stratified intervals."""

from collections import defaultdict
import math
import random


def _is_strict_int(value) -> bool:
    return type(value) is int


def _is_finite_real(value) -> bool:
    return type(value) in (int, float) and math.isfinite(value)


def _is_nonempty_str(value) -> bool:
    return isinstance(value, str) and bool(value.strip())


def pass_at_k(n: int, c: int, k: int) -> float:
    """Trả ước lượng pass@k, xem slide 89–90.

    n, c, k là int, không nhận bool. Đòi 1 ≤ k ≤ n và 0 ≤ c ≤ n,
    ngoài miền gây ValueError. Lấy một trừ xác suất rút k mẫu sai
    không hoàn lại trong n mẫu có c đúng, xác suất đó bằng 0 khi n-c < k.
    Trả float. Ví dụ n=4, c=2, k=2 cho 5/6.
    """
    if not (_is_strict_int(n) and _is_strict_int(c) and _is_strict_int(k)):
        raise ValueError("n, c, k must be ints (not bool)")
    if not (1 <= k <= n and 0 <= c <= n):
        raise ValueError("Require 1 <= k <= n and 0 <= c <= n")
    if n - c < k:
        return 1.0
    return float(1.0 - math.comb(n - c, k) / math.comb(n, k))


def paired_bootstrap(a: dict[str, float], b: dict[str, float], families: dict[str, str],
                     iters: int = 2000, seed: int = 2209) -> tuple[float, float, float]:
    """Trả (mean(a-b), lo 95%, hi 95%), xem slide 90 và 93.

    Ba dict phải có cùng tập ID str khác rỗng và ít nhất một ID. a và b
    chứa số hữu hạn, families chứa tên họ str khác rỗng. iters là int
    dương, seed là int, không nhận bool cho tham số số. Đầu vào sai gây
    ValueError. Sắp họ rồi ID theo thứ tự từ điển. Trong mỗi vòng, từ
    cùng một random.Random(seed), mỗi họ m ID lấy m lần với hoàn lại
    bằng randrange(m), dùng cùng ID cho a và b. Tính trung bình delta
    trên toàn bộ ID đã lấy, nên họ góp theo số ID của nó. Điểm ước lượng
    dùng toàn bộ cặp gốc, không lấy trung bình các vòng.
    Sắp các trung bình vòng, dùng chỉ số zero-based ceil(p*iters)-1 với
    p=0.025 và 0.975, không nội suy hay làm tròn giá trị trả về. Với
    2000 vòng, chỉ số là 49 và 1949. Nếu mọi delta là 0.25, cả ba số
    trả về đều bằng 0.25, kể cả họ một phần tử.
    """
    if not (isinstance(a, dict) and isinstance(b, dict) and isinstance(families, dict)):
        raise ValueError("a, b, and families must be dicts")
    if not _is_strict_int(iters) or iters < 1:
        raise ValueError("iters must be a positive int")
    if not _is_strict_int(seed):
        raise ValueError("seed must be an int")
    if not a or a.keys() != b.keys() or a.keys() != families.keys():
        raise ValueError("a, b, and families must share the same non-empty set of IDs")

    by_family: dict[str, list[str]] = defaultdict(list)
    for task_id in a:
        if not _is_nonempty_str(task_id):
            raise ValueError("All IDs must be non-empty str")
        if not (_is_finite_real(a[task_id]) and _is_finite_real(b[task_id])):
            raise ValueError("All metric values in a and b must be finite numbers")
        fam = families[task_id]
        if not _is_nonempty_str(fam):
            raise ValueError("All family names must be non-empty str")
        by_family[fam].append(task_id)

    grouped_deltas: list[list[float]] = []
    for fam in sorted(by_family):
        task_ids = sorted(by_family[fam])
        grouped_deltas.append([float(a[task_id]) - float(b[task_id]) for task_id in task_ids])

    total_n = sum(len(deltas) for deltas in grouped_deltas)
    point = sum(delta for deltas in grouped_deltas for delta in deltas) / total_n

    rng = random.Random(seed)
    boot_means: list[float] = []
    for _ in range(iters):
        total = 0.0
        for deltas in grouped_deltas:
            m = len(deltas)
            for _ in range(m):
                total += deltas[rng.randrange(m)]
        boot_means.append(total / total_n)

    boot_means.sort()
    lo_idx = math.ceil(0.025 * iters) - 1
    hi_idx = math.ceil(0.975 * iters) - 1
    return (float(point), float(boot_means[lo_idx]), float(boot_means[hi_idx]))


def _summarize_group(rows: list[dict], sampled_by_id: dict[str, list[dict]],
                     greedy_rows: list[dict], k_list: tuple[int, ...]) -> dict:
    num_ids = len(sampled_by_id)
    total_rows = len(rows)
    result: dict[str, float] = {}
    for k in k_list:
        scores = [
            pass_at_k(len(samples), sum(row["correct"] for row in samples), k)
            for samples in sampled_by_id.values()
        ]
        result[f"pass_at_{k}"] = float(sum(scores) / num_ids)
    result["greedy_accuracy"] = float(sum(row["correct"] for row in greedy_rows) / len(greedy_rows))
    result["format_rate"] = float(sum(1 for row in rows if row["formatted"]) / total_rows)
    result["truncation_rate"] = float(sum(1 for row in rows if row["truncated"]) / total_rows)
    result["mean_length"] = float(sum(row["length"] for row in rows) / total_rows)
    return result


def summarize(rows: list[dict], k_list=(1, 4)) -> dict:
    """Gộp completion đã chấm theo checkpoint và họ, xem slide 87–91.

    Mỗi dòng có checkpoint, family, id là str khác rỗng, sample_idx
    int không âm, greedy/formatted/truncated là bool, correct là int 0
    hoặc 1, length là int không âm. Mỗi cặp checkpoint và id có một họ,
    ít nhất một mẫu thường và đúng một greedy. Không trùng sample_idx
    trong cặp. k_list là dãy int dương duy nhất, k ≤ số mẫu thường của
    mọi cặp. Schema hoặc miền sai gây ValueError. Rows rỗng trả {}.
    Trả dict checkpoint theo thứ tự tên. Mỗi checkpoint có pass_at_<k>
    (trung bình đều pass@k của từng id trên mẫu thường), greedy_accuracy
    (trung bình correct trên greedy), format_rate, truncation_rate và
    mean_length (trung bình đều trên mọi dòng gồm greedy), và by_family.
    by_family sắp theo tên họ và dùng các khóa số tương tự trên mỗi họ.
    Không làm tròn. Ví dụ bốn mẫu thường, hai correct, một greedy đúng
    có pass_at_1=0.5, pass_at_4=1.0 và greedy_accuracy=1.0.
    """
    if not isinstance(rows, list):
        raise ValueError("rows must be a list of dicts")
    if not isinstance(k_list, (tuple, list)) or not k_list:
        raise ValueError("k_list must be a non-empty sequence of unique positive ints")
    k_tuple = tuple(k_list)
    if any(not _is_strict_int(k) or k < 1 for k in k_tuple) or len(set(k_tuple)) != len(k_tuple):
        raise ValueError("k_list must contain unique positive ints")

    if not rows:
        return {}

    by_checkpoint: dict[str, list[dict]] = defaultdict(list)
    pair_family: dict[tuple[str, str], str] = {}
    pair_sample_idxs: dict[tuple[str, str], set[int]] = defaultdict(set)
    pair_sampled: dict[tuple[str, str], list[dict]] = defaultdict(list)
    pair_greedy: dict[tuple[str, str], list[dict]] = defaultdict(list)

    for row in rows:
        if not isinstance(row, dict):
            raise ValueError("Each row must be a dict")
        checkpoint = row.get("checkpoint")
        family = row.get("family")
        task_id = row.get("id")
        sample_idx = row.get("sample_idx")
        greedy = row.get("greedy")
        formatted = row.get("formatted")
        truncated = row.get("truncated")
        correct = row.get("correct")
        length = row.get("length")

        if not (_is_nonempty_str(checkpoint) and _is_nonempty_str(family) and _is_nonempty_str(task_id)):
            raise ValueError("checkpoint, family, and id must be non-empty str")
        if not _is_strict_int(sample_idx) or sample_idx < 0:
            raise ValueError("sample_idx must be a non-negative int")
        if not (type(greedy) is bool and type(formatted) is bool and type(truncated) is bool):
            raise ValueError("greedy, formatted, and truncated must be bool")
        if not _is_strict_int(correct) or correct not in (0, 1):
            raise ValueError("correct must be int 0 or 1")
        if not _is_strict_int(length) or length < 0:
            raise ValueError("length must be a non-negative int")

        pair = (checkpoint, task_id)
        if pair in pair_family and pair_family[pair] != family:
            raise ValueError(f"Conflicting family for {pair}")
        pair_family[pair] = family
        if sample_idx in pair_sample_idxs[pair]:
            raise ValueError(f"Duplicate sample_idx {sample_idx} for {pair}")
        pair_sample_idxs[pair].add(sample_idx)

        by_checkpoint[checkpoint].append(row)
        if greedy:
            pair_greedy[pair].append(row)
        else:
            pair_sampled[pair].append(row)

    max_k = max(k_tuple)
    for pair in pair_family:
        n_sampled = len(pair_sampled[pair])
        n_greedy = len(pair_greedy[pair])
        if n_sampled < 1 or n_greedy != 1:
            raise ValueError(f"Pair {pair} must have >= 1 sampled row and exactly 1 greedy row")
        if max_k > n_sampled:
            raise ValueError(f"k={max_k} exceeds number of sampled rows ({n_sampled}) for {pair}")

    output: dict[str, dict] = {}
    for checkpoint in sorted(by_checkpoint):
        cp_rows = by_checkpoint[checkpoint]
        cp_ids = sorted(task_id for cp, task_id in pair_family if cp == checkpoint)
        cp_sampled = {task_id: pair_sampled[checkpoint, task_id] for task_id in cp_ids}
        cp_greedy = [pair_greedy[checkpoint, task_id][0] for task_id in cp_ids]

        summary = _summarize_group(cp_rows, cp_sampled, cp_greedy, k_tuple)

        fam_rows: dict[str, list[dict]] = defaultdict(list)
        fam_ids: dict[str, list[str]] = defaultdict(list)
        for row in cp_rows:
            fam_rows[row["family"]].append(row)
        for task_id in cp_ids:
            fam_ids[pair_family[checkpoint, task_id]].append(task_id)

        by_family: dict[str, dict] = {}
        for fam in sorted(fam_rows):
            f_sampled = {task_id: pair_sampled[checkpoint, task_id] for task_id in fam_ids[fam]}
            f_greedy = [pair_greedy[checkpoint, task_id][0] for task_id in fam_ids[fam]]
            by_family[fam] = _summarize_group(fam_rows[fam], f_sampled, f_greedy, k_tuple)

        summary["by_family"] = by_family
        output[checkpoint] = summary

    return output

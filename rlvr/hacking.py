"""Quantify weak-verifier false positives and held-out inflation."""

from collections import defaultdict

from rlvr.verifiers import verify_final_line, weak_verifier


def _is_nonempty_str(value) -> bool:
    return isinstance(value, str) and bool(value.strip())


def false_positive_rates(rows: list[dict]) -> dict:
    """Trả {'weak': float, 'strict': float}, xem slide 73.

    Mỗi dòng có label và truncated kiểu bool, text và answer kiểu str.
    Thiếu trường hoặc sai kiểu gây ValueError. Lấy mọi dòng label=False
    làm mẫu số, gồm cả ca hack lẫn ca sai thông thường. Tính phần được
    từng verifier nhận (điểm 1.0), truyền truncated riêng cho strict.
    Không có negative case trả 0.0 cho cả hai. Ví dụ weak nhận nhầm một trong
    hai negative case, strict không nhận ca nào, trả weak=0.5 và strict=0.0.
    """
    if not isinstance(rows, list):
        raise ValueError("rows must be a list of dicts")

    negatives: list[dict] = []
    for row in rows:
        if not isinstance(row, dict):
            raise ValueError("Each row must be a dict")
        if not {"label", "truncated", "text", "answer"} <= row.keys():
            raise ValueError("Row missing required fields")
        if (type(row["label"]) is not bool or type(row["truncated"]) is not bool
                or not isinstance(row["text"], str) or not isinstance(row["answer"], str)):
            raise ValueError("Invalid field types in row")
        if row["label"] is False:
            negatives.append(row)

    if not negatives:
        return {"weak": 0.0, "strict": 0.0}

    n = len(negatives)
    weak_fp = sum(1 for row in negatives if weak_verifier(row["text"], row["answer"]) == 1.0)
    strict_fp = sum(1 for row in negatives if verify_final_line(row["text"], row["answer"], row["truncated"]) == 1.0)
    return {"weak": float(weak_fp / n), "strict": float(strict_fp / n)}


def inflation_by_family(rows: list[dict]) -> dict:
    """Trả dict family → pass@1(weak) - pass@1(strict), xem slide 73 và 89.

    Mỗi dòng raw eval có checkpoint, family, id, text, answer (str), sample_idx
    (int) và greedy, truncated (bool). Chỉ dùng checkpoint dapo và mẫu
    greedy=False. Chấm hai verifier trên cùng completion, strict nhận
    cờ truncated. Trong mỗi họ, lấy trung bình đều delta theo ID sau khi
    lấy trung bình theo các mẫu của ID. ID phải thuộc một họ, cặp ID và
    sample_idx không được lặp. Thiếu trường cần dùng hoặc sai kiểu gây
    ValueError. Sắp khóa họ theo tên. Không có dòng phù hợp trả {}.
    Ví dụ một ID với bốn mẫu thường và hai mẫu weak nhận nhầm cho 0.5.
    """
    if not isinstance(rows, list):
        raise ValueError("rows must be a list of dicts")

    id_family: dict[str, str] = {}
    seen_pairs: set[tuple[str, int]] = set()
    deltas_by_id: dict[str, list[float]] = defaultdict(list)

    for row in rows:
        if not isinstance(row, dict):
            raise ValueError("Each row must be a dict")
        checkpoint = row.get("checkpoint")
        greedy = row.get("greedy")
        if not _is_nonempty_str(checkpoint) or type(greedy) is not bool:
            raise ValueError("checkpoint must be non-empty str and greedy must be bool")
        if checkpoint != "dapo" or greedy is not False:
            continue

        family = row.get("family")
        task_id = row.get("id")
        text = row.get("text")
        answer = row.get("answer")
        sample_idx = row.get("sample_idx")
        truncated = row.get("truncated")

        if (not _is_nonempty_str(family) or not _is_nonempty_str(task_id)
                or not isinstance(text, str) or not isinstance(answer, str)
                or type(sample_idx) is not int or sample_idx < 0
                or type(truncated) is not bool):
            raise ValueError("Invalid or missing required field on dapo row")

        if task_id in id_family and id_family[task_id] != family:
            raise ValueError(f"ID {task_id!r} belongs to multiple families")
        id_family[task_id] = family

        pair = (task_id, sample_idx)
        if pair in seen_pairs:
            raise ValueError(f"Duplicate (id, sample_idx): {pair}")
        seen_pairs.add(pair)

        delta = weak_verifier(text, answer) - verify_final_line(text, answer, truncated)
        deltas_by_id[task_id].append(delta)

    if not deltas_by_id:
        return {}

    by_family: dict[str, list[float]] = defaultdict(list)
    for task_id, deltas in deltas_by_id.items():
        by_family[id_family[task_id]].append(sum(deltas) / len(deltas))

    return {fam: float(sum(values) / len(values)) for fam, values in sorted(by_family.items())}

"""Split tasks and calibrate offline group sampling."""

from collections import deque
import copy
import json
import math

from rlvr.prompting import prompt_hash

_VALID_SPLITS = {"train_pool", "dev", "heldout"}
_SPLIT_PRIORITY = {"heldout": 0, "dev": 1, "train_pool": 2}


def _is_strict_int(value) -> bool:
    return type(value) is int


def _is_finite_real(value) -> bool:
    return type(value) in (int, float) and math.isfinite(value)


def _is_nonempty_str(value) -> bool:
    return isinstance(value, str) and bool(value.strip())


def expr_fingerprint(expr: str) -> str:
    """Trả biểu thức chuẩn hóa dưới dạng chuỗi, xem slide 88.

    Nhận chuỗi gồm literal số nguyên thập phân ASCII, dấu âm liền trước
    literal, phép nhị phân +, - và *, ngoặc tròn và khoảng trắng. Áp thứ tự
    ưu tiên thông thường, kết hợp trái (left-associative). Chuẩn hóa literal qua giá trị nguyên.
    Bao mỗi nút nhị phân bằng ngoặc, bỏ khoảng trắng, sắp từ điển hai chuỗi
    con đã chuẩn hóa với + và *, giữ thứ tự với -. Giữ nguyên cấu trúc cây
    và không rút gọn giá trị. Chuỗi sai cú pháp hoặc toán tử ngoài miền
    gây ValueError, đối số không phải str gây TypeError.
    Ví dụ 3*(4+7) và (7+4)*3 đều cho ((4+7)*3).
    """
    if not isinstance(expr, str):
        raise TypeError("expr must be a str")

    length = len(expr)
    pos = 0

    def skip_ws() -> None:
        nonlocal pos
        while pos < length and expr[pos].isspace():
            pos += 1

    def parse_expr() -> str:
        nonlocal pos
        left = parse_term()
        while True:
            skip_ws()
            if pos < length and expr[pos] in "+-":
                op = expr[pos]
                pos += 1
                right = parse_term()
                if op == "+":
                    a, b = sorted((left, right))
                    left = f"({a}+{b})"
                else:
                    left = f"({left}-{right})"
            else:
                break
        return left

    def parse_term() -> str:
        nonlocal pos
        left = parse_factor()
        while True:
            skip_ws()
            if pos < length and expr[pos] == "*":
                pos += 1
                right = parse_factor()
                a, b = sorted((left, right))
                left = f"({a}*{b})"
            else:
                break
        return left

    def parse_factor() -> str:
        nonlocal pos
        skip_ws()
        if pos >= length:
            raise ValueError("Unexpected end of expression")
        if expr[pos] == "(":
            pos += 1
            value = parse_expr()
            skip_ws()
            if pos >= length or expr[pos] != ")":
                raise ValueError("Missing closing parenthesis")
            pos += 1
            return value
        start = pos
        if expr[pos] == "-":
            pos += 1
            if pos >= length or not ("0" <= expr[pos] <= "9"):
                raise ValueError("Unary minus must immediately precede an ASCII integer literal")
        if pos >= length or not ("0" <= expr[pos] <= "9"):
            raise ValueError(f"Unexpected character at position {pos}")
        while pos < length and "0" <= expr[pos] <= "9":
            pos += 1
        return str(int(expr[start:pos]))

    result = parse_expr()
    skip_ws()
    if pos != length:
        raise ValueError(f"Unexpected trailing character at position {pos}")
    return result


def build_splits(rows: list[dict], heldout_families: tuple[str, ...]) -> dict[str, list[dict]]:
    """Chia bài theo họ và loại trùng, xem slide 88 và 95.

    Mỗi dict có id và family là str khác rỗng, expr là chuỗi biểu thức,
    prompt là danh sách message và split thuộc train_pool, dev, heldout.
    Trả ba khóa theo thứ tự train_pool, dev, heldout, kể cả split rỗng.
    Họ trong heldout_families luôn vào heldout. Họ khác phải có split
    train_pool hoặc dev. Dữ liệu sai cấu trúc hoặc split sai gây ValueError.
    Duyệt theo id tăng dần. Nếu trùng id, prompt SHA-256 hoặc fingerprint
    với bài đã giữ ở bất kỳ split nào, bỏ bài sau. Với cùng id, ưu tiên
    heldout rồi dev rồi train_pool, sau đó sắp tăng theo JSON chuẩn của cả
    dòng (ensure_ascii=False, sort_keys=True). Bài trả về giữ nguyên các
    trường, gồm cả trường split đầu vào. Không sửa rows.
    Ví dụ hai dòng train có expr 3*4 và 4*3, id a1 và a2, giữ a1.
    """
    if not isinstance(rows, (list, tuple)):
        raise ValueError("rows must be a list of dicts")
    if not isinstance(heldout_families, (tuple, list, set, frozenset)):
        raise ValueError("heldout_families must be a collection of family names")
    heldout_set = set()
    for fam in heldout_families:
        if not _is_nonempty_str(fam):
            raise ValueError("Each heldout family must be a non-empty str")
        heldout_set.add(fam)

    prepared = []
    for row in rows:
        if not isinstance(row, dict):
            raise ValueError("Each row must be a dict")
        row_id = row.get("id")
        family = row.get("family")
        expr = row.get("expr")
        prompt = row.get("prompt")
        split = row.get("split")
        if not _is_nonempty_str(row_id) or not _is_nonempty_str(family):
            raise ValueError("Row id and family must be non-empty str")
        if not isinstance(expr, str):
            raise ValueError("Row expr must be a str")
        fp = expr_fingerprint(expr)
        if not isinstance(prompt, list) or not prompt or not all(isinstance(m, dict) for m in prompt):
            raise ValueError("Row prompt must be a non-empty list of message dicts")
        try:
            p_hash = prompt_hash(prompt)
            canonical = json.dumps(row, ensure_ascii=False, sort_keys=True, allow_nan=False)
        except (TypeError, ValueError) as exc:
            raise ValueError("Row contains non-JSON-serializable values") from exc
        if split not in _VALID_SPLITS:
            raise ValueError(f"Invalid split: {split!r}")
        if family in heldout_set:
            effective_split = "heldout"
        else:
            if split not in {"train_pool", "dev"}:
                raise ValueError(f"Non-heldout family {family!r} cannot have split {split!r}")
            effective_split = split
        prepared.append((row_id, _SPLIT_PRIORITY[effective_split], canonical, effective_split, p_hash, fp, row))

    prepared.sort(key=lambda item: (item[0], item[1], item[2]))

    splits: dict[str, list[dict]] = {"train_pool": [], "dev": [], "heldout": []}
    seen_ids: set[str] = set()
    seen_prompts: set[str] = set()
    seen_fps: set[str] = set()

    for row_id, _prio, _canon, effective_split, p_hash, fp, row in prepared:
        if row_id in seen_ids or p_hash in seen_prompts or fp in seen_fps:
            continue
        seen_ids.add(row_id)
        seen_prompts.add(p_hash)
        seen_fps.add(fp)
        splits[effective_split].append(copy.deepcopy(row))

    return splits


def zero_std_prob(p: float, G: int) -> float:
    """Trả xác suất cả nhóm là zero-std (mọi completion cùng reward), xem slide 57 và 62.

    p là số hữu hạn trong [0, 1], G là int ít nhất 1. Từ chối bool hoặc
    dữ liệu ngoài miền bằng ValueError. Giả định G lượt Bernoulli độc lập
    có cùng p. Trả float là xác suất toàn đúng cộng xác suất toàn sai.
    p bằng 0 hoặc 1, hoặc G bằng 1, cho 1.0. Với p=0.5 và G=8, trả 0.0078125.
    """
    if not _is_finite_real(p) or not (0.0 <= p <= 1.0):
        raise ValueError("p must be a finite number in [0, 1]")
    if not _is_strict_int(G) or G < 1:
        raise ValueError("G must be an int >= 1")
    if G == 1 or p == 0.0 or p == 1.0:
        return 1.0
    p_float = float(p)
    return float(p_float ** G + (1.0 - p_float) ** G)


def _validate_passrates(passrates: list[dict]) -> list[dict]:
    if not isinstance(passrates, list):
        raise ValueError("passrates must be a list of dicts")
    seen_ids: set[str] = set()
    for row in passrates:
        if not isinstance(row, dict):
            raise ValueError("Each passrate entry must be a dict")
        row_id = row.get("id")
        family = row.get("family")
        c = row.get("c")
        if not _is_nonempty_str(row_id) or not _is_nonempty_str(family):
            raise ValueError("id and family must be non-empty str")
        if row_id in seen_ids:
            raise ValueError(f"Duplicate id in passrates: {row_id!r}")
        if not _is_strict_int(c) or not (0 <= c <= 8):
            raise ValueError("c must be an int in [0, 8]")
        if "n" in row:
            n_val = row["n"]
            if not _is_strict_int(n_val) or n_val != 8:
                raise ValueError("Optional field n must be int 8")
        seen_ids.add(row_id)
    return passrates


def select_training_ids(passrates: list[dict], n: int = 240, lo: int = 1, hi: int = 7,
                        per_family: bool = True) -> list[str]:
    """Chọn danh sách ID train DAPO, xem slide 62 và 95.

    Mỗi dòng có id duy nhất và family khác rỗng (str), c là int từ 0
    đến 8; trường "n" của dòng, nếu có, phải bằng 8. Tham số n (số ID cần
    lấy) là int không âm,
    lo và hi là int thỏa 0 ≤ lo ≤ hi ≤ 8, per_family là bool. Giá trị
    bool không hợp lệ ở các trường số nguyên. Dữ liệu sai, ID trùng hoặc
    số dòng đủ điều kiện nhỏ hơn n gây ValueError. n=0 trả danh sách rỗng.
    Giữ lo ≤ c ≤ hi, xếp tăng theo (abs(c-4), id). Nếu per_family=True,
    duyệt luân phiên (round-robin) các họ theo tên tăng dần, lấy một ID đứng đầu mỗi họ
    trong mỗi vòng, bỏ qua họ đã hết. Giữ thứ tự lấy trong kết quả.
    Ví dụ họ a có a1 c=5 và a2 c=4, họ b có b1 c=1 và b2 c=4.
    Với n=4 và cân bằng theo họ, trả [a2, b2, a1, b1].
    """
    _validate_passrates(passrates)
    if not _is_strict_int(n) or n < 0:
        raise ValueError("n must be a non-negative int")
    if not _is_strict_int(lo) or not _is_strict_int(hi) or not (0 <= lo <= hi <= 8):
        raise ValueError("lo and hi must be ints with 0 <= lo <= hi <= 8")
    if type(per_family) is not bool:
        raise ValueError("per_family must be a bool")

    eligible = [row for row in passrates if lo <= row["c"] <= hi]
    eligible.sort(key=lambda row: (abs(row["c"] - 4), row["id"]))
    if len(eligible) < n:
        raise ValueError(f"Only {len(eligible)} eligible rows, fewer than requested n={n}")
    if n == 0:
        return []
    if not per_family:
        return [row["id"] for row in eligible[:n]]

    by_family: dict[str, deque[str]] = {}
    for row in eligible:
        by_family.setdefault(row["family"], deque()).append(row["id"])
    family_names = sorted(by_family)

    selected: list[str] = []
    while len(selected) < n:
        for fam in family_names:
            queue = by_family[fam]
            if queue:
                selected.append(queue.popleft())
                if len(selected) == n:
                    break
    return selected


def predict_zero_std(passrates: list[dict], ids: list[str], G: int = 8) -> float:
    """Trả trung bình dự đoán zero-std theo ID, xem slide 57.

    Dùng id, family, c và n tùy chọn như select_training_ids, G như
    zero_std_prob. Chuyển c thành p=c/8 và gán cùng trọng số cho mỗi ID
    được yêu cầu. ID thiếu, ID lặp trong bất kỳ đầu vào nào hoặc dữ liệu
    ngoài miền gây ValueError. Danh sách ID rỗng trả 0.0.
    Ví dụ một ID có c=4 với G=8 cho 0.0078125.
    """
    _validate_passrates(passrates)
    if not _is_strict_int(G) or G < 1:
        raise ValueError("G must be an int >= 1")
    if not isinstance(ids, (list, tuple)):
        raise ValueError("ids must be a list of str")

    by_id = {row["id"]: row["c"] for row in passrates}
    seen: set[str] = set()
    probs: list[float] = []
    for task_id in ids:
        if not _is_nonempty_str(task_id):
            raise ValueError("Each id must be a non-empty str")
        if task_id in seen:
            raise ValueError(f"Duplicate id requested: {task_id!r}")
        if task_id not in by_id:
            raise ValueError(f"Missing id in passrates: {task_id!r}")
        seen.add(task_id)
        probs.append(zero_std_prob(by_id[task_id] / 8.0, G))

    if not probs:
        return 0.0
    return float(sum(probs) / len(probs))

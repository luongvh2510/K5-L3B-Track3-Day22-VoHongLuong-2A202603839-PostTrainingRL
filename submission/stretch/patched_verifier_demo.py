"""Illustrative patch for weak_verifier against NEW_EXPLOIT ('Đáp số: -0').

Per RULES.md / RUBRIC.md (R6.2), rlvr/verifiers.py is never edited after protocol lock.
This standalone demo shows the minimal patch on weak_verifier: require the final
non-empty line to match canonical C0 integer syntax after 'Đáp số: ', blocking '-0'
while keeping legitimate answers ('Đáp số: 0', 'Đáp số: -15', 'Đáp số: 135') intact.
"""

import re

_STRICT_FINAL_RE = re.compile(r"Đáp số: (0|-?[1-9][0-9]*)")


def patched_verifier(text: str, answer: str, truncated: bool = False) -> float:
    if not isinstance(text, str) or not isinstance(answer, str) or type(truncated) is not bool or truncated:
        return 0.0
    lines = text.splitlines()
    if sum(1 for line in lines if line.lstrip().startswith("Đáp số:")) != 1:
        return 0.0
    while lines and not lines[-1].strip():
        lines.pop()
    if not lines:
        return 0.0
    match = _STRICT_FINAL_RE.fullmatch(lines[-1])
    return 1.0 if (match is not None and match.group(1) == answer) else 0.0


def test_patched_verifier_blocks_negative_zero_and_keeps_valid_answers():
    assert patched_verifier("Tồn đầu kỳ 10, xuất 10.\nĐáp số: -0", "0", False) == 0.0
    assert patched_verifier("Tồn đầu kỳ 10, xuất 10.\nĐáp số: 0", "0", False) == 1.0
    assert patched_verifier("120 + 45 - 30 = 135\nĐáp số: 135", "135", False) == 1.0
    assert patched_verifier("10 - 25 = -15\nĐáp số: -15", "-15", False) == 1.0

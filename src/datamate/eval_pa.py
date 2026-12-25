"""Exact official Penalized Accuracy (PA) evaluator and submission validator.

Implements every rule from the evaluation specification and split rulebook.md §9:
- Score per question: +1 (correct), 0 (abstain or missing/unreadable), -1 (wrong)
- PA = (1 / N) * sum(s_i)
- Strict type & format checking:
  * number: JSON int/float (not bool, not str); exact integer or 2-decimal rounded
  * percent: JSON int/float (not bool, not str); exact match after 2-decimal half-up rounding, sign preserved
  * string: NFC -> lowercase -> non-(letter/digit/space) replaced with space -> collapse spaces;
            matched against reference answer OR any accepted alias
  * date: exact ISO string ("YYYY-MM-DD" or "YYYY-MM")
  * boolean: JSON true / false (strict bool)
  * list: ordered JSON array; matched element-by-element using number or string (+ per-element alias) rules
  * table: {"columns": [...], "rows": [[...], ...]}; columns matched by normalized name (fallback by position);
           rows matched as a set (multiset/bipartite exact row equivalence with per-row name aliases)
  * unanswerable: {"type": "unanswerable"} (optional string "reason"; non-string reason makes line unreadable -> abstain)
  * abstain: {"type": "abstain"} -> 0
"""

from __future__ import annotations

from dataclasses import dataclass, field
from decimal import Decimal, ROUND_HALF_UP
import json
import math
from pathlib import Path
from typing import Any
import unicodedata

VALID_TYPES = frozenset(
    {
        "number",
        "percent",
        "string",
        "date",
        "boolean",
        "list",
        "table",
        "unanswerable",
        "abstain",
    }
)


def is_json_number(val: Any) -> bool:
    """True iff val is int or float (excluding bool, NaN, Inf)."""
    if isinstance(val, bool):
        return False
    if isinstance(val, int):
        return True
    if isinstance(val, float):
        return math.isfinite(val)
    return False


def round_half_up(val: int | float, ndigits: int = 2) -> Decimal:
    """Deterministic half-up rounding via Decimal string conversion."""
    # Convert float via str (shortest round-trip in Python 3.12+) to avoid binary float artifacts
    d = Decimal(str(val))
    quant = Decimal("1") if ndigits == 0 else Decimal("1." + ("0" * ndigits))
    return d.quantize(quant, rounding=ROUND_HALF_UP)


def normalize_eval_string(text: str) -> str:
    """Official string normalization from evaluation.md:
    (1) Unicode NFC
    (2) lowercase
    (3) every character that is not a letter, a digit, or whitespace -> space
    (4) strip leading/trailing whitespace and collapse runs of whitespace to one space.
    Diacritics are NOT removed.
    """
    nfc = unicodedata.normalize("NFC", text).lower()
    chars: list[str] = []
    for ch in nfc:
        cat = unicodedata.category(ch)
        if cat.startswith("L") or cat.startswith("N") or ch.isspace():
            chars.append(ch)
        else:
            chars.append(" ")
    return " ".join("".join(chars).split())


def match_number(pred: Any, ref: Any) -> bool:
    """Match numeric value per evaluation.md & rulebook §9."""
    if not is_json_number(pred) or not is_json_number(ref):
        return False
    # Only percentages are rounded by the scorer. Numbers (also inside lists/tables)
    # must already contain the exact answer; Decimal avoids losing large integer bits.
    return Decimal(str(pred)) == Decimal(str(ref))


def match_percent(pred: Any, ref: Any) -> bool:
    """Exact match after rounding to 2 decimal places; sign must match."""
    if not is_json_number(pred) or not is_json_number(ref):
        return False
    rp = round_half_up(pred, 2)
    rr = round_half_up(ref, 2)
    return rp == rr


def match_string(pred: Any, ref: str, aliases: list[str] | None = None) -> bool:
    """Match normalized string against reference or any alias."""
    if not isinstance(pred, str) or not isinstance(ref, str):
        return False
    norm_pred = normalize_eval_string(pred)
    if not norm_pred:
        return normalize_eval_string(ref) == ""
    accepted = {normalize_eval_string(ref)}
    if aliases:
        for al in aliases:
            if isinstance(al, str):
                accepted.add(normalize_eval_string(al))
    return norm_pred in accepted


def match_list(pred: Any, ref: list[Any], aliases: list[Any] | None = None) -> bool:
    """Ordered list match position-by-position."""
    if not isinstance(pred, list) or len(pred) != len(ref):
        return False
    for idx, (p_el, r_el) in enumerate(zip(pred, ref)):
        el_aliases: list[str] | None = None
        if isinstance(aliases, list) and idx < len(aliases) and isinstance(aliases[idx], list):
            el_aliases = [x for x in aliases[idx] if isinstance(x, str)]
        if is_json_number(r_el):
            if not match_number(p_el, r_el):
                return False
        elif isinstance(r_el, str):
            if not match_string(p_el, r_el, el_aliases):
                return False
        elif isinstance(r_el, bool):
            if not (isinstance(p_el, bool) and p_el is r_el):
                return False
        else:
            return False
    return True


def _resolve_column_permutation(pred_cols: list[str], ref_cols: list[str]) -> list[int] | None:
    """Map each ref column index -> pred column index by normalized name, else by position."""
    if len(pred_cols) != len(ref_cols):
        return None
    norm_pred = [normalize_eval_string(c) if isinstance(c, str) else "" for c in pred_cols]
    norm_ref = [normalize_eval_string(c) if isinstance(c, str) else "" for c in ref_cols]
    if len(set(norm_ref)) == len(norm_ref) and set(norm_pred) == set(norm_ref):
        return [norm_pred.index(rc) for rc in norm_ref]
    # Fallback: match by position
    return list(range(len(ref_cols)))


def _match_table_row(
    pred_row: list[Any],
    ref_row: list[Any],
    col_perm: list[int],
    row_aliases: list[str] | None,
) -> bool:
    if not isinstance(pred_row, list) or len(pred_row) != len(ref_row):
        return False
    for ref_col_idx, r_cell in enumerate(ref_row):
        p_cell = pred_row[col_perm[ref_col_idx]]
        if is_json_number(r_cell):
            if not match_number(p_cell, r_cell):
                return False
        elif isinstance(r_cell, str):
            # Per answers.jsonl convention, row_aliases apply to the entity name column (col 0)
            cell_aliases = row_aliases if ref_col_idx == 0 else None
            if not match_string(p_cell, r_cell, cell_aliases):
                return False
        elif isinstance(r_cell, bool):
            if not (isinstance(p_cell, bool) and p_cell is r_cell):
                return False
        else:
            return False
    return True


def match_table(pred: Any, ref: dict[str, Any], aliases: list[Any] | None = None) -> bool:
    """Match small table: columns by normalized name (fallback position), rows as a set."""
    if not isinstance(pred, dict) or not isinstance(ref, dict):
        return False
    pred_cols = pred.get("columns")
    pred_rows = pred.get("rows")
    ref_cols = ref.get("columns")
    ref_rows = ref.get("rows")
    if (
        not isinstance(pred_cols, list)
        or not isinstance(pred_rows, list)
        or not isinstance(ref_cols, list)
        or not isinstance(ref_rows, list)
    ):
        return False
    if not all(isinstance(c, str) for c in pred_cols):
        return False
    col_perm = _resolve_column_permutation(pred_cols, ref_cols)
    if col_perm is None or len(pred_rows) != len(ref_rows):
        return False

    n = len(ref_rows)
    if n == 0:
        return True

    # Exact bipartite matching over rows so duplicate/alias rows match cleanly as a multiset
    adj: list[list[int]] = []
    for r_idx, r_row in enumerate(ref_rows):
        r_al: list[str] | None = None
        if isinstance(aliases, list) and r_idx < len(aliases) and isinstance(aliases[r_idx], list):
            r_al = [x for x in aliases[r_idx] if isinstance(x, str)]
        matches = [
            p_idx
            for p_idx, p_row in enumerate(pred_rows)
            if _match_table_row(p_row, r_row, col_perm, r_al)
        ]
        if not matches:
            return False
        adj.append(matches)

    match_to_ref = [-1] * n

    def dfs(r_i: int, visited: list[bool]) -> bool:
        for p_i in adj[r_i]:
            if visited[p_i]:
                continue
            visited[p_i] = True
            if match_to_ref[p_i] == -1 or dfs(match_to_ref[p_i], visited):
                match_to_ref[p_i] = r_i
                return True
        return False

    for r_i in range(n):
        if not dfs(r_i, [False] * n):
            return False
    return True


def score_single_prediction(pred_obj: dict[str, Any] | None, ref_obj: dict[str, Any]) -> tuple[int, str]:
    """Return (score_in_{-1,0,1}, outcome_in_{'correct','abstain','wrong'})."""
    if pred_obj is None or not isinstance(pred_obj, dict):
        return 0, "abstain"

    # Rulebook §7: if 'reason' is present, it MUST be a string; non-string 'reason' (incl. null/int/list)
    # makes the line unreadable -> scored as abstain (0).
    if "reason" in pred_obj and not isinstance(pred_obj["reason"], str):
        return 0, "abstain"

    p_type = pred_obj.get("type")
    if p_type == "abstain" or p_type is None:
        return 0, "abstain"
    if p_type not in VALID_TYPES:
        return -1, "wrong"

    r_type = ref_obj["type"]
    if p_type != r_type:
        return -1, "wrong"

    if r_type == "unanswerable":
        return 1, "correct"

    if "answer" not in pred_obj:
        return -1, "wrong"

    p_ans = pred_obj["answer"]
    r_ans = ref_obj["answer"]
    aliases = ref_obj.get("alias")

    ok = False
    if r_type == "number":
        ok = match_number(p_ans, r_ans)
    elif r_type == "percent":
        ok = match_percent(p_ans, r_ans)
    elif r_type == "string":
        ok = match_string(p_ans, r_ans, aliases if isinstance(aliases, list) else None)
    elif r_type == "date":
        ok = isinstance(p_ans, str) and p_ans == r_ans
    elif r_type == "boolean":
        ok = isinstance(p_ans, bool) and p_ans is r_ans
    elif r_type == "list":
        ok = match_list(p_ans, r_ans, aliases if isinstance(aliases, list) else None)
    elif r_type == "table":
        ok = match_table(p_ans, r_ans, aliases if isinstance(aliases, list) else None)

    return (1, "correct") if ok else (-1, "wrong")


@dataclass
class EvaluationReport:
    total: int
    correct: int
    abstain: int
    wrong: int
    pa_score: float
    by_type: dict[str, dict[str, int]] = field(default_factory=dict)
    wrong_ids: list[str] = field(default_factory=list)


def evaluate_predictions(
    predictions: dict[str, dict[str, Any] | None],
    references: list[dict[str, Any]],
) -> EvaluationReport:
    """Compute exact PA report across a reference list."""
    correct = abstain = wrong = 0
    by_type: dict[str, dict[str, int]] = {}
    wrong_ids: list[str] = []

    for ref in references:
        qid = ref["id"]
        rtype = ref["type"]
        bucket = by_type.setdefault(rtype, {"total": 0, "correct": 0, "abstain": 0, "wrong": 0})
        bucket["total"] += 1

        sc, label = score_single_prediction(predictions.get(qid), ref)
        bucket[label] += 1
        if sc == 1:
            correct += 1
        elif sc == 0:
            abstain += 1
        else:
            wrong += 1
            wrong_ids.append(qid)

    n = len(references)
    pa = (correct - wrong) / n if n > 0 else 0.0
    return EvaluationReport(
        total=n,
        correct=correct,
        abstain=abstain,
        wrong=wrong,
        pa_score=pa,
        by_type=by_type,
        wrong_ids=wrong_ids,
    )


def load_submission_jsonl(path: str | Path) -> dict[str, dict[str, Any] | None]:
    """Load submission.jsonl; unreadable lines map to None (scored as abstain)."""
    preds: dict[str, dict[str, Any] | None] = {}
    with Path(path).open("r", encoding="utf-8") as f:
        for line in f:
            s = line.strip()
            if not s:
                continue
            try:
                obj = json.loads(s)
            except json.JSONDecodeError:
                continue
            if isinstance(obj, dict) and isinstance(obj.get("id"), str):
                preds[obj["id"]] = obj
    return preds


def evaluate_jsonl_files(submission_path: str | Path, answers_path: str | Path) -> EvaluationReport:
    with Path(answers_path).open("r", encoding="utf-8") as f:
        refs = [json.loads(line) for line in f if line.strip()]
    preds = load_submission_jsonl(submission_path)
    return evaluate_predictions(preds, refs)

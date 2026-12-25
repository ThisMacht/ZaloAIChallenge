"""Deterministic rulebook §1/§3/§7/§8/§9 ledger operations & strict submission formatter."""

from __future__ import annotations

from datetime import date, datetime
from decimal import Decimal, ROUND_HALF_UP
import math
from typing import Any

import pandas as pd

from datamate.eval_pa import VALID_TYPES, is_json_number


def round_vnd(val: int | float | Decimal) -> int:
    """Rulebook §3 & §9: round money (including money averages) half-up to integer đồng."""
    if isinstance(val, bool):
        raise TypeError("Boolean passed to round_vnd")
    d = val if isinstance(val, Decimal) else Decimal(str(val))
    return int(d.quantize(Decimal("1"), rounding=ROUND_HALF_UP))


def round_2dec(val: int | float | Decimal) -> float:
    """Rulebook §9: round percentages and non-money averages half-up to 2 decimals."""
    if isinstance(val, bool):
        raise TypeError("Boolean passed to round_2dec")
    d = val if isinstance(val, Decimal) else Decimal(str(val))
    return float(d.quantize(Decimal("0.01"), rounding=ROUND_HALF_UP))


def pct_change(curr: int | float | Decimal, prev: int | float | Decimal) -> float | None:
    """Rulebook §1: ((curr - prev) / prev) * 100 rounded half-up to 2 decimals; sign preserved.
    Returns None if prev == 0 (division by zero -> unanswerable if asked for % growth).
    """
    d_curr = curr if isinstance(curr, Decimal) else Decimal(str(curr))
    d_prev = prev if isinstance(prev, Decimal) else Decimal(str(prev))
    if d_prev == 0:
        return None
    pct = ((d_curr - d_prev) * Decimal("100")) / d_prev
    return round_2dec(pct)


def _to_date(d: date | datetime | str) -> date:
    if isinstance(d, datetime):
        return d.date()
    if isinstance(d, date):
        return d
    return date.fromisoformat(str(d).strip()[:10])


def check_date_coverage(
    query_start: date | str,
    query_end: date | str,
    data_min_date: date | str | None,
    data_max_date: date | str | None,
    as_of_date: date | str | None = None,
) -> tuple[bool, str]:
    """Rulebook §7 date-coverage check:
    - Returns (False, reason) if query period lies COMPLETELY outside available shop data
      (or starts strictly after as_of_date, or shop has no dated records <= as_of_date).
    - Returns (True, 'full_coverage' | 'partial_coverage') if at least 1 day overlaps!
    """
    if data_min_date is None or data_max_date is None:
        return False, "no_dated_data_in_shop"

    qs = _to_date(query_start)
    qe = _to_date(query_end)
    dmin = _to_date(data_min_date)
    dmax = _to_date(data_max_date)

    if as_of_date is not None:
        asof = _to_date(as_of_date)
        if qs > asof:
            return False, "query_period_strictly_after_as_of_date"
        if dmin > asof:
            return False, "all_shop_data_after_as_of_date"
        qe = min(qe, asof)
        dmax = min(dmax, asof)

    if qe < qs:
        return False, "empty_query_window"

    if qe < dmin or qs > dmax:
        return False, f"query_window_{qs}_{qe}_completely_outside_data_{dmin}_{dmax}"

    if qs >= dmin and qe <= dmax:
        return True, "full_coverage"
    return True, "partial_coverage"


def _is_blank_cell(v: Any) -> bool:
    if v is None:
        return True
    if isinstance(v, float) and math.isnan(v):
        return True
    if pd.isna(v):
        return True
    if isinstance(v, str) and not v.strip():
        return True
    return False


def ffill_order_groups(
    df: pd.DataFrame,
    anchor_cols: list[str],
    fill_cols: list[str],
) -> pd.DataFrame:
    """Rulebook §8: forward-fill blank continuation cells within multi-line groups.

    A new group starts whenever ANY column in `anchor_cols` is non-blank.
    Rows before the first valid group anchor are left untouched.
    """
    if df.empty or not anchor_cols or not fill_cols:
        return df.copy()

    out = df.copy()
    valid_anchors = [c for c in anchor_cols if c in out.columns]
    valid_fills = [c for c in fill_cols if c in out.columns]
    if not valid_anchors or not valid_fills:
        return out

    n_rows = len(out)
    anchor_arrays = [out[c].tolist() for c in valid_anchors]
    all_arrays = [out[c].tolist() for c in out.columns]

    non_empty_row = [
        not all(_is_blank_cell(all_arrays[col_idx][r]) for col_idx in range(len(all_arrays)))
        for r in range(n_rows)
    ]
    is_new_group = [
        not all(_is_blank_cell(anchor_arrays[a_idx][r]) for a_idx in range(len(anchor_arrays)))
        for r in range(n_rows)
    ]

    for col in valid_fills:
        vals = out[col].tolist()
        new_vals: list[Any] = []
        started = False
        carry: Any = None
        for r in range(n_rows):
            if is_new_group[r]:
                started = True
                carry = None if _is_blank_cell(vals[r]) else vals[r]
                new_vals.append(carry)
            elif started and non_empty_row[r]:
                if not _is_blank_cell(vals[r]):
                    carry = vals[r]
                new_vals.append(carry)
            else:
                new_vals.append(vals[r])
        out[col] = pd.Series(new_vals, index=out.index, dtype=object if any(isinstance(v, str) for v in new_vals if v is not None) else None)

    return out


def dedup_within_order(
    df: pd.DataFrame,
    order_col: str,
    compare_cols: list[str] | None = None,
) -> tuple[pd.DataFrame, int]:
    """Rulebook §8: two rows of the SAME order identical across all cells are an export bug -> count once.
    Rows with blank/missing order_col (orderless logs) or across different orders are NEVER deduplicated.
    """
    if df.empty or order_col not in df.columns:
        return df.copy(), 0

    cols = compare_cols if compare_cols is not None else [c for c in df.columns if not c.startswith("__")]
    if order_col not in cols:
        cols = [order_col, *cols]

    has_order = ~df[order_col].map(_is_blank_cell)
    if not has_order.any():
        return df.copy(), 0

    dup_mask = pd.Series(False, index=df.index)
    dup_mask.loc[has_order] = df.loc[has_order, cols].duplicated(keep="first")
    dropped = int(dup_mask.sum())
    if dropped == 0:
        return df.copy(), 0
    return df.loc[~dup_mask].reset_index(drop=True), dropped


def _coerce_python_scalar(val: Any) -> Any:
    """Convert numpy/pandas/Decimal/date scalars to clean JSON-native Python types."""
    if val is None or isinstance(val, bool):
        return val
    # Handle numpy scalars without requiring explicit numpy import check if duck-typed
    if hasattr(val, "item") and callable(val.item) and not isinstance(val, (bytes, bytearray)):
        val = val.item()
    if isinstance(val, bool):
        return val
    if isinstance(val, Decimal):
        return int(val) if val == val.to_integral_value() else float(val)
    if isinstance(val, datetime):
        return val.date().isoformat()
    if isinstance(val, date):
        return val.isoformat()
    if isinstance(val, float):
        if not math.isfinite(val):
            raise ValueError(f"Non-finite float in submission answer: {val}")
        return int(val) if val.is_integer() else val
    return val


def _json_cell(value: Any) -> Any:
    if isinstance(value, (list, tuple)):
        return [_json_cell(item) for item in value]
    if isinstance(value, dict):
        if not all(isinstance(key, str) for key in value):
            raise TypeError("Nested answer keys must be strings")
        return {key: _json_cell(item) for key, item in value.items()}
    value = _coerce_python_scalar(value)
    if value is not None and not isinstance(value, (str, int, float, bool)):
        raise TypeError(f"Unsupported answer cell: {type(value).__name__}")
    return value.strip() if isinstance(value, str) else value


def format_submission_record(
    question_id: str,
    ans_type: str,
    answer: Any = None,
    reason: str | None = None,
) -> dict[str, Any]:
    """Build and strictly validate a submission.jsonl record per rulebook §9 & evaluation.md."""
    if not isinstance(question_id, str) or not question_id.strip():
        raise ValueError(f"Invalid question_id: {question_id!r}")
    if ans_type not in VALID_TYPES:
        raise ValueError(f"Invalid answer type: {ans_type!r}")

    if ans_type == "abstain":
        return {"id": question_id, "type": "abstain"}

    if ans_type == "unanswerable":
        rec: dict[str, Any] = {"id": question_id, "type": "unanswerable"}
        if isinstance(reason, str) and reason.strip():
            rec["reason"] = reason.strip()
        return rec

    val = _coerce_python_scalar(answer)

    if ans_type == "number":
        if not is_json_number(val):
            raise TypeError(f"Expected JSON number for 'number', got {answer!r}")
        if isinstance(val, float) and not val.is_integer():
            val = round_2dec(val)
            if val.is_integer():
                val = int(val)
        return {"id": question_id, "type": "number", "answer": val}

    if ans_type == "percent":
        if not is_json_number(val):
            raise TypeError(f"Expected JSON number for 'percent', got {answer!r}")
        p = round_2dec(val)
        return {"id": question_id, "type": "percent", "answer": int(p) if p.is_integer() else p}

    if ans_type == "boolean":
        if not isinstance(val, bool):
            raise TypeError(f"Expected strict bool for 'boolean', got {answer!r}")
        return {"id": question_id, "type": "boolean", "answer": val}

    if ans_type == "date":
        if not isinstance(val, str):
            raise TypeError(f"Expected ISO date string for 'date', got {answer!r}")
        s = val.strip()
        return {"id": question_id, "type": "date", "answer": s}

    if ans_type == "string":
        if not isinstance(val, str):
            raise TypeError(f"Expected str for 'string', got {answer!r}")
        return {"id": question_id, "type": "string", "answer": val.strip()}

    if ans_type == "list":
        if not isinstance(answer, (list, tuple)):
            raise TypeError(f"Expected list for 'list', got {answer!r}")
        return {"id": question_id, "type": "list", "answer": _json_cell(answer)}

    if ans_type == "table":
        if not isinstance(answer, dict) or "columns" not in answer or "rows" not in answer:
            raise TypeError(f"Expected {{'columns': [...], 'rows': [...]}} for 'table', got {answer!r}")
        cols = [str(c).strip() for c in answer["columns"]]
        rows = []
        for r in answer["rows"]:
            if not isinstance(r, (list, tuple)) or len(r) != len(cols):
                raise ValueError(f"Table row {r!r} length mismatch with columns {cols!r}")
            rows.append(_json_cell(r))
        return {"id": question_id, "type": "table", "answer": {"columns": cols, "rows": rows}}

    raise AssertionError(f"Unhandled type {ans_type}")

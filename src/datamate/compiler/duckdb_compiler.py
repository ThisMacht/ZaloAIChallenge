"""Stage 0 Non-Destructive Universal Tabular Compiler & Business Dossier Generator.

Compiles any `/data/<business_id>` directory (`.xlsx`, `.csv`, `.sqlite`, `README.md`, plus split `calendar.csv`)
into a DuckDB database with:
- Lossless raw columns
- Verified typed shadow columns (`__vnd` BIGINT, `__qty` DOUBLE, `__date` DATE, `__ts` TIMESTAMP,
  `__ffill` VARCHAR/BIGINT, `__order_status` VARCHAR, `__group_id` BIGINT)
- Multi-sheet & multi-file union tables/views
- `_audit_stripped_rows` table preserving all separated mid-sheet/footer subtotals & notes
- Structured LLM-ready Business Schema & Hygiene Dossier (`dossier.md` + `CompiledBusiness` metadata)
"""

from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import dataclass, field
from datetime import date, datetime
from pathlib import Path
import re
import time
from typing import Any
import unicodedata

import duckdb
import pyarrow as pa

from datamate.compiler.csv_sqlite_loader import load_csv_sheet, load_sqlite_sheets
from datamate.compiler.documented_roles import read_documented_roles, roles_for_sheet
from datamate.compiler.xlsx_loader import LoadedSheet, StrippedRowRecord, fix_mojibake_filename, load_xlsx_sheets
from datamate.rt.parsers import (
    normalize_note_as_status,
    normalize_order_status,
    parse_leading_qty_value,
    parse_vn_datetime,
    parse_vn_money,
)

# --- Column Semantic Role Heuristics (strictly for non-destructive shadow column synthesis) ---

_DATE_HDR_RE = re.compile(
    r"(?:ngày|ngay|date|thời\s*gian|thoi\s*gian|giờ|gio|time|created|updated|hạn(?:\s+dùng|\s+thanh\s+toán|\s+trả)?|hsd|exp)",
    re.IGNORECASE,
)
_NON_DATE_HDR_RE = re.compile(
    r"(?:số\s*ngày|so\s*ngay|tuổi\s*nợ|hạn\s*góp\s*\(ngày\)|số\s*kỳ)",
    re.IGNORECASE,
)
_ID_OR_CODE_HDR_RE = re.compile(
    r"(?:^mã\b|^ma_|_id$|^id\b|imei|sđt|sdt|điện\s*thoại|phone|biển\s*số|bien\s*so|mã\s+)",
    re.IGNORECASE,
)
_ORDER_ID_HDR_EXACT = frozenset(
    {
        "mã đơn hàng",
        "ma don hang",
        "mã đơn",
        "ma don",
        "mã hóa đơn",
        "ma hoa don",
        "mã hoá đơn",
        "mã phiếu",
        "ma phieu",
        "số hđ",
        "so hd",
        "so_hd",
        "hđ",
        "hd",
        "order_id",
        "ma_don",
        "ma_hd",
    }
)
_ITEM_NAME_HDR_RE = re.compile(
    r"(?:tên\s*hàng|ten\s*hang|tên\s*sp|ten\s*sp|sản\s*phẩm|san\s*pham|^hàng$|^món$|tên\s*món|mặt\s*hàng|nội\s*dung)",
    re.IGNORECASE,
)
_QTY_HDR_RE = re.compile(
    r"(?:số\s*lượng|so_luong|so\s*luong|^sl$|qty|quantity|tồn|quy\s*đổi|quy_doi)",
    re.IGNORECASE,
)
_MONEY_HDR_RE = re.compile(
    r"(?:tiền|tien|giá|gia|trị\s*giá|tri\s*gia|doanh\s*thu|chi\s*phí|chi\s*phi|công\s*nợ|nợ|^no$"
    r"|đã\s*trả|khách\s*trả|trả\s*trước|tiền\s*trả|góp|bớt|giảm|chiết\s*khấu|voucher|thuế|vat"
    r"|vốn|lãi|phí|thu\s*máy\s*cũ|amount|price|total|cost|^tt$|^đg$|(?:^|[_\s])(?:thu|chi)(?:$|[_\s]))",
    re.IGNORECASE,
)
_STATUS_HDR_EXACT = frozenset(
    {
        "trạng thái",
        "trang thai",
        "status",
        "trạng thái đơn",
        "trang thai don",
        "trạng thái đơn hàng",
        "trang thai don hang",
        "order status",
        "order_status",
        "trạng thái xử lý",
        "trang thai xu ly",
        "tình trạng",
        "tinh trang",
        "ghi chú tt",
        "ghi chu tt",
    }
)
_NOTE_HDR_EXACT = frozenset({"ghi chú", "ghi chu", "note", "notes", "chú thích"})
_IDENTITY_FFILL_HDR_RE = re.compile(
    r"(?:^stt$|mã\s*đơn|mã\s*hóa\s*đơn|mã\s*hoá\s*đơn|mã\s*phiếu|^hđ$|^hd$|ngày|ngay|date"
    r"|khách|khach|^(?:mã|ma)[_\s]*(?:kh|nv)$|customer_id|employee_id"
    r"|sđt|sdt|điện\s*thoại|kênh|kenh|trạng\s*thái|status|ghi\s*chú|nhân\s*viên|thợ)",
    re.IGNORECASE,
)


def slugify_identifier(text: str) -> str:
    """Convert Vietnamese filename/sheetname (including CamelCase) into clean ASCII snake_case SQL identifier."""
    s = unicodedata.normalize("NFC", text).replace("đ", "d").replace("Đ", "D")
    s = unicodedata.normalize("NFKD", s)
    s = "".join(ch for ch in s if not unicodedata.combining(ch))
    # Split CamelCase: 'SoBanHang' -> 'So_Ban_Hang', 'BaoCaoCa' -> 'Bao_Cao_Ca'
    s = re.sub(r"([a-z0-9])([A-Z])", r"\1_\2", s)
    s = re.sub(r"([A-Z]+)([A-Z][a-z])", r"\1_\2", s)
    s = re.sub(r"[^A-Za-z0-9]+", "_", s).strip("_").lower()
    if not s:
        return "tbl"
    if s[0].isdigit():
        s = f"t_{s}"
    return s


def _strip_part_suffix(table_slug: str) -> str:
    """Extract base family prefix from monthly/part file slugs:
    'ban_hang_t10_2025' -> 'ban_hang'
    'so_ban_hang_2026'  -> 'so_ban_hang'
    'chi_tiet_hoa_don_1' -> 'chi_tiet_hoa_don'
    """
    s = re.sub(r"_(?:thang|t)?_?\d{1,2}[_\-]20\d{2}$", "", table_slug)
    s = re.sub(r"_20\d{2}$", "", s)
    s = re.sub(r"_[1-9]\d?$", "", s)
    return s


@dataclass
class CompiledTableInfo:
    table_name: str
    source_files: list[str]
    source_sheets: list[str]
    row_count: int
    raw_columns: list[str]
    shadow_columns: dict[str, str]  # shadow_col -> SQL type + description
    min_date: str | None = None
    max_date: str | None = None
    date_columns: list[str] = field(default_factory=list)
    distinct_statuses: dict[str, int] = field(default_factory=dict)
    stripped_rows_count: int = 0
    dedup_rows_removed: int = 0
    banner_lines: list[str] = field(default_factory=list)
    tags: list[str] = field(default_factory=list)
    sample_rows: list[dict[str, Any]] = field(default_factory=list)
    is_union_view: bool = False
    unioned_into: str | None = None
    documented_column_roles: dict[str, dict[str, object]] = field(default_factory=dict)


@dataclass
class CompiledBusiness:
    business_id: str
    business_dir: Path
    db_path: Path | None
    readme_text: str
    tables: list[CompiledTableInfo]
    stripped_audit_count: int
    global_min_date: str | None
    global_max_date: str | None
    compile_seconds: float
    dossier_markdown: str


def _is_blank(v: Any) -> bool:
    return v is None or (isinstance(v, str) and v.strip() == "")


def _prepare_sheet_columns_and_hygiene(
    sheet: LoadedSheet,
    documented_roles: dict[str, dict[str, object]] | None = None,
) -> tuple[list[list[Any]], int, list[int] | None, dict[str, list[Any]]]:
    """Perform rulebook §8 non-destructive within-order dedup + blank continuation tracking on a single sheet."""
    headers = sheet.headers
    rows = sheet.rows
    n_rows = len(rows)
    n_cols = len(headers)
    if n_rows == 0 or n_cols == 0:
        return rows, 0, None, {}

    hdr_low = [h.lower().strip() for h in headers]
    documented_roles = documented_roles or {}

    # 1. Identify primary order ID column (if any) and item column (if any)
    order_col_idx: int | None = None
    for idx, hl in enumerate(hdr_low):
        if hl in _ORDER_ID_HDR_EXACT or documented_roles.get(headers[idx], {}).get("role") == "order_id":
            order_col_idx = idx
            break
    has_item_col = any(_ITEM_NAME_HDR_RE.search(h) for h in headers)

    # Blank order IDs are continuations of the previous explicit order. Keep raw
    # cells intact and resolve identity before deduplication and metadata filling.
    effective_orders: list[Any] = []
    carry_order: Any = None
    if order_col_idx is not None:
        for row in rows:
            if not _is_blank(row[order_col_idx]):
                carry_order = row[order_col_idx]
            effective_orders.append(carry_order)

    # Rulebook §8: exact duplicate row removal strictly within SAME order on order-item sheets
    dedup_removed = 0
    if order_col_idx is not None and has_item_col:
        seen_keys: set[tuple[Any, ...]] = set()
        kept_rows: list[list[Any]] = []
        kept_orders: list[Any] = []
        for r, ord_val in zip(rows, effective_orders):
            if not _is_blank(ord_val):
                key = (ord_val, *(str(x).strip() if isinstance(x, str) else x for x in r))
                if key in seen_keys:
                    dedup_removed += 1
                    continue
                seen_keys.add(key)
            kept_rows.append(r)
            kept_orders.append(ord_val)
        rows = kept_rows
        effective_orders = kept_orders
        n_rows = len(rows)

    ffill_shadows: dict[str, list[Any]] = {}
    group_ids: list[int] | None = None

    identity_col_indices = [
        i
        for i, h in enumerate(headers)
        if (documented_roles.get(h, {}).get("role") in {"order_status", "order_id"}
            or (_IDENTITY_FFILL_HDR_RE.search(h) and not (_MONEY_HDR_RE.search(h) and "ghi chú" not in h.lower())))
    ]
    if order_col_idx is not None and order_col_idx not in identity_col_indices:
        identity_col_indices.append(order_col_idx)

    if order_col_idx is not None:
        # Check if any identity columns have blanks on rows where order_col_idx is populated
        order_meta_first: dict[Any, dict[int, Any]] = {}
        for r, ov in zip(rows, effective_orders):
            if _is_blank(ov):
                continue
            bucket = order_meta_first.setdefault(ov, {})
            for ci in identity_col_indices:
                if ci == order_col_idx:
                    continue
                if not _is_blank(r[ci]) and ci not in bucket:
                    bucket[ci] = r[ci]

        if any(_is_blank(r[order_col_idx]) and ov is not None for r, ov in zip(rows, effective_orders)):
            ffill_shadows[f"{headers[order_col_idx]}__ffill"] = list(effective_orders)
        for ci in identity_col_indices:
            if ci == order_col_idx:
                continue
            col_name = headers[ci]
            filled_vals = [
                order_meta_first.get(ov, {}).get(ci, r[ci])
                if _is_blank(r[ci]) and not _is_blank(ov)
                else r[ci]
                for r, ov in zip(rows, effective_orders)
            ]
            if any(_is_blank(r[ci]) and not _is_blank(v) for r, v in zip(rows, filled_vals)):
                ffill_shadows[f"{col_name}__ffill"] = filled_vals

    stt_idx = next((i for i, hl in enumerate(hdr_low) if hl == "stt"), None)
    anchor_indices: list[int] = []
    if order_col_idx is not None and any(_is_blank(r[order_col_idx]) for r in rows):
        anchor_indices = [order_col_idx]
    elif stt_idx is not None:
        has_blank_stt = any(_is_blank(r[stt_idx]) for r in rows)
        has_nonblank_stt = any(not _is_blank(r[stt_idx]) for r in rows)
        if has_blank_stt and has_nonblank_stt:
            anchor_indices = [stt_idx]
    elif order_col_idx is None:
        # Check debt/installment style anchor where col 0 (Ngày) + col 1 (Khách) start a group and are blank on continuations
        cand = [i for i in identity_col_indices[:2] if i < n_cols]
        if len(cand) >= 2:
            both_present = sum(1 for r in rows if all(not _is_blank(r[i]) for i in cand))
            both_blank = sum(1 for r in rows if all(_is_blank(r[i]) for i in cand))
            if both_present >= 1 and both_blank >= 1:
                anchor_indices = cand

    if anchor_indices:
        gids: list[int] = []
        gid = 0
        carries: dict[int, Any] = {}
        cols_with_blanks_filled: set[int] = set()
        staged: dict[int, list[Any]] = {ci: [] for ci in identity_col_indices}

        for r in rows:
            is_new = any(not _is_blank(r[ai]) for ai in anchor_indices)
            if is_new:
                gid += 1
                carries = {ci: r[ci] for ci in identity_col_indices if not _is_blank(r[ci])}
                gids.append(gid)
                for ci in identity_col_indices:
                    staged[ci].append(r[ci])
            elif gid >= 1:
                gids.append(gid)
                for ci in identity_col_indices:
                    if not _is_blank(r[ci]):
                        carries[ci] = r[ci]
                        staged[ci].append(r[ci])
                    elif ci in carries:
                        cols_with_blanks_filled.add(ci)
                        staged[ci].append(carries[ci])
                    else:
                        staged[ci].append(r[ci])
            else:
                gids.append(0)
                for ci in identity_col_indices:
                    staged[ci].append(r[ci])

        group_ids = gids
        for ci in sorted(cols_with_blanks_filled):
            ffill_shadows.setdefault(f"{headers[ci]}__ffill", staged[ci])

    return rows, dedup_removed, group_ids, ffill_shadows


def _build_arrow_column_safe(vals: list[Any]) -> pa.Array:
    """Build lossless Arrow array for raw columns even when Excel mixed float + str + datetime in one column."""
    non_null = [v for v in vals if v is not None]
    if not non_null:
        return pa.array([None] * len(vals), type=pa.string())

    has_str = any(isinstance(v, str) for v in non_null)
    has_bool = any(isinstance(v, bool) for v in non_null)
    has_num = any(isinstance(v, (int, float)) and not isinstance(v, bool) for v in non_null)
    has_dt = any(isinstance(v, datetime) for v in non_null)
    has_d = any(isinstance(v, date) and not isinstance(v, datetime) for v in non_null)

    # Pure homogeneous types -> keep native Arrow type!
    type_kinds = sum([has_str, has_bool, has_num, has_dt or has_d])
    if type_kinds == 1:
        if has_str:
            return pa.array(vals, type=pa.string())
        if has_bool:
            return pa.array(vals, type=pa.bool_())
        if has_num:
            if all(isinstance(v, int) or (isinstance(v, float) and v.is_integer()) for v in non_null):
                return pa.array([int(v) if v is not None else None for v in vals], type=pa.int64())
            return pa.array([float(v) if v is not None else None for v in vals], type=pa.float64())
        if has_dt or has_d:
            if has_dt:
                norm_dt = [
                    v if isinstance(v, datetime) else (datetime(v.year, v.month, v.day) if isinstance(v, date) else None)
                    for v in vals
                ]
                return pa.array(norm_dt, type=pa.timestamp("us"))
            return pa.array(vals, type=pa.date32())

    # Mixed raw column -> lossless string representation (typed values live in shadow columns!)
    def _to_lossless_str(v: Any) -> str | None:
        if v is None:
            return None
        if isinstance(v, float) and v.is_integer():
            return str(int(v))
        if isinstance(v, datetime):
            return v.isoformat(sep=" ")
        if isinstance(v, date):
            return v.isoformat()
        return str(v)

    return pa.array([_to_lossless_str(v) for v in vals], type=pa.string())


def _compile_sheet_group_to_duckdb(
    con: duckdb.DuckDBPyConnection,
    table_name: str,
    sheets: list[LoadedSheet],
    documented_roles: dict | None = None,
) -> CompiledTableInfo:
    """Compile 1 or more schema-identical LoadedSheets into a single DuckDB table with shadow columns."""
    headers = sheets[0].headers
    n_cols = len(headers)
    sheet_roles = [roles_for_sheet(documented_roles or {}, sh.source_file, sh.headers) for sh in sheets]
    # Unioned sheets can only share a semantic shadow if their documented roles agree.
    common_roles = {name: hint for name, hint in sheet_roles[0].items()
                    if all(roles.get(name, {}).get("role") == hint["role"] for roles in sheet_roles)}

    all_rows: list[list[Any]] = []
    row_sheet_years: list[int | None] = []
    source_files_col: list[str] = []
    source_sheets_col: list[str] = []
    group_id_col: list[int | None] = []
    has_any_group_id = False
    merged_ffill: dict[str, list[Any]] = defaultdict(list)
    total_dedup = 0
    total_stripped = 0
    banners: list[str] = []
    tags_set: set[str] = set()

    # First pass: collect union of ffill shadow names across sheets
    prepared_per_sheet = []
    all_ffill_names: set[str] = set()
    for sh, roles in zip(sheets, sheet_roles):
        p_rows, dedup_n, gids, ffills = _prepare_sheet_columns_and_hygiene(sh, roles)
        prepared_per_sheet.append((sh, p_rows, gids, ffills))
        total_dedup += dedup_n
        total_stripped += len(sh.stripped_rows)
        all_ffill_names.update(ffills.keys())
        if gids is not None:
            has_any_group_id = True
        for b in sh.banner_lines:
            if b not in banners:
                banners.append(b)
        tags_set.update(sh.tags)

    group_offset = 0
    for sh, p_rows, gids, ffills in prepared_per_sheet:
        m = len(p_rows)
        all_rows.extend(p_rows)
        row_sheet_years.extend([sh.sheet_year] * m)
        source_files_col.extend([sh.source_file] * m)
        source_sheets_col.extend([sh.sheet_name] * m)
        if has_any_group_id:
            if gids is not None:
                shifted = [(g + group_offset) if g > 0 else None for g in gids]
                max_g = max(gids, default=0)
                group_offset += max_g
                group_id_col.extend(shifted)
            else:
                group_id_col.extend([None] * m)

        for fname in sorted(all_ffill_names):
            orig_col = fname[: -len("__ffill")]
            orig_idx = headers.index(orig_col)
            if fname in ffills:
                merged_ffill[fname].extend(ffills[fname])
            else:
                merged_ffill[fname].extend([r[orig_idx] for r in p_rows])

    total_rows = len(all_rows)
    col_lists: list[list[Any]] = [
        [all_rows[r][c] for r in range(total_rows)] for c in range(n_cols)
    ]

    arrow_cols: dict[str, pa.Array] = {}
    shadow_desc: dict[str, str] = {}
    date_cols_found: list[str] = []
    global_min_d: date | None = None
    global_max_d: date | None = None

    # Memoized fast parsers
    money_cache: dict[Any, int | None] = {}
    qty_cache: dict[Any, float | None] = {}

    def _fast_money(v: Any) -> int | None:
        if v is None:
            return None
        try:
            if v in money_cache:
                return money_cache[v]
        except TypeError:
            return parse_vn_money(v)
        res = parse_vn_money(v)
        money_cache[v] = res
        return res

    def _fast_qty(v: Any) -> float | None:
        if v is None:
            return None
        try:
            if v in qty_cache:
                return qty_cache[v]
        except TypeError:
            return parse_leading_qty_value(v)
        res = parse_leading_qty_value(v)
        qty_cache[v] = res
        return res

    status_col_name: str | None = None
    note_col_name: str | None = None

    for c_idx, col_name in enumerate(headers):
        vals = col_lists[c_idx]
        arrow_cols[col_name] = _build_arrow_column_safe(vals)
        hl = col_name.lower().strip()

        role = common_roles.get(col_name, {}).get("role")
        if (hl in _STATUS_HDR_EXACT or role == "order_status") and status_col_name is None:
            status_col_name = col_name
        if hl in _NOTE_HDR_EXACT and note_col_name is None:
            note_col_name = col_name

        # Use ffilled values as source for shadow date/status if ffill was generated for this column!
        effective_vals = merged_ffill.get(f"{col_name}__ffill", vals)
        non_null = [v for v in effective_vals if not _is_blank(v)]
        if not non_null:
            continue

        is_id_like = bool(_ID_OR_CODE_HDR_RE.search(col_name)) or hl == "stt"
        is_crosstab_day_col = "wide_matrix_crosstab" in tags_set and hl.isdigit() and 1 <= int(hl) <= 31
        is_date_hdr = bool(_DATE_HDR_RE.search(col_name)) and not bool(_NON_DATE_HDR_RE.search(col_name))
        has_native_or_str_date = any(
            isinstance(v, (date, datetime))
            or (isinstance(v, str) and parse_vn_datetime(v, default_year=2025, allow_excel_serial=False) is not None)
            for v in non_null[:60]
        )

        # 1. Date / Timestamp Shadow Synthesis
        if (is_date_hdr or has_native_or_str_date) and not is_id_like and not is_crosstab_day_col:
            dt_cache: dict[tuple[Any, int | None], datetime | None] = {}
            parsed_dts: list[datetime | None] = []
            valid_dt_count = 0
            has_time_part = False
            for r_i, v in enumerate(effective_vals):
                if _is_blank(v):
                    parsed_dts.append(None)
                    continue
                yr = row_sheet_years[r_i]
                ck = (v, yr)
                if ck in dt_cache:
                    dt = dt_cache[ck]
                else:
                    dt = parse_vn_datetime(v, default_year=yr, allow_excel_serial=True)
                    dt_cache[ck] = dt
                parsed_dts.append(dt)
                if dt is not None:
                    valid_dt_count += 1
                    if dt.hour or dt.minute or dt.second:
                        has_time_part = True

            if valid_dt_count >= max(1, int(0.5 * len(non_null))):
                d_vals = [dt.date() if dt is not None else None for dt in parsed_dts]
                d_col = f"{col_name}__date"
                arrow_cols[d_col] = pa.array(d_vals, type=pa.date32())
                shadow_desc[d_col] = f"DATE parsed from `{col_name}` ({valid_dt_count}/{len(non_null)})"
                date_cols_found.append(d_col)

                valid_dates_only = [d for d in d_vals if d is not None]
                if valid_dates_only:
                    cmin, cmax = min(valid_dates_only), max(valid_dates_only)
                    # Track business operational coverage from non-expiry dates (avoid 2028 drug expiry skewing shop log max date)
                    if not re.search(r"hạn|hsd|exp", col_name, re.IGNORECASE):
                        if global_min_d is None or cmin < global_min_d:
                            global_min_d = cmin
                        if global_max_d is None or cmax > global_max_d:
                            global_max_d = cmax

                if has_time_part:
                    ts_col = f"{col_name}__ts"
                    arrow_cols[ts_col] = pa.array(parsed_dts, type=pa.timestamp("us"))
                    shadow_desc[ts_col] = f"TIMESTAMP parsed from `{col_name}`"
                continue

        if is_id_like:
            continue

        # 2. Quantity Shadow Synthesis (handles '3 xe 4m3', '2 thùng', '1 409')
        if _QTY_HDR_RE.search(col_name) or role == "quantity":
            q_vals = [_fast_qty(v) for v in effective_vals]
            q_ok = sum(1 for q in q_vals if q is not None)
            if q_ok >= max(1, int(0.6 * len(non_null))):
                q_col = f"{col_name}__qty"
                arrow_cols[q_col] = pa.array(q_vals, type=pa.float64())
                shadow_desc[q_col] = f"DOUBLE quantity parsed from `{col_name}` ({q_ok}/{len(non_null)})"
                continue

        # 3. Money (VND) Shadow Synthesis
        is_money_hdr = bool(_MONEY_HDR_RE.search(col_name))
        sample_strs = [v for v in non_null[:80] if isinstance(v, str)]
        has_dirty_money_str = any(
            any(tok in s.lower() for tok in ("đ", "₫", "tr", "k", ",000", ".000", " 000"))
            for s in sample_strs
        )
        if is_money_hdr or has_dirty_money_str:
            m_vals = [_fast_money(v) for v in effective_vals]
            m_ok = sum(1 for m in m_vals if m is not None)
            if m_ok >= max(1, int(0.5 * len(non_null))):
                m_col = f"{col_name}__vnd"
                arrow_cols[m_col] = pa.array(m_vals, type=pa.int64())
                shadow_desc[m_col] = f"BIGINT VND parsed from `{col_name}` ({m_ok}/{len(non_null)})"

    # Add forward-filled identity shadow columns (`<col>__ffill`)
    for fname in sorted(merged_ffill.keys()):
        arrow_cols[fname] = _build_arrow_column_safe(merged_ffill[fname])
        shadow_desc[fname] = "Group forward-filled identity/metadata (rulebook §8)"

    if has_any_group_id:
        arrow_cols["__group_id"] = pa.array(group_id_col, type=pa.int64())
        shadow_desc["__group_id"] = "BIGINT positional multi-line group ID (rulebook §8)"

    # Synthesize canonical `__order_status` when table has status col OR is a sales/order table with Ghi chú fallback
    distinct_statuses: dict[str, int] = {}
    is_sales_like = any(
        k in table_name for k in ("ban_hang", "don_hang", "hoa_don")
    ) or status_col_name is not None
    if status_col_name is not None or (is_sales_like and note_col_name is not None):
        st_source = (
            merged_ffill.get(f"{status_col_name}__ffill", col_lists[headers.index(status_col_name)])
            if status_col_name is not None
            else None
        )
        nt_source = (
            merged_ffill.get(f"{note_col_name}__ffill", col_lists[headers.index(note_col_name)])
            if note_col_name is not None
            else None
        )
        st_cache: dict[tuple[Any, Any], str] = {}
        canon_st: list[str] = []
        for r_i in range(total_rows):
            sv = st_source[r_i] if st_source is not None else None
            nv = nt_source[r_i] if nt_source is not None else None
            ck = (sv, nv)
            if ck in st_cache:
                cs = st_cache[ck]
            else:
                cs = (
                    normalize_order_status(sv, nv)
                    if status_col_name is not None
                    else normalize_note_as_status(nv)
                )
                st_cache[ck] = cs
            canon_st.append(cs)
        arrow_cols["__order_status"] = pa.array(canon_st, type=pa.string())
        shadow_desc["__order_status"] = (
            f"Canonical status in {{'completed','cancelled','returned','delivering','unknown'}} "
            f"(from `{status_col_name or note_col_name}`)"
        )
        distinct_statuses = dict(Counter(canon_st).most_common())

    if len(sheets) > 1:
        arrow_cols["__source_file"] = pa.array(source_files_col, type=pa.string())
        arrow_cols["__source_sheet"] = pa.array(source_sheets_col, type=pa.string())
        shadow_desc["__source_sheet"] = f"Origin sheet name across {len(sheets)} concatenated sheets"

    arrow_tbl = pa.table(arrow_cols)
    con.register("_tmp_arrow_tbl", arrow_tbl)
    con.execute(f'CREATE OR REPLACE TABLE "{table_name}" AS SELECT * FROM _tmp_arrow_tbl')
    con.unregister("_tmp_arrow_tbl")

    # Extract 2 compact sample rows for the Business Dossier
    sample_rows: list[dict[str, Any]] = []
    for r_i in range(min(2, total_rows)):
        sample_rows.append({col_name: all_rows[r_i][c_i] for c_i, col_name in enumerate(headers)})

    return CompiledTableInfo(
        table_name=table_name,
        source_files=sorted({s.source_file for s in sheets}),
        source_sheets=[s.sheet_name for s in sheets],
        row_count=total_rows,
        raw_columns=headers,
        shadow_columns=shadow_desc,
        min_date=global_min_d.isoformat() if global_min_d else None,
        max_date=global_max_d.isoformat() if global_max_d else None,
        date_columns=date_cols_found,
        distinct_statuses=distinct_statuses,
        stripped_rows_count=total_stripped,
        dedup_rows_removed=total_dedup,
        banner_lines=banners,
        tags=sorted(tags_set),
        sample_rows=sample_rows,
        documented_column_roles=common_roles,
    )


def _render_dossier_markdown(
    business_id: str,
    readme_text: str,
    tables: list[CompiledTableInfo],
    global_min_date: str | None,
    global_max_date: str | None,
    stripped_audit_count: int,
    semantic_column_types: dict[str, dict[str, str]],
) -> str:
    lines: list[str] = [
        f"# Business Dossier: `{business_id}`",
        f"- **Operational Date Coverage**: `{global_min_date or 'N/A'}` .. `{global_max_date or 'N/A'}`",
        f"- **Compiled DuckDB Tables/Views**: `{len(tables)}` (`_audit_stripped_rows`: `{stripped_audit_count}` subtotal/note rows cleanly separated)",
        "",
    ]
    if readme_text.strip():
        lines.extend(["## Business `README.md`", readme_text.strip(), ""])

    lines.append("## Compiled DuckDB Schema & Shadow Columns")
    union_members: dict[str, list[str]] = defaultdict(list)
    for t in tables:
        if t.unioned_into:
            union_members[t.unioned_into].append(t.table_name)

    ordered = [t for t in tables if "semantic_view" in t.tags]
    ordered.extend(t for t in tables if "semantic_view" not in t.tags)
    for t in ordered:
        if t.unioned_into:
            continue
        collapsed = next((tag.split(":", 1)[1] for tag in t.tags if tag.startswith("collapsed:")), None)
        if collapsed or "prompt_collapsed" in t.tags:
            view = collapsed or "v_order_lines"
            lines.append(f"### `{t.table_name}` (TABLE, `{t.row_count:,}` rows — superseded by `{view}`)")
            raw_cols_fmt = ", ".join(f'`"{c}"`' for c in t.raw_columns)
            lines.append(f"- **Raw Columns**: {raw_cols_fmt}")
            if t.documented_column_roles:
                roles = "; ".join(f"`{name}` = {hint['role']} (README.md:{hint['line']})"
                                  for name, hint in t.documented_column_roles.items())
                lines.append(f"- **Documented column roles**: {roles}")
            lines.append("")
            continue
        if "semantic_view" in t.tags:
            kind = "SEMANTIC VIEW"
        elif t.is_union_view:
            kind = "UNION VIEW"
        else:
            kind = "TABLE"
        src = (
            f"{len(set(t.source_files))} files / {len(t.source_sheets)} sheets"
            if (len(set(t.source_files)) > 1 or len(t.source_sheets) > 1)
            else f"`{t.source_files[0]}` (`{t.source_sheets[0]}`)"
        )
        lines.append(f"### `{t.table_name}` ({kind}, `{t.row_count:,}` rows — {src})")
        if t.is_union_view and t.table_name in union_members:
            members = union_members[t.table_name]
            preview = ", ".join(f"`{m}`" for m in members[:6])
            if len(members) > 6:
                preview += f", ... (+{len(members) - 6} more)"
            lines.append(f"- **Unites `{len(members)}` part tables**: {preview}")
        if t.tags:
            lines.append(f"- **Tags**: `{', '.join(t.tags)}`")
        if t.banner_lines:
            lines.append(f"- **Sheet Banners**: {' ; '.join(t.banner_lines[:3])}")
        if t.min_date or t.max_date:
            lines.append(f"- **Date Range**: `{t.min_date}` .. `{t.max_date}` (via `{', '.join(t.date_columns)}`)")
        if t.distinct_statuses:
            st_str = ", ".join(f"`{k}`: {v:,}" for k, v in t.distinct_statuses.items())
            lines.append(f"- **`__order_status`**: {st_str}")
        if t.documented_column_roles:
            roles = "; ".join(f"`{name}` = {hint['role']} (README.md:{hint['line']})"
                              for name, hint in t.documented_column_roles.items())
            lines.append(f"- **Documented column roles**: {roles}")
        if t.stripped_rows_count or t.dedup_rows_removed:
            lines.append(
                f"- **Hygiene Applied**: stripped `{t.stripped_rows_count}` subtotal/note rows; "
                f"removed `{t.dedup_rows_removed}` exact within-order duplicate export rows"
            )
        semantic = "semantic_view" in t.tags
        if semantic:
            types = semantic_column_types[t.table_name]
            columns = ", ".join(f'`"{c}"` ({types[c]})' for c in t.raw_columns)
            lines.append(f"- **Columns (DuckDB types; use exact names)**: {columns}")
            lines.append("- Canonical columns above are already typed; do not append __vnd, __qty, __date or __ts.")
        else:
            raw_cols_fmt = ", ".join(f'`"{c}"`' for c in t.raw_columns)
            lines.append(f"- **Raw Columns**: {raw_cols_fmt}")
        if t.shadow_columns:
            sh_fmt = "; ".join(f'`"{k}"` ({v})' for k, v in t.shadow_columns.items())
            label = "Column notes" if semantic else "Typed Shadow Columns"
            lines.append(f"- **{label}**: {sh_fmt}")
        if t.sample_rows:
            lines.append(f"- **Sample Row 1**: `{t.sample_rows[0]}`")
        lines.append("")
    return "\n".join(lines)


def compile_business(
    business_dir: str | Path,
    *,
    db_path: str | Path | None = None,
    calendar_csv_path: str | Path | None = None,
    keep_connection: bool = False,
    rulebook_text: str | None = None,
    semantic_views_enabled: bool = False,
    semantic_views_scope: str = "all",
) -> tuple[CompiledBusiness, duckdb.DuckDBPyConnection | None]:
    """Compile all tabular files of a single business into DuckDB and generate its Business Dossier."""
    if semantic_views_scope not in ("all", "order_lines"):
        raise ValueError("semantic_views_scope must be all or order_lines")
    t0 = time.perf_counter()
    bdir = Path(business_dir)
    biz_id = bdir.name

    target_db = Path(db_path) if db_path is not None else None
    if target_db is not None:
        target_db.parent.mkdir(parents=True, exist_ok=True)
        if target_db.exists():
            target_db.unlink()
        con = duckdb.connect(str(target_db))
    else:
        con = duckdb.connect(":memory:")

    readme_text = ""
    readme_path = bdir / "README.md"
    if readme_path.exists():
        readme_text = readme_path.read_text(encoding="utf-8", errors="replace")
    documented_roles = read_documented_roles(readme_text)

    # Optional split calendar.csv -> table `_calendar`
    if calendar_csv_path is not None and Path(calendar_csv_path).exists():
        cpath = Path(calendar_csv_path).resolve().as_posix()
        con.execute(
            f"CREATE OR REPLACE TABLE _calendar AS SELECT * FROM read_csv_auto('{cpath}', header=true)"
        )

    # Discover and load all data files deterministically
    data_files = sorted(
        [p for p in bdir.iterdir() if p.is_file() and p.name != "README.md" and not p.name.startswith(".")],
        key=lambda p: fix_mojibake_filename(p.name).lower(),
    )

    used_table_names: set[str] = {"_calendar", "_audit_stripped_rows"}

    def _alloc_name(base: str) -> str:
        cand = base
        k = 2
        while cand in used_table_names:
            cand = f"{base}_{k}"
            k += 1
        used_table_names.add(cand)
        return cand

    compiled_tables: list[CompiledTableInfo] = []
    all_stripped: list[StrippedRowRecord] = []

    for fpath in data_files:
        suf = fpath.suffix.lower()
        disp_stem = slugify_identifier(Path(fix_mojibake_filename(fpath.name)).stem)

        if suf == ".csv":
            sh = load_csv_sheet(fpath)
            if sh is not None:
                all_stripped.extend(sh.stripped_rows)
                tname = _alloc_name(disp_stem)
                compiled_tables.append(_compile_sheet_group_to_duckdb(con, tname, [sh], documented_roles))

        elif suf in (".sqlite", ".db", ".sqlite3"):
            sheets = load_sqlite_sheets(fpath)
            for sh in sheets:
                all_stripped.extend(sh.stripped_rows)
                tname = _alloc_name(slugify_identifier(sh.sheet_name))
                compiled_tables.append(_compile_sheet_group_to_duckdb(con, tname, [sh], documented_roles))

        elif suf == ".xlsx":
            sheets = load_xlsx_sheets(fpath)
            for sh in sheets:
                all_stripped.extend(sh.stripped_rows)
            if not sheets:
                continue
            if len(sheets) == 1:
                tname = _alloc_name(disp_stem)
                compiled_tables.append(_compile_sheet_group_to_duckdb(con, tname, sheets, documented_roles))
            else:
                # Group sheets with identical normalized column schema (separating lookup/summary sheets)
                groups: dict[tuple[tuple[str, ...], bool], list[LoadedSheet]] = defaultdict(list)
                for sh in sheets:
                    is_special = any(t in sh.tags for t in ("lookup_reference", "summary_sheet"))
                    sig = (tuple(h.lower() for h in sh.headers), is_special)
                    groups[sig].append(sh)

                for (_, is_special), grp_sheets in groups.items():
                    if len(grp_sheets) >= 2 and not is_special:
                        tname = _alloc_name(disp_stem)
                        compiled_tables.append(_compile_sheet_group_to_duckdb(con, tname, grp_sheets, documented_roles))
                    else:
                        for sh in grp_sheets:
                            sh_slug = slugify_identifier(sh.sheet_name)
                            base = disp_stem if sh_slug in ("sheet1", disp_stem) else f"{disp_stem}__{sh_slug}"
                            tname = _alloc_name(base)
                            compiled_tables.append(_compile_sheet_group_to_duckdb(con, tname, [sh], documented_roles))

    # Multi-file union VIEW synthesis when >= 2 files in the same stem family share identical raw columns
    family_groups: dict[tuple[str, tuple[str, ...]], list[CompiledTableInfo]] = defaultdict(list)
    for tinfo in compiled_tables:
        fam = _strip_part_suffix(tinfo.table_name)
        family_groups[(fam, tuple(tinfo.raw_columns))].append(tinfo)

    for (fam, _), fam_tables in family_groups.items():
        if len(fam_tables) < 2:
            continue
        # Intersect columns present across all member tables in identical order so UNION ALL BY NAME is exact
        common_cols_set = set(fam_tables[0].raw_columns) | set(fam_tables[0].shadow_columns.keys())
        for ft in fam_tables[1:]:
            common_cols_set &= set(ft.raw_columns) | set(ft.shadow_columns.keys())

        ordered_cols = [
            c
            for c in [*fam_tables[0].raw_columns, *fam_tables[0].shadow_columns.keys()]
            if c in common_cols_set and c not in ("__source_file", "__source_sheet")
        ]
        select_parts: list[str] = []
        for ft in fam_tables:
            proj = ", ".join(f'"{c}"' for c in ordered_cols)
            sfile_lit = ft.source_files[0].replace("'", "''")
            select_parts.append(f"SELECT {proj}, '{sfile_lit}' AS \"__source_file\" FROM \"{ft.table_name}\"")

        view_name = _alloc_name(f"{fam}_all")
        con.execute(f'CREATE OR REPLACE VIEW "{view_name}" AS ' + " UNION ALL ".join(select_parts))
        for ft in fam_tables:
            ft.unioned_into = view_name

        # Aggregate metadata for the union view
        v_dates_min = [ft.min_date for ft in fam_tables if ft.min_date]
        v_dates_max = [ft.max_date for ft in fam_tables if ft.max_date]
        v_status: Counter[str] = Counter()
        for ft in fam_tables:
            v_status.update(ft.distinct_statuses)
        v_shadows = {
            k: v for k, v in fam_tables[0].shadow_columns.items() if k in common_cols_set
        }
        v_shadows["__source_file"] = f"Origin file across {len(fam_tables)} unioned part files"

        compiled_tables.insert(
            0,
            CompiledTableInfo(
                table_name=view_name,
                source_files=[sf for ft in fam_tables for sf in ft.source_files],
                source_sheets=[ss for ft in fam_tables for ss in ft.source_sheets],
                row_count=sum(ft.row_count for ft in fam_tables),
                raw_columns=fam_tables[0].raw_columns,
                shadow_columns=v_shadows,
                min_date=min(v_dates_min) if v_dates_min else None,
                max_date=max(v_dates_max) if v_dates_max else None,
                date_columns=[c for c in fam_tables[0].date_columns if c in common_cols_set],
                distinct_statuses=dict(v_status.most_common()),
                stripped_rows_count=sum(ft.stripped_rows_count for ft in fam_tables),
                dedup_rows_removed=sum(ft.dedup_rows_removed for ft in fam_tables),
                banner_lines=fam_tables[0].banner_lines,
                tags=["multi_file_union_view"],
                sample_rows=fam_tables[0].sample_rows,
                is_union_view=True,
            ),
        )

    if rulebook_text is None:
        rulebook_path = bdir.parent.parent / "rulebook.md"
        rulebook_text = rulebook_path.read_text(encoding="utf-8", errors="replace") if rulebook_path.is_file() else ""
    view_started = time.perf_counter()
    if semantic_views_enabled:
        from datamate.compiler.semantic_views import (
            attach_debt_view, attach_order_line_view, attach_order_view, attach_purchase_view,
            attach_stock_view,
        )
        order_lines = attach_order_line_view(con, compiled_tables, readme_text, rulebook_text)
        if order_lines is not None:
            compiled_tables.append(order_lines)
        if semantic_views_scope == "all":
            orders = attach_order_view(con, compiled_tables, readme_text)
            if orders is not None:
                compiled_tables.append(orders)
            purchases = attach_purchase_view(con, compiled_tables, readme_text)
            if purchases is not None:
                compiled_tables.append(purchases)
            debt = attach_debt_view(con, compiled_tables, readme_text)
            if debt is not None:
                compiled_tables.append(debt)
            stock = attach_stock_view(con, compiled_tables, readme_text)
            if stock is not None:
                compiled_tables.append(stock)

    semantic_view_seconds = time.perf_counter() - view_started if semantic_views_enabled else 0.0

    # Persist stripped subtotal/note rows into `_audit_stripped_rows` so zero information is ever lost!
    audit_tbl = pa.table(
        {
            "source_file": pa.array([r.source_file for r in all_stripped], type=pa.string()),
            "source_sheet": pa.array([r.source_sheet for r in all_stripped], type=pa.string()),
            "row_number_1based": pa.array([r.row_number_1based for r in all_stripped], type=pa.int64()),
            "reason": pa.array([r.reason for r in all_stripped], type=pa.string()),
            "values_joined": pa.array([" | ".join(r.non_empty_values) for r in all_stripped], type=pa.string()),
        }
    )
    con.register("_tmp_audit_tbl", audit_tbl)
    con.execute("CREATE OR REPLACE TABLE _audit_stripped_rows AS SELECT * FROM _tmp_audit_tbl")
    con.unregister("_tmp_audit_tbl")

    # Catalogue creation/birth dates do not establish transaction coverage.
    # Prefer event dates within each table; creation timestamps are a fallback
    # only for a table that actually identifies orders or ledger entries.
    all_mins: list[str] = []
    all_maxs: list[str] = []
    for table in compiled_tables:
        if table.is_union_view:
            continue
        usable = []
        creation_dates = []
        for column in table.date_columns:
            key = slugify_identifier(column.removesuffix("__date"))
            if re.search(r"(?:^|_)(?:han|hsd|exp|expiry|expiration|birth|birthday|dob|ngay_sinh)(?:_|$)", key):
                continue
            if re.search(r"(?:^|_)(?:created|updated|modified|creation|ngay_tao|thoi_gian_tao|ngay_cap_nhat|thoi_gian_cap_nhat|ngay_sua)(?:_|$)", key):
                creation_dates.append(column)
            else:
                usable.append(column)
        if not usable and any(column.lower().strip() in _ORDER_ID_HDR_EXACT for column in table.raw_columns):
            usable = creation_dates
        if not usable:
            continue
        aggregates = []
        for column in usable:
            quoted = column.replace('"', '""')
            aggregates.extend([f'MIN("{quoted}")', f'MAX("{quoted}")'])
        quoted_table = table.table_name.replace('"', '""')
        bounds = con.execute(f'SELECT {", ".join(aggregates)} FROM "{quoted_table}"').fetchone()
        all_mins.extend(value.isoformat() for value in bounds[::2] if value is not None)
        all_maxs.extend(value.isoformat() for value in bounds[1::2] if value is not None)
    g_min = min(all_mins) if all_mins else None
    g_max = max(all_maxs) if all_maxs else None

    dossier_md = _render_dossier_markdown(
        business_id=biz_id,
        readme_text=readme_text,
        tables=compiled_tables,
        global_min_date=g_min,
        global_max_date=g_max,
        stripped_audit_count=len(all_stripped),
        semantic_column_types={
            table.table_name: {
                row[0]: row[1] for row in con.execute(
                    'DESCRIBE "' + table.table_name.replace('"', '""') + '"'
                ).fetchall()
            }
            for table in compiled_tables if "semantic_view" in table.tags
        },
    )

    elapsed = time.perf_counter() - t0
    result = CompiledBusiness(
        business_id=biz_id,
        business_dir=bdir,
        db_path=target_db,
        readme_text=readme_text,
        tables=compiled_tables,
        stripped_audit_count=len(all_stripped),
        global_min_date=g_min,
        global_max_date=g_max,
        compile_seconds=elapsed,
        dossier_markdown=dossier_md,
    )

    result.semantic_view_seconds = semantic_view_seconds
    if not keep_connection:
        con.close()
        return result, None
    return result, con

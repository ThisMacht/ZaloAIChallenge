"""Fast non-destructive Excel (.xlsx) loader using python-calamine + lightweight XML merge/formula support."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import date, datetime
from pathlib import Path
import re
from typing import Any
import unicodedata
import xml.etree.ElementTree as ET
import zipfile

from python_calamine import CalamineWorkbook

from datamate.rt.parsers import extract_year_from_name, parse_vn_date, parse_vn_money

_MOJIBAKE_MARKERS = ("├", "┬", "┼", "═", "║", "╔", "╗", "╚", "╝", "░", "▒", "▓")


def fix_mojibake_filename(name: str) -> str:
    """Recover clean UTF-8 Vietnamese filename in-memory when ZIP lacked UTF-8 flag bit 11."""
    norm = unicodedata.normalize("NFC", name)
    if any(ch in norm for ch in _MOJIBAKE_MARKERS):
        try:
            return unicodedata.normalize("NFC", norm.encode("cp437").decode("utf-8"))
        except (UnicodeEncodeError, UnicodeDecodeError):
            pass
    return norm

_NS_MAIN = "{http://schemas.openxmlformats.org/spreadsheetml/2006/main}"
_NS_REL = "{http://schemas.openxmlformats.org/officeDocument/2006/relationships}"

_CELL_REF_RE = re.compile(r"^([A-Z]+)(\d+)$")
_SUBTOTAL_LABEL_RE = re.compile(
    r"^(?:tổng(?:\s+cộng|\s+tháng|\s+ngày|\s+quý|\s+năm|\s+kỳ|\s+số|\s+tiền|\s+đơn|\s+thu|\s+chi)?"
    r"|cộng(?:\s+ngày|\s+tháng|\s+cả\s+tháng|\s+kỳ|\s+sổ)?"
    r"|subtotal|grand\s+total|total)"
    r"(?:\s*[:\-]?\s*[\d/\-.A-Za-zÀ-ỹ\s]{0,25})?$",
    re.IGNORECASE,
)
_NOTE_FOOTER_RE = re.compile(r"^(?:ghi\s*chú|lưu\s*ý|chú\s*thích)\s*:", re.IGNORECASE)
_ORD_CODE_RE = re.compile(r"^(?:ORD|HD|DH|PN|PX|PT|PC|KH|SP|NV|NCC)\d{3,}$", re.IGNORECASE)


@dataclass
class StrippedRowRecord:
    source_file: str
    source_sheet: str
    row_number_1based: int
    reason: str
    non_empty_values: list[str]


@dataclass
class LoadedSheet:
    source_file: str
    sheet_name: str
    headers: list[str]
    rows: list[list[Any]]
    header_row_1based: int
    sheet_year: int | None
    banner_lines: list[str] = field(default_factory=list)
    stripped_rows: list[StrippedRowRecord] = field(default_factory=list)
    merged_ranges_count: int = 0
    evaluated_formulas_count: int = 0
    tags: list[str] = field(default_factory=list)


def _col_letters_to_idx0(letters: str) -> int:
    idx = 0
    for ch in letters:
        idx = idx * 26 + (ord(ch) - ord("A") + 1)
    return idx - 1


def _parse_cell_ref(ref: str) -> tuple[int, int] | None:
    m = _CELL_REF_RE.match(ref.strip().upper())
    if not m:
        return None
    return int(m.group(2)) - 1, _col_letters_to_idx0(m.group(1))


def _is_empty(v: Any) -> bool:
    if v is None:
        return True
    if isinstance(v, str) and not v.strip():
        return True
    return False


_MERGE_CELL_BYTES_RE = re.compile(rb'<mergeCell\b[^>]*?\bref="([A-Z]+\d+:[A-Z]+\d+)"')
_FORMULA_CELL_BYTES_RE = re.compile(
    rb'<c\b[^>]*?\br="([A-Z]+\d+)"[^>]*>(?:(?!</c>).)*?<f(?:\s[^>]*)?>([^<]+)</f>((?:(?!</c>).)*?)</c>',
    re.DOTALL,
)


def _extract_xlsx_xml_patches(
    xlsx_path: Path,
) -> dict[str, tuple[list[tuple[int, int, int, int]], dict[tuple[int, int], str]]]:
    """Return per-sheet (merge_boxes, uncached_formulas) without building multi-MB ElementTree DOMs."""
    result: dict[str, tuple[list[tuple[int, int, int, int]], dict[tuple[int, int], str]]] = {}
    try:
        with zipfile.ZipFile(xlsx_path, "r") as zf:
            names = set(zf.namelist())
            if "xl/workbook.xml" not in names or "xl/_rels/workbook.xml.rels" not in names:
                return result
            rels_root = ET.fromstring(zf.read("xl/_rels/workbook.xml.rels"))
            rid_to_target: dict[str, str] = {}
            for rel in rels_root:
                rid = rel.attrib.get("Id", "")
                tgt = rel.attrib.get("Target", "").lstrip("/")
                if not tgt.startswith("xl/"):
                    tgt = f"xl/{tgt}"
                rid_to_target[rid] = tgt

            wb_root = ET.fromstring(zf.read("xl/workbook.xml"))
            for sh_el in wb_root.iter(f"{_NS_MAIN}sheet"):
                sh_name = sh_el.attrib.get("name", "")
                rid = sh_el.attrib.get(f"{_NS_REL}id", "")
                xml_path = rid_to_target.get(rid, "")
                if not xml_path or xml_path not in names:
                    continue
                raw_bytes = zf.read(xml_path)
                has_merge = b"<mergeCell" in raw_bytes
                has_formula = b"<f>" in raw_bytes or b"<f " in raw_bytes
                if not has_merge and not has_formula:
                    continue

                merges: list[tuple[int, int, int, int]] = []
                if has_merge:
                    mc_start = raw_bytes.rfind(b"<mergeCells")
                    mc_slice = raw_bytes[mc_start:] if mc_start != -1 else raw_bytes
                    for m_ref in _MERGE_CELL_BYTES_RE.finditer(mc_slice):
                        a, b = m_ref.group(1).decode("ascii").split(":", 1)
                        pa, pb = _parse_cell_ref(a), _parse_cell_ref(b)
                        if pa and pb:
                            merges.append((pa[0], pa[1], pb[0], pb[1]))

                formulas: dict[tuple[int, int], str] = {}
                if has_formula:
                    for m_f in _FORMULA_CELL_BYTES_RE.finditer(raw_bytes):
                        tail = m_f.group(3)
                        if b"<v>" not in tail or b"<v></v>" in tail:
                            pos = _parse_cell_ref(m_f.group(1).decode("ascii"))
                            if pos:
                                formulas[pos] = m_f.group(2).decode("utf-8", errors="replace").strip()
                result[sh_name] = (merges, formulas)
    except (zipfile.BadZipFile, ET.ParseError, KeyError):
        return {}
    return result


def _eval_simple_formula(expr: str, grid: list[list[Any]]) -> float | None:
    """Lightweight evaluator for uncached Excel formulas: SUM(A2:A10) and basic A2*B2 / A2+B2-C2."""
    s = expr.strip().lstrip("=")

    def _cell_num(r0: int, c0: int) -> float:
        if 0 <= r0 < len(grid) and 0 <= c0 < len(grid[r0]):
            v = grid[r0][c0]
            if isinstance(v, (int, float)) and not isinstance(v, bool):
                return float(v)
            m = parse_vn_money(v)
            if m is not None:
                return float(m)
        return 0.0

    m_sum = re.match(r"^SUM\(\s*([A-Z]+\d+)\s*:\s*([A-Z]+\d+)\s*\)$", s, re.IGNORECASE)
    if m_sum:
        p1, p2 = _parse_cell_ref(m_sum.group(1)), _parse_cell_ref(m_sum.group(2))
        if p1 and p2:
            total = 0.0
            for r in range(min(p1[0], p2[0]), max(p1[0], p2[0]) + 1):
                for c in range(min(p1[1], p2[1]), max(p1[1], p2[1]) + 1):
                    total += _cell_num(r, c)
            return total

    # Simple arithmetic over cell refs and numeric constants: e.g. E2*F2 - G2
    if re.match(r"^[\s()+\-*/0-9.A-Za-z]+$", s):
        replaced = re.sub(
            r"\b([A-Za-z]{1,3}\d{1,6})\b",
            lambda m: str(_cell_num(*p)) if (p := _parse_cell_ref(m.group(1))) else "0.0",
            s,
        )
        if re.match(r"^[\s()+\-*/0-9.]+$", replaced):
            try:
                return float(eval(replaced, {"__builtins__": {}}, {}))  # noqa: S307
            except ZeroDivisionError:
                return None
            except Exception:
                return None
    return None


_PERIOD_HDR_STR_RE = re.compile(
    r"^(?:[1-9]|[12]\d|3[01]|20[123]\d|(?:t|tháng|q|quý|ng|ngày)\s*\d{1,2}|"
    r"\d{1,2}[/\-]\d{1,4}|\d{4}[/\-]\d{1,2})$",
    re.IGNORECASE,
)


def _is_period_header_token(val: Any) -> bool:
    """Return True if cell looks like a cross-tab column header (day 1..31, year, T1..T12, DD/MM)."""
    if isinstance(val, bool) or val is None:
        return False
    if isinstance(val, int):
        return (1 <= val <= 31) or (2015 <= val <= 2035)
    if isinstance(val, float):
        if val.is_integer():
            iv = int(val)
            return (1 <= iv <= 31) or (2015 <= iv <= 2035)
        return False
    if isinstance(val, (date, datetime)):
        return True
    if isinstance(val, str):
        return bool(_PERIOD_HDR_STR_RE.match(val.strip()))
    return False


def _format_header_cell(val: Any) -> str:
    if _is_empty(val):
        return ""
    if isinstance(val, float) and val.is_integer():
        return str(int(val))
    if isinstance(val, datetime):
        return val.date().isoformat() if (val.hour == 0 and val.minute == 0 and val.second == 0) else val.isoformat(sep=" ")
    if isinstance(val, date):
        return val.isoformat()
    return str(val).strip()


def _looks_like_data_token(val: Any) -> bool:
    if isinstance(val, (int, float, date, datetime)) and not isinstance(val, bool):
        return True
    if isinstance(val, str):
        s = val.strip()
        if not s:
            return False
        if _ORD_CODE_RE.match(s):
            return True
        if parse_vn_money(s) is not None and any(ch.isdigit() for ch in s):
            # Pure numeric/money cell (not e.g. 'Tháng 1' which has letters)
            return True
        if parse_vn_date(s, allow_excel_serial=False) is not None:
            return True
    return False


def detect_header_row(rows: list[list[Any]], max_scan: int = 10) -> int:
    """Detect 0-based header row index across rows 0..max_scan-1."""
    if not rows:
        return 0
    limit = min(max_scan, len(rows))
    max_non_empty = max(
        (sum(1 for c in rows[r] if not _is_empty(c)) for r in range(min(25, len(rows)))),
        default=1,
    )

    best_idx = 0
    best_score = -1e9
    for r in range(limit):
        row = rows[r]
        non_empty = [c for c in row if not _is_empty(c)]
        if not non_empty:
            continue

        # Single-cell title banners ('SỔ CHI TIẾT BÁN HÀNG') when table has >= 3 cols are NOT headers
        if len(non_empty) == 1 and max_non_empty >= 3:
            continue
        # Two-cell filter metadata banners ('Kỳ báo cáo: toàn bộ | Kênh bán: Tất cả')
        if len(non_empty) <= 2 and max_non_empty >= 5 and any(":" in str(c) for c in non_empty):
            continue

        # Recognize wide cross-tab header rows (e.g. ["Mã NV", "Họ tên", "1", "2", ..., "31"] or DD/MM columns)
        period_cells = [_format_header_cell(c).lower() for c in non_empty if _is_period_header_token(c)]
        first_is_label = isinstance(non_empty[0], str) and not _looks_like_data_token(non_empty[0])
        is_crosstab_hdr = (
            len(non_empty) >= 5
            and first_is_label
            and len(period_cells) >= 4
            and len(set(period_cells)) == len(period_cells)
        )

        if is_crosstab_hdr:
            str_cells = [
                _format_header_cell(c)
                for c in non_empty
                if (isinstance(c, str) and not _looks_like_data_token(c)) or _is_period_header_token(c)
            ]
            data_like_cells = sum(
                1 for c in non_empty if _looks_like_data_token(c) and not _is_period_header_token(c)
            )
        else:
            str_cells = [str(c).strip() for c in non_empty if isinstance(c, str) and not _looks_like_data_token(c)]
            data_like_cells = sum(1 for c in non_empty if _looks_like_data_token(c))

        distinct_strs = len({s.lower() for s in str_cells})
        # Check whether next non-empty row looks like data
        next_has_data = 0
        for nr in range(r + 1, min(r + 5, len(rows))):
            nrow = [c for c in rows[nr] if not _is_empty(c)]
            if not nrow:
                continue
            if any(_looks_like_data_token(c) for c in nrow):
                next_has_data = 1
            break

        score = (
            distinct_strs * 3.0
            + len(non_empty) * 1.5
            - data_like_cells * 6.0
            + next_has_data * 4.0
            - r * 0.15
        )
        if score > best_score:
            best_score = score
            best_idx = r
    return best_idx


def build_clean_headers(rows: list[list[Any]], hdr_idx: int, width: int) -> tuple[list[str], list[str]]:
    """Build unique column names and collect pre-header banner lines."""
    raw_hdr = [
        _format_header_cell(rows[hdr_idx][c]) if c < len(rows[hdr_idx]) and not _is_empty(rows[hdr_idx][c]) else ""
        for c in range(width)
    ]

    banner_lines: list[str] = []
    group_row: list[str] | None = None
    for r in range(hdr_idx):
        non_empty = [str(c).strip() for c in rows[r] if not _is_empty(c)]
        if non_empty:
            banner_lines.append(" | ".join(non_empty))
            if r == hdr_idx - 1 and len(non_empty) >= 2:
                # Forward-fill group row across blank cells
                grp: list[str] = []
                carry = ""
                for c in range(width):
                    val = str(rows[r][c]).strip() if c < len(rows[r]) and not _is_empty(rows[r][c]) else ""
                    if val:
                        carry = val
                    grp.append(carry)
                group_row = grp

    # Fuse group_row ONLY where raw_hdr has duplicates or blank slots
    non_blank_lower = [h.lower() for h in raw_hdr if h]
    has_dups = len(non_blank_lower) != len(set(non_blank_lower))
    dup_names = {x for x in non_blank_lower if non_blank_lower.count(x) > 1}

    fused: list[str] = []
    for c in range(width):
        h = raw_hdr[c]
        g = group_row[c] if group_row else ""
        if not h and g:
            h = g
        elif h and g and has_dups and h.lower() in dup_names and g.lower() != h.lower():
            h = f"{g}_{h}"
        if not h:
            h = f"col_{c + 1}"
        # Collapse internal newlines/spaces in header
        h = " ".join(h.split())
        fused.append(h)

    # Guarantee strict uniqueness
    seen: dict[str, int] = {}
    unique_headers: list[str] = []
    for h in fused:
        key = h.lower()
        if key not in seen:
            seen[key] = 1
            unique_headers.append(h)
        else:
            seen[key] += 1
            unique_headers.append(f"{h}_{seen[key]}")
    return unique_headers, banner_lines


def is_summary_or_note_row(row: list[Any], n_cols: int) -> str | None:
    """Return strip reason ('note_footer' | 'summary_subtotal') if row is a non-data summary/note row."""
    non_empty = [c for c in row if not _is_empty(c)]
    if not non_empty:
        return "blank_row"

    max_sparse = 2 if n_cols >= 4 else 1
    if len(non_empty) > max_sparse:
        return None

    strs = [str(c).strip() for c in non_empty if isinstance(c, str)]
    if any(_NOTE_FOOTER_RE.match(s) for s in strs):
        return "note_footer"

    for s in strs:
        if _SUBTOTAL_LABEL_RE.match(s):
            others = [c for c in non_empty if c is not s and str(c).strip() != s]
            if not others or all(parse_vn_money(o) is not None for o in others):
                return "summary_subtotal"
    return None


def _classify_sheet_tags(sheet_name: str, headers: list[str], n_rows: int) -> list[str]:
    tags: list[str] = []
    sn_low = sheet_name.lower()
    if any(k in sn_low for k in ("ghi tắt", "ghi tat", "viết tắt", "quy đổi", "danh mục")):
        tags.append("lookup_reference")
    if any(k in sn_low for k in ("tổng hợp", "tong hop", "summary", "dashboard")):
        tags.append("summary_sheet")
    # Wide cross-tab check: >= 8 columns where >= 5 headers are integers 1..31 or date/month strings
    day_or_period_cols = sum(
        1
        for h in headers
        if (h.isdigit() and 1 <= int(h) <= 31)
        or re.match(r"^(?:t|tháng|ng|ngày)?\s*\d{1,2}[/\-]\d{2,4}$", h, re.IGNORECASE)
    )
    if len(headers) >= 8 and day_or_period_cols >= 5:
        tags.append("wide_matrix_crosstab")
    if n_rows == 0:
        tags.append("empty_sheet")
    return tags


def load_xlsx_sheets(xlsx_path: str | Path) -> list[LoadedSheet]:
    """Load all sheets from an .xlsx file cleanly and fast."""
    path = Path(xlsx_path)
    display_name = fix_mojibake_filename(path.name)
    wb = CalamineWorkbook.from_path(str(path))
    file_year = extract_year_from_name(Path(display_name).stem)

    # Read grids in Rust (calamine) first; only inspect XML patches for sheets <= 10k rows
    # (large multi-MB POS exports never have uncached formulas, and build_clean_headers already
    # forward-fills group banners without needing XML merge boxes!)
    raw_sheets = [(sh_name, wb.get_sheet_by_name(sh_name).to_python()) for sh_name in wb.sheet_names]
    needs_xml = any(0 < len(r) <= 10000 for _, r in raw_sheets)
    xml_patches = _extract_xlsx_xml_patches(path) if needs_xml else {}

    loaded: list[LoadedSheet] = []
    for sh_name, raw_rows in raw_sheets:
        if not raw_rows:
            continue

        grid = [list(r) for r in raw_rows]
        merges, formulas = xml_patches.get(sh_name, ([], {}))

        # Apply horizontal header merges on top 10 rows so group headers propagate cleanly
        for r1, c1, r2, c2 in merges:
            if r1 == r2 and r1 < 10 and r1 < len(grid):
                while len(grid[r1]) <= c2:
                    grid[r1].append("")
                anchor_val = grid[r1][c1]
                if not _is_empty(anchor_val):
                    for c in range(c1 + 1, c2 + 1):
                        if _is_empty(grid[r1][c]):
                            grid[r1][c] = anchor_val

        eval_count = 0
        for (fr, fc), f_expr in formulas.items():
            if fr < len(grid):
                while len(grid[fr]) <= fc:
                    grid[fr].append(None)
                if _is_empty(grid[fr][fc]):
                    val = _eval_simple_formula(f_expr, grid)
                    if val is not None:
                        grid[fr][fc] = val
                        eval_count += 1

        hdr_idx = detect_header_row(grid)
        width = max((len(r) for r in grid[hdr_idx:]), default=0)
        if width == 0:
            continue
        # Trim completely empty trailing columns across header + data
        while width > 1 and all(_is_empty(r[width - 1]) for r in grid[hdr_idx:] if len(r) >= width):
            width -= 1

        headers, banners = build_clean_headers(grid, hdr_idx, width)
        sh_year = extract_year_from_name(sh_name) or file_year

        data_rows: list[list[Any]] = []
        stripped: list[StrippedRowRecord] = []
        for idx0 in range(hdr_idx + 1, len(grid)):
            padded = [grid[idx0][c] if c < len(grid[idx0]) else None for c in range(width)]
            reason = is_summary_or_note_row(padded, width)
            if reason == "blank_row":
                continue
            if reason is not None:
                stripped.append(
                    StrippedRowRecord(
                        source_file=display_name,
                        source_sheet=sh_name,
                        row_number_1based=idx0 + 1,
                        reason=reason,
                        non_empty_values=[str(c).strip() for c in padded if not _is_empty(c)],
                    )
                )
                continue
            data_rows.append(padded)

        tags = _classify_sheet_tags(sh_name, headers, len(data_rows))
        loaded.append(
            LoadedSheet(
                source_file=display_name,
                sheet_name=sh_name,
                headers=headers,
                rows=data_rows,
                header_row_1based=hdr_idx + 1,
                sheet_year=sh_year,
                banner_lines=banners,
                stripped_rows=stripped,
                merged_ranges_count=len(merges),
                evaluated_formulas_count=eval_count,
                tags=tags,
            )
        )
    return loaded

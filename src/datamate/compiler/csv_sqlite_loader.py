"""Read-only safe CSV & SQLite loaders with BOM/encoding detection and mojibake filename recovery."""

from __future__ import annotations

import csv
from pathlib import Path
import sqlite3
from typing import Any
import unicodedata

from datamate.compiler.xlsx_loader import (
    LoadedSheet,
    StrippedRowRecord,
    build_clean_headers,
    detect_header_row,
    fix_mojibake_filename,
    is_summary_or_note_row,
)
from datamate.rt.parsers import extract_year_from_name


def _read_text_with_fallback(path: Path) -> str:
    raw = path.read_bytes()
    if raw.startswith((b"\xff\xfe", b"\xfe\xff")):
        return raw.decode("utf-16")
    for enc in ("utf-8-sig", "utf-8", "cp1258", "cp1252", "latin-1"):
        try:
            return raw.decode(enc)
        except UnicodeDecodeError:
            continue
    return raw.decode("utf-8", errors="replace")


def _sniff_delimiter(sample: str) -> str:
    try:
        dialect = csv.Sniffer().sniff(sample, delimiters=",;\t|")
        return dialect.delimiter
    except csv.Error:
        first_line = sample.splitlines()[0] if sample else ""
        counts = {d: first_line.count(d) for d in (",", ";", "\t", "|")}
        best = max(counts, key=counts.get)  # type: ignore[arg-type]
        return best if counts[best] > 0 else ","


def load_csv_sheet(csv_path: str | Path) -> LoadedSheet | None:
    """Load a CSV file cleanly into a LoadedSheet."""
    path = Path(csv_path)
    display_name = fix_mojibake_filename(path.name)
    text = _read_text_with_fallback(path)
    if not text.strip():
        return None

    delim = _sniff_delimiter(text[:8192])
    reader = csv.reader(text.splitlines(), delimiter=delim)
    grid: list[list[Any]] = []
    for r in reader:
        # Convert empty strings to None for uniform downstream handling
        grid.append([cell.strip() if cell.strip() != "" else None for cell in r])

    if not grid:
        return None

    hdr_idx = detect_header_row(grid)
    width = max((len(r) for r in grid[hdr_idx:]), default=0)
    if width == 0:
        return None
    while width > 1 and all(
        (len(r) < width or r[width - 1] is None) for r in grid[hdr_idx:]
    ):
        width -= 1

    headers, banners = build_clean_headers(grid, hdr_idx, width)
    file_year = extract_year_from_name(Path(display_name).stem)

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
                    source_sheet="csv",
                    row_number_1based=idx0 + 1,
                    reason=reason,
                    non_empty_values=[str(c) for c in padded if c is not None],
                )
            )
            continue
        data_rows.append(padded)

    return LoadedSheet(
        source_file=display_name,
        sheet_name="csv",
        headers=headers,
        rows=data_rows,
        header_row_1based=hdr_idx + 1,
        sheet_year=file_year,
        banner_lines=banners,
        stripped_rows=stripped,
        tags=["csv_table"],
    )


def _connect_sqlite_readonly(path: Path) -> sqlite3.Connection:
    uri_ro = f"file:{path.resolve().as_posix()}?mode=ro"
    try:
        return sqlite3.connect(uri_ro, uri=True)
    except sqlite3.OperationalError:
        uri_imm = f"file:{path.resolve().as_posix()}?mode=ro&immutable=1"
        return sqlite3.connect(uri_imm, uri=True)


def load_sqlite_sheets(sqlite_path: str | Path) -> list[LoadedSheet]:
    """Load all user tables from a SQLite database without SQLite numeric cast truncation."""
    path = Path(sqlite_path)
    display_name = fix_mojibake_filename(path.name)
    sheets: list[LoadedSheet] = []

    con = _connect_sqlite_readonly(path)
    try:
        cur = con.execute(
            "SELECT name FROM sqlite_master WHERE type='table' AND name NOT LIKE 'sqlite_%' ORDER BY name"
        )
        table_names = [r[0] for r in cur.fetchall()]
        for tbl in table_names:
            col_info = con.execute(f'PRAGMA table_info("{tbl}")').fetchall()
            headers = [str(c[1]).strip() for c in col_info]
            if not headers:
                continue
            raw_rows = con.execute(f'SELECT * FROM "{tbl}"').fetchall()
            rows = [
                [None if (isinstance(v, str) and v.strip() == "") else v for v in r]
                for r in raw_rows
            ]
            sheets.append(
                LoadedSheet(
                    source_file=display_name,
                    sheet_name=tbl,
                    headers=headers,
                    rows=rows,
                    header_row_1based=1,
                    sheet_year=extract_year_from_name(tbl),
                    tags=["sqlite_table"],
                )
            )
    finally:
        con.close()

    return sheets

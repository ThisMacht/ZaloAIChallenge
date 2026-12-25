"""Stage 0 Non-Destructive Universal Tabular Compiler (`datamate.compiler`)."""

from datamate.compiler.csv_sqlite_loader import load_csv_sheet, load_sqlite_sheets
from datamate.compiler.duckdb_compiler import (
    CompiledBusiness,
    CompiledTableInfo,
    compile_business,
    slugify_identifier,
)
from datamate.compiler.xlsx_loader import (
    LoadedSheet,
    StrippedRowRecord,
    fix_mojibake_filename,
    load_xlsx_sheets,
)

__all__ = [
    "CompiledBusiness",
    "CompiledTableInfo",
    "LoadedSheet",
    "StrippedRowRecord",
    "compile_business",
    "fix_mojibake_filename",
    "load_csv_sheet",
    "load_sqlite_sheets",
    "load_xlsx_sheets",
    "slugify_identifier",
]

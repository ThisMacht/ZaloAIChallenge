"""Semantic views built only from README-documented column roles.

ponytail: factors come from a conversion table the README points at, or from a
column the README already calls base quantity. Inline factor lists in the
README (no table, no such column) do not create a view. Upgrade path: parse
those lists into the same uniqueness-checked join.
"""

from __future__ import annotations

import re
import unicodedata
from pathlib import Path

from datamate.compiler.duckdb_compiler import CompiledTableInfo
from datamate.rt.parsers import is_walkin_customer, normalize_customer_key

_CANONICAL = (
    "order_id", "status", "order_date", "product", "product_code", "qty", "unit",
    "base_qty", "base_unit", "unit_price", "base_unit_price", "line_amount",
)


def _fold(text: str) -> str:
    text = unicodedata.normalize("NFC", text).replace("đ", "d").replace("Đ", "D")
    text = unicodedata.normalize("NFKD", text)
    return "".join(ch for ch in text if not unicodedata.combining(ch)).casefold()


def _role(description: str, column: str = "") -> str | None:
    text = _fold(description)
    header = _fold(column)
    if "da doi ra don vi co ban" in text or "quy ra dv le" in text:
        return "base_qty"
    if text.startswith("he so") or text.startswith("ti le quy doi"):
        return "conv_factor"
    if text.startswith("don vi lon") or text.startswith("don vi quy doi"):
        return "conv_unit"
    if text.startswith("don vi co ban"):
        return "base_unit"
    if text.startswith("don vi"):
        return "unit"
    if "so luong nhap" in text and "don vi co ban" in text:
        return "stock_in"
    if "so luong ban" in text and "don vi co ban" in text:
        return "stock_out"
    if "tra lai" in text and "don vi co ban" in text:
        return "stock_return"
    if text.startswith("so lo"):
        return "lot_id"
    if text == "gia von" or text.startswith("gia von mot"):
        return "unit_cost"
    if text.startswith("so luong"):
        return "quantity"
    if text.startswith("don gia") or text.startswith("gia le"):
        return "unit_price"
    if "tong tien phieu" in text:
        return "receipt_amount"
    if text.startswith("tien nhap") or text.startswith("thanh tien"):
        return "line_amount"
    if text.startswith("gia nhap"):
        return "unit_price"
    if text.startswith("ngay nhap") or text.startswith("ngay phieu"):
        return "purchase_date"
    if text.startswith("ngay ban") or text.startswith("ngay dat"):
        return "order_date"
    if text.startswith("gio dat") or text.startswith("thoi diem dat"):
        return "order_ts"
    if text.startswith("ma phieu nhap"):
        return "receipt_id"
    if text.startswith("ma nha cung cap"):
        return "supplier_code"
    if text.startswith("nha cung cap"):
        return "supplier_name"
    if text.startswith("ma don"):
        return "order_id"
    if text.startswith("ma khach"):
        return "customer_code"
    if text.startswith("ma hang") or text.startswith("ma san pham"):
        return "product_code"
    if text.startswith("ten khach"):
        return "customer_name"
    if text.startswith("ten hang") or text.startswith("ten san pham") or text.startswith("ten mon"):
        return "product_name"
    if header in ("ten san pham", "ten hang", "ten mat hang", "ten mon"):
        return "product_name"
    return None


def _sections(readme: str) -> list[dict]:
    sections: list[dict] = []
    current: dict | None = None
    for line in readme.splitlines():
        heading = re.match(r"^\s*#{1,6}\s+(.+)", line)
        if heading:
            title = heading.group(1)
            current = None
            if _fold(title).startswith("cot trong"):
                named = re.search(r"sheet\s+`([^`]+)`", title, re.I)
                sheet = named.group(1) if named else ""
                files = [token for token in re.findall(r"`([^`]+)`", title) if token != sheet]
                current = {"files": files, "sheet": sheet, "columns": {}}
                sections.append(current)
            continue
        column = re.match(r"^\s*[-*]\s+(?:\*\*(.+?)\*\*|`([^`]+)`)\s*:\s*(.+)$", line)
        if current is not None and column:
            name = column.group(1) or column.group(2)
            role = _role(column.group(3), name)
            if role and name not in current["columns"]:
                current["columns"][name] = role
    return [section for section in sections if section["columns"]]


def unmapped_factor_is_one(rulebook: str) -> bool:
    """Require an explicit base-unit definition and a factor of exactly one."""
    text = _fold(rulebook)
    if re.search(r"\b(?:ngoai le|ngoai tru|bai bo|huy bo|khong ap dung|khong con hieu luc)\b",
                 re.sub(r"\s+", " ", text)):
        return False
    clauses = [re.sub(r"\s+", " ", part).strip().rstrip(".")
               for part in re.split(r"[;|\n]", text.replace("**", ""))]
    relevant = [part for part in clauses if ("quy doi" in part or "he so" in part)
                and re.search(r"\b(?:khong|thieu|mac dinh|he so 1)\b", part)]
    for part in relevant:
        definition, _, factor = part.partition(", ")
        subject, _, unit = definition.partition(" la ")
        if factor != "he so 1" or unit not in {"don vi co ban", "don vi goc"}:
            return False
        if not re.fullmatch(r"don vi (?:thieu|khong co) (?:dong )?quy doi(?: nao)?", subject):
            return False
    return bool(relevant)


def _conversion_file(readme: str) -> str | None:
    match = re.search(r"hệ số quy đổi ở (?:bảng\s+)?`([^`]+)`", readme, re.I)
    return match.group(1) if match else None


def _q(name: str) -> str:
    return '"' + name.replace('"', '""') + '"'


def _ref(column: str, alias: str | None = None) -> str:
    quoted = _q(column)
    return f"{alias}.{quoted}" if alias else quoted


def _file_match(table: CompiledTableInfo, filename: str) -> bool:
    wanted = {_fold(Path(filename).name), _fold(Path(filename).stem), _fold(filename)}
    if _fold(table.table_name) in wanted:
        return True
    if any(_fold(Path(source).name) in wanted for source in table.source_files):
        return True
    return any(_fold(sheet) in wanted for sheet in table.source_sheets)


def _section_table(tables: list[CompiledTableInfo], section: dict) -> CompiledTableInfo | None:
    found: list[CompiledTableInfo] = []
    for table in tables:
        if table.unioned_into or "semantic_view" in table.tags:
            continue
        if not any(_file_match(table, name) for name in section["files"]):
            continue
        if section["sheet"] and _fold(section["sheet"]) not in {_fold(sheet) for sheet in table.source_sheets}:
            continue
        if any(column not in table.raw_columns for column in section["columns"]):
            continue
        found.append(table)
    unique = {table.table_name: table for table in found}
    if len(unique) != 1:
        return None
    return next(iter(unique.values()))


def _purchase(table: CompiledTableInfo) -> bool:
    blob = _fold(" ".join([table.table_name, *table.source_files, *table.source_sheets]))
    return "nhap" in blob


def _live_columns(con, table: str) -> list[str]:
    cursor = con.execute(f"SELECT * FROM {_q(table)} LIMIT 0")
    names = [item[0] for item in cursor.description]
    cursor.fetchall()
    return names


def _money(column: str | None, live: set[str], alias: str | None = None) -> str:
    if column and f"{column}__vnd" in live:
        return _ref(f"{column}__vnd", alias)
    return _numeric(column, live, alias)


def _numeric(column: str | None, live: set[str], alias: str | None = None) -> str:
    if not column:
        return "NULL"
    if f"{column}__qty" in live:
        return _ref(f"{column}__qty", alias)
    if f"{column}__vnd" in live:
        return f"CAST({_ref(column + '__vnd', alias)} AS DOUBLE)"
    if column not in live:
        return "NULL"
    return f"TRY_CAST({_ref(column, alias)} AS DOUBLE)"


def _key(column: str, alias: str | None = None) -> str:
    # "Coca  Cola" and "Coca Cola" are one product. Case stays in the stored name.
    text = f"regexp_replace(trim(CAST({_ref(column, alias)} AS VARCHAR)), '\\s+', ' ', 'g')"
    return f"NULLIF(lower({text}), '')"


def _one_space(expr: str) -> str:
    if expr == "NULL":
        return "NULL"
    return f"regexp_replace(trim(CAST({expr} AS VARCHAR)), '\\s+', ' ', 'g')"


def _scalar(con, sql: str):
    # fetchall drains the result. fetchone alone leaves the connection busy,
    # and DuckDBPyRelation.close() closes the whole connection.
    return con.execute(sql).fetchall()[0][0]


def _only(roles: dict[str, str], role: str) -> str | None:
    found = [name for name, kind in roles.items() if kind == role]
    return found[0] if len(found) == 1 else None


def attach_order_line_view(con, tables: list[CompiledTableInfo], readme: str, rulebook: str) -> CompiledTableInfo | None:
    """Create ``v_order_lines`` when product, unit and quantity roles are documented.

    The join key is (product code, sale unit) when both sides have a code,
    otherwise (product name, sale unit). A blank key matches nothing. The view
    is not created when the join would multiply rows, or when a name-only
    conversion would merge two product codes that share a name.
    """
    if any(table.table_name == "v_order_lines" for table in tables):
        return None
    by_table: dict[str, dict[str, str]] = {}
    owners: dict[str, CompiledTableInfo] = {}
    for section in _sections(readme):
        table = _section_table(tables, section)
        if table is None:
            continue
        roles = by_table.setdefault(table.table_name, {})
        for column, role in section["columns"].items():
            previous = roles.get(column)
            roles[column] = role if previous in (None, role) else ""
        owners[table.table_name] = table
    for roles in by_table.values():
        for column, role in list(roles.items()):
            if not role:
                del roles[column]

    pointed = _conversion_file(readme)
    conversion = None
    for name, roles in by_table.items():
        if not (_only(roles, "conv_factor") and _only(roles, "conv_unit")):
            continue
        if not (_only(roles, "product_name") or _only(roles, "product_code")):
            continue
        table = owners[name]
        if pointed and not _file_match(table, pointed):
            continue
        if conversion is not None:
            return None
        conversion = (table, roles)

    sales = None
    for name, roles in by_table.items():
        table = owners[name]
        if _purchase(table) or (conversion and table.table_name == conversion[0].table_name):
            continue
        if not (_only(roles, "quantity") or _only(roles, "base_qty")):
            continue
        if not (_only(roles, "unit") or _only(roles, "base_qty")):
            continue
        if sales is not None:
            return None
        sales = (table, roles)
    if sales is None:
        return None

    sales_table, sales_roles = sales
    sales_live = set(_live_columns(con, sales_table.table_name))
    qty_col = _only(sales_roles, "quantity")
    base_col = _only(sales_roles, "base_qty")
    unit_col = _only(sales_roles, "unit")
    name_col = _only(sales_roles, "product_name")
    code_col = _only(sales_roles, "product_code")
    order_col = _only(sales_roles, "order_id")
    price_col = _only(sales_roles, "unit_price")
    amount_col = _only(sales_roles, "line_amount")
    date_col = _only(sales_roles, "order_date")
    factor_one = unmapped_factor_is_one(rulebook)
    alias = None
    join_sql = ""

    if base_col:
        qty_sql = _numeric(qty_col, sales_live)
        base_sql = _numeric(base_col, sales_live)
        price_sql = _numeric(price_col, sales_live)
        base_price_sql = (
            f"CASE WHEN {base_sql} IS NOT NULL AND {base_sql} <> 0 AND {qty_sql} IS NOT NULL "
            f"THEN {price_sql} * {qty_sql} / {base_sql} ELSE NULL END"
        )
        base_unit_sql = "NULL"
        note = (f"base_qty copied from `{base_col}`; base_unit unknown; base_qty already in base units; "
                "do not filter/group by base_unit or replace it with the sale unit")
        source_sql = f"FROM {_q(sales_table.table_name)}"
        tail = f"{_q(sales_table.table_name)}.*"
    elif conversion and unit_col and qty_col and (name_col or code_col):
        conv_table, conv_roles = conversion
        factor_col = _only(conv_roles, "conv_factor")
        conv_unit = _only(conv_roles, "conv_unit")
        conv_name = _only(conv_roles, "product_name")
        conv_code = _only(conv_roles, "product_code")
        base_unit_col = _only(conv_roles, "base_unit")
        use_code = bool(conv_code and code_col)
        if not use_code and not (conv_name and name_col):
            return None
        if not use_code and code_col and name_col:
            collision = _scalar(
                con,
                f"""
                SELECT COUNT(*) FROM (
                    SELECT {_key(name_col)} AS name_key
                    FROM {_q(sales_table.table_name)}
                    WHERE {_key(code_col)} IS NOT NULL AND {_key(name_col)} IS NOT NULL
                    GROUP BY 1
                    HAVING COUNT(DISTINCT {_key(code_col)}) > 1
                )
                """,
            )
            if collision:
                return None
        left_product = code_col if use_code else name_col
        right_product = conv_code if use_code else conv_name
        if use_code and _scalar(con, f"""
            SELECT COUNT(*) FROM (
                SELECT code FROM (
                    SELECT {_key(code_col)} AS code, trim(CAST({_ref(code_col)} AS VARCHAR)) AS raw_code
                    FROM {_q(sales_table.table_name)}
                    UNION ALL
                    SELECT {_key(conv_code)}, trim(CAST({_ref(conv_code)} AS VARCHAR))
                    FROM {_q(conv_table.table_name)}
                ) WHERE code IS NOT NULL GROUP BY code HAVING COUNT(DISTINCT raw_code) > 1
            )
        """):
            return None
        duplicate = _scalar(
            con,
            f"""
            SELECT COALESCE(MAX(n), 0) FROM (
                SELECT COUNT(*) AS n
                FROM {_q(conv_table.table_name)}
                WHERE {_key(right_product)} IS NOT NULL AND {_key(conv_unit)} IS NOT NULL
                GROUP BY {_key(right_product)}, {_key(conv_unit)}
            )
            """,
        )
        if duplicate > 1:
            return None
        conv_live = set(_live_columns(con, conv_table.table_name))
        # Invalid factors are conflicting evidence, not missing base-unit mappings.
        if _scalar(con, f"SELECT COUNT(*) FROM {_q(conv_table.table_name)} WHERE "
                   f"{_numeric(factor_col, conv_live)} IS NULL OR {_numeric(factor_col, conv_live)} <= 0 "
                   f"OR NOT isfinite({_numeric(factor_col, conv_live)})"):
            return None
        if base_unit_col and _scalar(con, f"""
            SELECT COUNT(*) FROM (
                SELECT {_key(right_product)} FROM {_q(conv_table.table_name)}
                WHERE {_key(right_product)} IS NOT NULL
                GROUP BY 1 HAVING COUNT(DISTINCT {_key(base_unit_col)}) > 1
            )
        """):
            return None
        alias = "s"
        qty_sql = _numeric(qty_col, sales_live, alias)
        price_sql = _numeric(price_col, sales_live, alias)
        fallback = "1" if factor_one else "NULL"
        base_sql = (
            f"CASE WHEN c.factor IS NOT NULL AND c.factor <> 0 THEN {qty_sql} * c.factor "
            f"ELSE {qty_sql} * {fallback} END"
        )
        if factor_one:
            base_price_sql = (
                f"CASE WHEN c.factor IS NOT NULL AND c.factor <> 0 THEN {price_sql} / c.factor "
                f"WHEN c.factor IS NULL THEN {price_sql} ELSE NULL END"
            )
        else:
            base_price_sql = (
                f"CASE WHEN c.factor IS NOT NULL AND c.factor <> 0 THEN {price_sql} / c.factor ELSE NULL END"
            )
        base_unit_expr = _ref(base_unit_col) if base_unit_col else "CAST(NULL AS VARCHAR)"
        # A unit with no conversion row is the base unit when the active rulebook says so.
        unmapped_unit = (
            f"CASE WHEN c.factor IS NULL THEN {_ref(unit_col, alias)} END" if factor_one else "CAST(NULL AS VARCHAR)"
        )
        if base_unit_col:
            base_unit_sql = f"COALESCE(c.base_unit, u.base_unit, {unmapped_unit})"
        else:
            base_unit_sql = f"COALESCE(c.base_unit, {unmapped_unit})"
        product_base = ""
        if base_unit_col:
            product_base = f"""
            LEFT JOIN (
                SELECT {_key(right_product)} AS product_key,
                       MIN({base_unit_expr}) AS base_unit
                FROM {_q(conv_table.table_name)}
                WHERE {_key(right_product)} IS NOT NULL AND {base_unit_expr} IS NOT NULL
                GROUP BY 1
                HAVING COUNT(DISTINCT {_key(base_unit_col)}) = 1
            ) AS u
              ON {_key(left_product, alias)} = u.product_key
            """
        join_sql = f"""
            LEFT JOIN (
                SELECT {_key(right_product)} AS product_key,
                       {_key(conv_unit)} AS unit_key,
                       {_numeric(factor_col, conv_live)} AS factor,
                       {base_unit_expr} AS base_unit
                FROM {_q(conv_table.table_name)}
            ) AS c
              ON {_key(left_product, alias)} = c.product_key
             AND {_key(unit_col, alias)} = c.unit_key
            {product_base}
        """
        # An unmapped sale unit cannot silently inherit a different documented base unit.
        # Validate each product/unit pair once rather than repeating joins for every sale.
        if base_unit_col and _scalar(con, f"""
            SELECT COUNT(*) FROM (
                SELECT DISTINCT {_q(left_product)}, {_q(unit_col)} FROM {_q(sales_table.table_name)}
            ) AS s {join_sql}
            WHERE c.factor IS NULL AND u.base_unit IS NOT NULL
              AND {_key(unit_col, alias)} IS DISTINCT FROM {_key('base_unit', 'u')}
        """):
            return None
        note = (
            f"base_qty = qty * factor from `{conv_table.table_name}` on "
            f"{'code' if use_code else 'name'} + unit; unmapped factor {fallback}"
        )
        source_sql = f"FROM {_q(sales_table.table_name)} AS s {join_sql}"
        tail = ", ".join(_ref(column, alias) for column in _live_columns(con, sales_table.table_name))
    else:
        return None

    def ident(column: str | None) -> str:
        if not column:
            return "NULL"
        return _ref(column, alias)

    clock = _only(sales_roles, "order_ts")
    if clock and f"{clock}__ts" in sales_live:
        order_ts_sql = _ref(f"{clock}__ts", alias)
    elif date_col and f"{date_col}__ts" in sales_live:
        order_ts_sql = _ref(f"{date_col}__ts", alias)
    else:
        order_ts_sql = "CAST(NULL AS TIMESTAMP)"

    if order_col and f"{order_col}__ffill" in sales_live:
        raw_id = _ref(order_col, alias)
        filled_id = _ref(f"{order_col}__ffill", alias)
        order_id_sql = f"COALESCE(NULLIF(trim(CAST({raw_id} AS VARCHAR)), ''), CAST({filled_id} AS VARCHAR))"
    else:
        order_id_sql = ident(order_col)

    sql = f"""
        CREATE OR REPLACE VIEW v_order_lines AS
        SELECT
            {order_id_sql} AS order_id,
            {_one_space(ident(name_col))} AS product,
            {ident(code_col)} AS product_code,
            {qty_sql} AS qty,
            {ident(unit_col)} AS unit,
            {base_sql} AS base_qty,
            {base_unit_sql} AS base_unit,
            {price_sql} AS unit_price,
            {base_price_sql} AS base_unit_price,
            {_money(amount_col, sales_live, alias)} AS line_amount,
            {(_ref("__order_status", alias) if "__order_status" in sales_live else "NULL")} AS status,
            {(_ref(f"{date_col}__date", alias) if date_col and f"{date_col}__date" in sales_live else "NULL")} AS order_date,
            {order_ts_sql} AS order_ts,
            {tail}
        {source_sql}
    """
    con.execute(sql).fetchall()
    count = _scalar(con, "SELECT COUNT(*) FROM v_order_lines")
    if count != sales_table.row_count:
        con.execute("DROP VIEW IF EXISTS v_order_lines").fetchall()
        return None
    sales_table.tags.append("prompt_collapsed")
    return CompiledTableInfo(
        table_name="v_order_lines",
        source_files=list(sales_table.source_files),
        source_sheets=list(sales_table.source_sheets),
        row_count=count,
        raw_columns=list(_CANONICAL) + ["order_ts"],
        shadow_columns={
            "base_qty": note,
            "order_id": "One row per order line; order_id may repeat or be NULL. COUNT(*) counts lines.",
            "order_date": (
                "DATE; use order_date directly; do not append __date"
                if date_col and f"{date_col}__date" in sales_live
                else "NULL; no documented typed order date; do not append __date"
            ),
            "order_ts": "TIMESTAMP; use order_ts directly; do not append __ts; NULL when no documented timestamp is available",
        },
        date_columns=["order_date"] if date_col and f"{date_col}__date" in sales_live else [],
        tags=["semantic_view"],
        is_union_view=True,
    )


def _text_or_none(val):
    if val is None:
        return None
    text = str(val).strip()
    return text or None


def _customer_key(code, name, has_code):
    """Code wins when the shop has a customer-code column, so one name can be two customers."""
    if has_code:
        code = _text_or_none(code)
        if code is None or is_walkin_customer(code):
            return None
        return code
    return normalize_customer_key(name)


def _is_walkin(code, name, has_code):
    if has_code:
        return bool(is_walkin_customer(_text_or_none(code)))
    return bool(is_walkin_customer(name if _text_or_none(name) else None))


def _register_customer_udfs(con) -> None:
    for name in ("dm_customer_key", "dm_is_walkin"):
        try:
            con.remove_function(name)
        except Exception:
            pass
    con.create_function(
        "dm_customer_key", _customer_key, return_type="VARCHAR", null_handling="special",
    )
    con.create_function(
        "dm_is_walkin", _is_walkin, return_type="BOOLEAN", null_handling="special",
    )


def _persist_customer_relation(con, name: str) -> None:
    # Python UDFs are connection-local; executor workers reopen the compiled file.
    temporary = "_materialized_" + name
    con.execute(f"CREATE TABLE {_q(temporary)} AS SELECT * FROM {_q(name)}").fetchall()
    con.execute(f"DROP VIEW {_q(name)}").fetchall()
    con.execute(f"ALTER TABLE {_q(temporary)} RENAME TO {_q(name)}").fetchall()


def _filled_text(column: str, live: set[str]) -> str:
    raw = f"NULLIF(trim(CAST({_ref(column)} AS VARCHAR)), '')"
    filled = f"{column}__ffill"
    if filled not in live:
        return raw
    return f"COALESCE({raw}, NULLIF(trim(CAST({_ref(filled)} AS VARCHAR)), ''))"


def _sales_roles(tables: list[CompiledTableInfo], readme: str, sales_name: str) -> dict[str, str]:
    roles: dict[str, str] = {}
    for section in _sections(readme):
        table = _section_table(tables, section)
        if table is None or table.table_name != sales_name:
            continue
        for column, role in section["columns"].items():
            previous = roles.get(column)
            roles[column] = role if previous in (None, role) else ""
    return {column: role for column, role in roles.items() if role}


def attach_order_view(con, tables: list[CompiledTableInfo], readme: str) -> CompiledTableInfo | None:
    """One row per order. ``is_walk_in`` comes from ``is_walkin_customer``.

    A shop with a customer-code column keeps that code as ``customer_key``.
    There is no ``eligible`` column: who counts is the question's rule, not the view.
    The view is skipped when one order carries two statuses, dates, names, or codes.
    """
    if any(table.table_name == "v_orders" for table in tables):
        return None
    lines = next((table for table in tables if table.table_name == "v_order_lines"), None)
    sales = next((table for table in tables if "prompt_collapsed" in table.tags), None)
    if lines is None or sales is None:
        return None
    roles = _sales_roles(tables, readme, sales.table_name)
    name_col = _only(roles, "customer_name")
    code_cols = [column for column, role in roles.items() if role == "customer_code"]
    if len(code_cols) > 1 or (name_col is None and not code_cols):
        return None
    code_col = code_cols[0] if code_cols else None
    live = set(_live_columns(con, "v_order_lines"))
    if (name_col and name_col not in live) or (code_col and code_col not in live):
        return None
    name_sql = _filled_text(name_col, live) if name_col else "CAST(NULL AS VARCHAR)"
    code_sql = _filled_text(code_col, live) if code_col else "CAST(NULL AS VARCHAR)"
    ts_sql = _ref("order_ts") if "order_ts" in live else "CAST(NULL AS TIMESTAMP)"
    has_code = "TRUE" if code_col else "FALSE"
    if _scalar(con, "SELECT COUNT(*) FROM v_order_lines WHERE order_id IS NULL OR trim(CAST(order_id AS VARCHAR)) = ''"):
        return None
    conflict = _scalar(
        con,
        f"""
        SELECT COALESCE(MAX(n), 0) FROM (
            SELECT GREATEST(
                COUNT(DISTINCT status),
                COUNT(DISTINCT order_date),
                COUNT(DISTINCT {name_sql}),
                COUNT(DISTINCT {code_sql})
            ) AS n
            FROM v_order_lines
            WHERE order_id IS NOT NULL AND trim(CAST(order_id AS VARCHAR)) <> ''
            GROUP BY order_id
        )
        """,
    )
    if conflict > 1:
        return None
    _register_customer_udfs(con)
    con.execute(
        f"""
        CREATE OR REPLACE VIEW v_orders AS
        SELECT
            order_id,
            MIN(order_date) AS order_date,
            CASE WHEN COUNT(DISTINCT {ts_sql}) <= 1 THEN MIN({ts_sql}) END AS order_ts,
            MIN(status) AS status,
            MIN({name_sql}) AS customer_name,
            dm_customer_key(MIN({code_sql}), MIN({name_sql}), {has_code}) AS customer_key,
            dm_is_walkin(MIN({code_sql}), MIN({name_sql}), {has_code}) AS is_walk_in
        FROM v_order_lines
        WHERE order_id IS NOT NULL AND trim(CAST(order_id AS VARCHAR)) <> ''
        GROUP BY order_id
        """
    ).fetchall()
    _persist_customer_relation(con, "v_orders")
    count = _scalar(con, "SELECT COUNT(*) FROM v_orders")
    if not count:
        con.execute("DROP TABLE IF EXISTS v_orders").fetchall()
        return None
    return CompiledTableInfo(
        table_name="v_orders",
        source_files=list(lines.source_files),
        source_sheets=list(lines.source_sheets),
        row_count=count,
        raw_columns=["order_id", "order_date", "order_ts", "status", "customer_name", "customer_key", "is_walk_in"],
        shadow_columns={"customer_key": "customer code when the shop has one, else the normalized name"},
        tags=["semantic_view"],
        is_union_view=False,
    )


def _role_tables(tables: list[CompiledTableInfo], readme: str):
    by_table: dict[str, dict[str, str]] = {}
    owners: dict[str, CompiledTableInfo] = {}
    for section in _sections(readme):
        table = _section_table(tables, section)
        if table is None:
            continue
        roles = by_table.setdefault(table.table_name, {})
        for column, role in section["columns"].items():
            previous = roles.get(column)
            roles[column] = role if previous in (None, role) else ""
        owners[table.table_name] = table
    for roles in by_table.values():
        for column, role in list(roles.items()):
            if not role:
                del roles[column]
    return by_table, owners


_HEADER_ROLES = {
    "ma nhap hang": "receipt_id",
    "ma phieu": "receipt_id",
    "so phieu": "receipt_id",
    "ma ncc": "supplier_code",
    "can tra ncc": "receipt_amount",
    "don gia": "unit_price",
    "gia nhap": "unit_price",
    "dvt": "unit",
    "so luong": "quantity",
    "sl nhap": "quantity",
    "ma hang": "product_code",
    "ten hang": "product_name",
    "ten mat hang": "product_name",
    "ten san pham": "product_name",
}


def _header_roles(table: CompiledTableInfo) -> dict[str, str]:
    roles: dict[str, str] = {}
    taken: set[str] = set()
    for column in table.raw_columns:
        role = _HEADER_ROLES.get(_fold(column))
        if not role:
            continue
        if role in taken:
            roles = {name: kind for name, kind in roles.items() if kind != role}
            taken.discard(role)
            continue
        roles[column] = role
        taken.add(role)
    return roles


def _lone_date(live: set[str]) -> str | None:
    cols = [
        name[:-len("__date")] for name in live
        if name.endswith("__date") and "han" not in _fold(name) and "hsd" not in _fold(name)
    ]
    return cols[0] if len(cols) == 1 else None


def _debt_date(live: set[str]) -> str | None:
    """The sale or payment date. A creation timestamp is not the age of the debt."""
    cols = [
        name[:-len("__date")] for name in live
        if name.endswith("__date") and "han" not in _fold(name) and "hsd" not in _fold(name)
    ]
    plain = [name for name in cols if "tao" not in _fold(name)]
    chosen = plain or cols
    return chosen[0] if len(chosen) == 1 else None


def _purchase_line(roles: dict[str, str]) -> bool:
    return bool(
        _only(roles, "receipt_id")
        and (_only(roles, "product_name") or _only(roles, "product_code"))
        and (_only(roles, "quantity") or _only(roles, "stock_in") or _only(roles, "line_amount"))
    )


def _dated(column: str | None, live: set[str], alias: str | None) -> str | None:
    if not column or f"{column}__date" not in live:
        return None
    return _ref(f"{column}__date", alias)


def _filled_id(column: str, live: set[str], alias: str) -> str:
    raw = f"NULLIF(trim(CAST({_ref(column, alias)} AS VARCHAR)), '')"
    filled = f"{column}__ffill"
    if filled not in live:
        return raw
    return f"COALESCE({raw}, NULLIF(trim(CAST({_ref(filled, alias)} AS VARCHAR)), ''))"


def attach_purchase_view(con, tables: list[CompiledTableInfo], readme: str) -> CompiledTableInfo | None:
    """One row per purchase line, with the receipt date taken from the header.

    The header join runs only when each receipt id is on one header row. A line
    expiry date is not the receipt date. No ``eligible`` column.
    """
    if any(table.table_name == "v_purchases" for table in tables):
        return None
    by_table, owners = _role_tables(tables, readme)
    for table in tables:
        if "semantic_view" in table.tags or table.unioned_into:
            continue
        owners.setdefault(table.table_name, table)
        roles = by_table.setdefault(table.table_name, {})
        for column, role in _header_roles(table).items():
            roles.setdefault(column, role)
    for name, roles in by_table.items():
        if _only(roles, "purchase_date") or name not in owners:
            continue
        if not _purchase(owners[name]):
            continue
        lone = _lone_date(set(_live_columns(con, name)))
        if lone and lone not in roles:
            roles[lone] = "purchase_date"
    lines = [owners[name] for name, roles in by_table.items() if _purchase(owners[name]) and _purchase_line(roles)]
    if len(lines) != 1:
        return None
    line = lines[0]
    roles = by_table[line.table_name]
    live = set(_live_columns(con, line.table_name))
    code_col = _only(roles, "product_code")
    name_col = _only(roles, "product_name")
    header = None
    if not _only(roles, "purchase_date"):
        headers = [
            owners[name] for name, other in by_table.items()
            if name != line.table_name and _purchase(owners[name])
            and _only(other, "receipt_id") and _only(other, "purchase_date") and not _purchase_line(other)
        ]
        if len(headers) != 1:
            return None
        header = headers[0]
        header_roles = by_table[header.table_name]
        header_live = set(_live_columns(con, header.table_name))
        duplicate = _scalar(
            con,
            f"""
            SELECT COALESCE(MAX(n), 0) FROM (
                SELECT COUNT(*) AS n FROM {_q(header.table_name)}
                WHERE {_key(_only(header_roles, "receipt_id"))} IS NOT NULL
                GROUP BY {_key(_only(header_roles, "receipt_id"))}
            )
            """,
        )
        if duplicate > 1:
            return None
    else:
        header_roles, header_live = roles, live
    date_sql = _dated(
        _only(header_roles, "purchase_date"),
        header_live,
        "h" if header else None,
    )
    if date_sql is None:
        return None
    alias = "p"
    status_live = header_live if header else live
    status_alias = "h" if header and "__order_status" in header_live else (alias if "__order_status" in live else None)
    status_sql = _ref("__order_status", status_alias) if status_alias else "NULL"
    amount_roles = header_roles if header and _only(header_roles, "receipt_amount") else roles
    amount_live = header_live if amount_roles is header_roles else live
    amount_alias = "h" if header and amount_roles is header_roles else alias
    catalogs = [
        owners[name] for name, other in by_table.items()
        if name != line.table_name and not _purchase(owners[name])
        and "prompt_collapsed" not in owners[name].tags
        and _only(other, "product_code") and _only(other, "product_name")
    ]
    if len(catalogs) > 1:
        def _catalog_rank(table: CompiledTableInfo) -> int:
            blob = _fold(" ".join([table.table_name, *table.source_files]))
            if "ton" in blob:
                return 0
            if "san pham" in blob or "danh muc" in blob:
                return 2
            return 1
        best = max(_catalog_rank(table) for table in catalogs)
        catalogs = [table for table in catalogs if _catalog_rank(table) == best]
    catalog_sql = ""
    if name_col:
        product_sql = _one_space(_ref(name_col, alias))
    elif code_col and len(catalogs) == 1:
        catalog = catalogs[0]
        catalog_roles = by_table[catalog.table_name]
        catalog_name = _only(catalog_roles, "product_name")
        catalog_code = _only(catalog_roles, "product_code")
        product_sql = _one_space("n.product")
        catalog_sql = f"""
            LEFT JOIN (
                SELECT {_key(catalog_code)} AS product_key,
                       MIN({_ref(catalog_name)}) AS product
                FROM {_q(catalog.table_name)}
                WHERE {_key(catalog_code)} IS NOT NULL
                GROUP BY 1
                HAVING COUNT(DISTINCT {_key(catalog_name)}) = 1
            ) AS n ON {_key(code_col, alias)} = n.product_key
        """
    else:
        product_sql = "NULL"
    supplier_roles = header_roles if header else roles
    supplier_live_alias = "h" if header else None
    code_sql = _ref(_only(supplier_roles, "supplier_code"), supplier_live_alias) if _only(supplier_roles, "supplier_code") else "NULL"
    supplier_name_col = _only(supplier_roles, "supplier_name")
    supplier_sql = _one_space(_ref(supplier_name_col, supplier_live_alias)) if supplier_name_col else "NULL"
    join_sql = ""
    if header:
        header_id = _only(header_roles, "receipt_id")
        join_sql = f"""
            LEFT JOIN {_q(header.table_name)} AS h
              ON {_filled_id(_only(roles, "receipt_id"), live, alias)} = {_filled_id(header_id, header_live, "h")}
        """
    sql = f"""
        CREATE OR REPLACE VIEW v_purchases AS
        SELECT
            {_filled_id(_only(roles, "receipt_id"), live, alias)} AS receipt_id,
            {date_sql} AS receipt_date,
            {status_sql} AS status,
            {code_sql} AS supplier_code,
            {supplier_sql} AS supplier_name,
            {product_sql} AS product,
            {_ref(code_col, alias) if code_col else "NULL"} AS product_code,
            {_numeric(_only(roles, "quantity") or _only(roles, "stock_in"), live, alias)} AS qty,
            {_ref(_only(roles, "unit"), alias) if _only(roles, "unit") else "NULL"} AS unit,
            {_money(_only(roles, "unit_price"), live, alias)} AS unit_price,
            {_money(_only(roles, "line_amount"), live, alias)} AS line_amount,
            {_money(_only(amount_roles, "receipt_amount"), amount_live, amount_alias)} AS receipt_amount
        FROM {_q(line.table_name)} AS {alias}
        {join_sql}
        {catalog_sql}
    """
    con.execute(sql).fetchall()
    count = _scalar(con, "SELECT COUNT(*) FROM v_purchases")
    if count != line.row_count:
        con.execute("DROP VIEW IF EXISTS v_purchases").fetchall()
        return None
    line.tags.append("collapsed:v_purchases")
    if header is not None:
        header.tags.append("collapsed:v_purchases")
    return CompiledTableInfo(
        table_name="v_purchases",
        source_files=list(line.source_files),
        source_sheets=list(line.source_sheets),
        row_count=count,
        raw_columns=[
            "receipt_id", "receipt_date", "status", "supplier_code", "supplier_name",
            "product", "product_code", "qty", "unit", "unit_price", "line_amount", "receipt_amount",
        ],
        shadow_columns={"receipt_date": "header date" if header else "line date"},
        tags=["semantic_view"],
        is_union_view=True,
    )


_ORDER_ID_HEADERS = {"ma don", "ma don hang", "ma hoa don"}


def _named_column(table: CompiledTableInfo, name: str) -> str | None:
    wanted = _fold(name)
    found = [column for column in table.raw_columns if _fold(column) == wanted]
    return found[0] if len(found) == 1 else None


def _order_id_column(table: CompiledTableInfo) -> str | None:
    found = [column for column in table.raw_columns if _fold(column) in _ORDER_ID_HEADERS]
    return found[0] if len(found) == 1 else None


def _debt_names(readme: str) -> tuple[str, str] | None:
    """Only accept a payment ledger when the documented row represents one payment."""
    for clause in re.split(r"[:;,.|\n]", _fold(readme)):
        event, _, grain = " ".join(clause.split()).partition(" la ")
        if grain not in {"mot dong", "1 dong"}:
            continue
        if re.fullmatch(r"moi lan (?:khach )?tra tien cho (?:mot|1) don", event):
            break
    else:
        return None
    parts = re.split(r"\*\*([^*]+)\*\*", readme)
    payment = total = None
    for index in range(1, len(parts), 2):
        after = _fold(parts[index + 1] if index + 1 < len(parts) else "")
        if "tra lan" in after and payment is None:
            payment = parts[index].strip()
        if "phai tra" in after and total is None:
            total = parts[index].strip()
    if not payment or not total:
        return None
    return payment, total


def attach_debt_view(con, tables: list[CompiledTableInfo], readme: str) -> CompiledTableInfo | None:
    """One charge per order plus one row per payment, dated.

    A remaining-balance snapshot is not a history, so it does not create the view.
    The order id on the header must be unique or the payments would fan out.
    """
    if any(table.table_name == "v_debt_events" for table in tables):
        return None
    names = _debt_names(readme)
    if names is None:
        return None
    payment_name, total_name = names
    usable = [table for table in tables if "semantic_view" not in table.tags and not table.unioned_into]
    payments = [table for table in usable if _named_column(table, payment_name) and _order_id_column(table)]
    headers = [table for table in usable if _named_column(table, total_name) and _order_id_column(table)]
    if len(payments) != 1 or len(headers) != 1 or payments[0].table_name == headers[0].table_name:
        return None
    pay, header = payments[0], headers[0]
    pay_live = set(_live_columns(con, pay.table_name))
    header_live = set(_live_columns(con, header.table_name))
    pay_date = _debt_date(pay_live)
    order_date = _debt_date(header_live)
    pay_id = _order_id_column(pay)
    header_id = _order_id_column(header)
    if not pay_date or not order_date or not pay_id or not header_id:
        return None
    duplicate = _scalar(
        con,
        f"""
        SELECT COALESCE(MAX(n), 0) FROM (
            SELECT COUNT(*) AS n FROM {_q(header.table_name)}
            WHERE {_key(header_id)} IS NOT NULL
            GROUP BY {_key(header_id)}
        )
        """,
    )
    if duplicate > 1:
        return None
    method = next((column for column in header.raw_columns if _fold(column) == "phuong thuc thanh toan"), None)
    customer = next((column for column in header.raw_columns if _fold(column) in {"khach hang", "ten khach hang", "khach"}), None)
    code = next((column for column in header.raw_columns if _fold(column) in {"ma kh", "ma khach", "ma khach hang"}), None)
    status_sql = _ref("__order_status", "h") if "__order_status" in header_live else "NULL"
    has_code = "TRUE" if code else "FALSE"
    code_sql = _filled_id(code, header_live, "h") if code else "CAST(NULL AS VARCHAR)"
    name_sql = _filled_id(customer, header_live, "h") if customer else "CAST(NULL AS VARCHAR)"
    _register_customer_udfs(con)
    sql = f"""
        CREATE OR REPLACE VIEW v_debt_events AS
        SELECT * FROM (
            SELECT
                'charge' AS kind,
                {_ref(f"{order_date}__date", "h")} AS event_date,
                {_filled_id(header_id, header_live, "h")} AS order_id,
                {_money(_named_column(header, total_name), header_live, "h")} AS amount,
                {_ref(f"{order_date}__date", "h")} AS order_date,
                {_money(_named_column(header, total_name), header_live, "h")} AS order_total,
                {_ref(method, "h") if method else "NULL"} AS order_method,
                {status_sql} AS status,
                {name_sql} AS customer_name,
                dm_customer_key({code_sql}, {name_sql}, {has_code}) AS customer_key,
                dm_is_walkin({code_sql}, {name_sql}, {has_code}) AS is_walk_in
            FROM {_q(header.table_name)} AS h
            WHERE {_key(header_id, "h")} IS NOT NULL
            UNION ALL
            SELECT
                'payment' AS kind,
                {_ref(f"{pay_date}__date", "p")} AS event_date,
                {_filled_id(pay_id, pay_live, "p")} AS order_id,
                {_money(_named_column(pay, payment_name), pay_live, "p")} AS amount,
                {_ref(f"{order_date}__date", "h")} AS order_date,
                {_money(_named_column(header, total_name), header_live, "h")} AS order_total,
                {_ref(method, "h") if method else "NULL"} AS order_method,
                {status_sql} AS status,
                {name_sql} AS customer_name,
                dm_customer_key({code_sql}, {name_sql}, {has_code}) AS customer_key,
                dm_is_walkin({code_sql}, {name_sql}, {has_code}) AS is_walk_in
            FROM {_q(pay.table_name)} AS p
            LEFT JOIN {_q(header.table_name)} AS h
              ON {_key(pay_id, "p")} = {_key(header_id, "h")}
        )
    """
    con.execute(sql).fetchall()
    count = _scalar(con, "SELECT COUNT(*) FROM v_debt_events")
    pay_rows = _scalar(con, f"SELECT COUNT(*) FROM {_q(pay.table_name)}")
    header_rows = _scalar(con, f"SELECT COUNT(*) FROM {_q(header.table_name)} WHERE {_key(header_id)} IS NOT NULL")
    if count != pay_rows + header_rows:
        con.execute("DROP VIEW IF EXISTS v_debt_events").fetchall()
        return None
    _persist_customer_relation(con, "v_debt_events")
    pay.tags.append("collapsed:v_debt_events")
    return CompiledTableInfo(
        table_name="v_debt_events",
        source_files=list(pay.source_files),
        source_sheets=list(pay.source_sheets),
        row_count=count,
        raw_columns=[
            "kind", "event_date", "order_id", "amount", "order_date", "order_total",
            "order_method", "status", "customer_name", "customer_key", "is_walk_in",
        ],
        shadow_columns={"kind": "charge on the order date, payment on the day it was paid"},
        tags=["semantic_view"],
        is_union_view=False,
    )


def _with_roles(by_table, owners, needed: set[str]) -> list[CompiledTableInfo]:
    found = []
    for name, roles in by_table.items():
        if all(_only(roles, role) for role in needed):
            found.append(owners[name])
    return found


def _open_status(live: set[str], alias: str) -> str:
    if "__order_status" not in live:
        return "TRUE"
    return f"{_ref('__order_status', alias)} IS DISTINCT FROM 'cancelled'"


def _catalog_table(candidates: list[CompiledTableInfo]) -> CompiledTableInfo | None:
    if len(candidates) == 1:
        return candidates[0]
    named = [
        table for table in candidates
        if "san pham" in _fold(" ".join([table.table_name, *table.source_files, *table.source_sheets])).replace("_", " ")
    ]
    return named[0] if len(named) == 1 else None


def attach_stock_view(con, tables: list[CompiledTableInfo], readme: str) -> CompiledTableInfo | None:
    """Receipt, sale, and return quantities in the base unit, one row per movement.

    The closing-balance column is a snapshot, so it is not a source. A return has no
    date of its own; it keeps the order date.
    ponytail: return date = order date. Upgrade when a return-date column exists.
    """
    if any(table.table_name == "v_stock_moves" for table in tables):
        return None
    by_table, owners = _role_tables(tables, readme)
    inbound = _with_roles(by_table, owners, {"stock_in", "lot_id", "product_code", "receipt_id"})
    outbound = _with_roles(by_table, owners, {"stock_out", "stock_return", "lot_id", "order_id"})
    if len(inbound) != 1 or len(outbound) != 1:
        return None
    lines, sales = inbound[0], outbound[0]
    receipt_headers = [
        table for table in _with_roles(by_table, owners, {"receipt_id", "purchase_date"})
        if table.table_name != lines.table_name
    ]
    order_headers = [
        table for table in _with_roles(by_table, owners, {"order_id", "order_date"})
        if table.table_name != sales.table_name
    ]
    if len(receipt_headers) != 1 or len(order_headers) != 1:
        return None
    bought, orders = receipt_headers[0], order_headers[0]
    line_roles, sale_roles = by_table[lines.table_name], by_table[sales.table_name]
    buy_roles, order_roles = by_table[bought.table_name], by_table[orders.table_name]
    line_live, sale_live = set(_live_columns(con, lines.table_name)), set(_live_columns(con, sales.table_name))
    buy_live, order_live = set(_live_columns(con, bought.table_name)), set(_live_columns(con, orders.table_name))
    lot, code = _only(line_roles, "lot_id"), _only(line_roles, "product_code")
    sale_lot = _only(sale_roles, "lot_id")
    if f"{_only(buy_roles, 'purchase_date')}__date" not in buy_live:
        return None
    if f"{_only(order_roles, 'order_date')}__date" not in order_live:
        return None
    lot_dup = _scalar(
        con,
        f"""
        SELECT COALESCE(MAX(n), 0) FROM (
            SELECT COUNT(*) AS n FROM {_q(lines.table_name)}
            WHERE {_key(lot)} IS NOT NULL GROUP BY {_key(lot)}
        )
        """,
    )
    buy_dup = _scalar(
        con,
        f"""
        SELECT COALESCE(MAX(n), 0) FROM (
            SELECT COUNT(*) AS n FROM {_q(bought.table_name)}
            WHERE {_key(_only(buy_roles, 'receipt_id'))} IS NOT NULL
            GROUP BY {_key(_only(buy_roles, 'receipt_id'))}
        )
        """,
    )
    order_dup = _scalar(
        con,
        f"""
        SELECT COALESCE(MAX(n), 0) FROM (
            SELECT COUNT(*) AS n FROM {_q(orders.table_name)}
            WHERE {_key(_only(order_roles, 'order_id'))} IS NOT NULL
            GROUP BY {_key(_only(order_roles, 'order_id'))}
        )
        """,
    )
    if lot_dup > 1 or buy_dup > 1 or order_dup > 1:
        return None
    catalogs = _with_roles(by_table, owners, {"product_code", "product_name", "base_unit"})
    catalogs = [table for table in catalogs if table.table_name not in {lines.table_name, sales.table_name}]
    catalog = _catalog_table(catalogs)
    catalog_sql = ""
    name_sql = unit_sql = cost_sql = "NULL"
    if catalog is not None:
        roles = by_table[catalog.table_name]
        live = set(_live_columns(con, catalog.table_name))
        cost = _only(roles, "unit_cost")
        catalog_sql = f"""
            LEFT JOIN (
                SELECT {_key(_only(roles, 'product_code'))} AS code,
                       MIN({_one_space(_ref(_only(roles, 'product_name')))}) AS product,
                       MIN({_ref(_only(roles, 'base_unit'))}) AS base_unit,
                       MIN({_money(cost, live) if cost else 'NULL'}) AS unit_cost
                FROM {_q(catalog.table_name)}
                WHERE {_key(_only(roles, 'product_code'))} IS NOT NULL
                GROUP BY 1
                HAVING COUNT(DISTINCT {_one_space(_ref(_only(roles, 'product_name')))}) = 1
            ) AS c ON lots.product_code = c.code
        """
        name_sql, unit_sql, cost_sql = "c.product", "c.base_unit", "c.unit_cost"
    buy_date = _ref(f"{_only(buy_roles, 'purchase_date')}__date", "h")
    order_date = _ref(f"{_only(order_roles, 'order_date')}__date", "o")
    sql = f"""
        CREATE OR REPLACE VIEW v_stock_moves AS
        WITH lots AS (
            SELECT {_key(lot, 'r')} AS lot,
                   {_key(code, 'r')} AS product_code,
                   {buy_date} AS receipt_date,
                   {_numeric(_only(line_roles, 'stock_in'), line_live, 'r')} AS qty
            FROM {_q(lines.table_name)} AS r
            JOIN {_q(bought.table_name)} AS h
              ON {_key(_only(line_roles, 'receipt_id'), 'r')} = {_key(_only(buy_roles, 'receipt_id'), 'h')}
            WHERE {_open_status(buy_live, 'h')} AND {_key(lot, 'r')} IS NOT NULL
        ), moves AS (
            SELECT 'receipt' AS kind, receipt_date AS event_date, product_code, qty AS qty_base
            FROM lots
            UNION ALL
            SELECT 'sale', {order_date}, lots.product_code,
                   -{_numeric(_only(sale_roles, 'stock_out'), sale_live, 's')}
            FROM {_q(sales.table_name)} AS s
            JOIN lots ON {_key(sale_lot, 's')} = lots.lot
            JOIN {_q(orders.table_name)} AS o
              ON {_key(_only(sale_roles, 'order_id'), 's')} = {_key(_only(order_roles, 'order_id'), 'o')}
            WHERE {_open_status(order_live, 'o')}
            UNION ALL
            SELECT 'return', {order_date}, lots.product_code,
                   {_numeric(_only(sale_roles, 'stock_return'), sale_live, 's')}
            FROM {_q(sales.table_name)} AS s
            JOIN lots ON {_key(sale_lot, 's')} = lots.lot
            JOIN {_q(orders.table_name)} AS o
              ON {_key(_only(sale_roles, 'order_id'), 's')} = {_key(_only(order_roles, 'order_id'), 'o')}
            WHERE {_open_status(order_live, 'o')}
              AND {_numeric(_only(sale_roles, 'stock_return'), sale_live, 's')} > 0
        )
        SELECT kind, event_date, moves.product_code, {name_sql} AS product,
               {unit_sql} AS base_unit, {cost_sql} AS unit_cost, qty_base
        FROM moves
        {catalog_sql.replace('lots.product_code', 'moves.product_code')}
    """
    con.execute(sql).fetchall()
    sale_rows = _scalar(con, f"SELECT COUNT(*) FROM {_q(sales.table_name)} WHERE {_key(sale_lot)} IS NOT NULL")
    sold_rows = _scalar(con, "SELECT COUNT(*) FROM v_stock_moves WHERE kind = 'sale'")
    if sold_rows != sale_rows:
        con.execute("DROP VIEW IF EXISTS v_stock_moves").fetchall()
        return None
    _attach_pack_sizes(con, by_table, owners)
    count = _scalar(con, "SELECT COUNT(*) FROM v_stock_moves")
    return CompiledTableInfo(
        table_name="v_stock_moves",
        source_files=list(lines.source_files),
        source_sheets=list(lines.source_sheets),
        row_count=count,
        raw_columns=["kind", "event_date", "product_code", "product", "base_unit", "unit_cost", "qty_base"],
        shadow_columns={"qty_base": "base units; sale is negative, receipt and return are positive"},
        tags=["semantic_view"],
        is_union_view=True,
    )


def _attach_pack_sizes(con, by_table, owners) -> None:
    found = _with_roles(by_table, owners, {"conv_factor", "conv_unit", "base_unit"})
    found = [table for table in found if _only(by_table[table.table_name], "product_name") or _only(by_table[table.table_name], "product_code")]
    if len(found) != 1:
        return
    table = found[0]
    roles = by_table[table.table_name]
    live = set(_live_columns(con, table.table_name))
    name, code = _only(roles, "product_name"), _only(roles, "product_code")
    unit, factor, base = _only(roles, "conv_unit"), _only(roles, "conv_factor"), _only(roles, "base_unit")
    duplicate = _scalar(
        con,
        f"""
        SELECT COALESCE(MAX(n), 0) FROM (
            SELECT COUNT(*) AS n FROM {_q(table.table_name)}
            GROUP BY {_key(name) if name else _key(code)}, {_key(unit)}
        )
        """,
    )
    if duplicate > 1:
        return
    con.execute(
        f"""
        CREATE OR REPLACE VIEW v_pack_sizes AS
        SELECT {_key(name) if name else 'NULL'} AS product_name,
               {_key(code) if code else 'NULL'} AS product_code,
               lower(strip_accents(trim(CAST({_ref(unit)} AS VARCHAR)))) AS pack_unit,
               {_numeric(factor, live)} AS factor,
               lower(strip_accents(trim(CAST({_ref(base)} AS VARCHAR)))) AS base_unit
        FROM {_q(table.table_name)}
        WHERE {_numeric(factor, live)} IS NOT NULL
        """
    ).fetchall()

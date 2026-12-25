"""Conservative, file-scoped column roles explicitly documented in a README.

These hints never depend on business IDs, questions, or answers. Ambiguous or
conflicting descriptions are left to the existing raw-column path.
"""

from __future__ import annotations

import re
import unicodedata


def _key(text: str) -> str:
    return unicodedata.normalize("NFC", text).strip().casefold()


def read_documented_roles(text: str) -> dict[str, dict[str, dict[str, object]]]:
    candidates: dict[tuple[str, str], list[dict[str, object]]] = {}
    files: list[str] = []
    for line_number, line in enumerate(text.splitlines(), 1):
        heading = re.match(r"^\s*#{1,6}\s+(.+)", line)
        if heading:
            title = heading.group(1)
            files = re.findall(r"`([^`]+\.(?:csv|xlsx|sqlite|sqlite3|db))`", title, re.I) if _key(title).startswith("cột trong ") else []
            continue
        column = re.match(r"^\s*[-*]\s+(?:\*\*(.+?)\*\*|`([^`]+)`)\s*:\s*(.+)$", line)
        if not files or not column:
            continue
        name = column.group(1) or column.group(2)
        description = _key(column.group(3))
        role = None
        if re.match(r"trạng thái đơn(?:\s|$|[.,;(])", description):
            role = "order_status"
        elif re.match(r"số lượng(?:\s|$|[.,;(])", description):
            role = "quantity"
        elif re.fullmatch(r"mã đơn(?: hàng)?[.]?", description):
            role = "order_id"
        # Keep unrecognized descriptions too, so a conflicting definition of
        # the same file/column cannot silently acquire a role.
        for filename in files:
            candidates.setdefault((_key(filename), _key(name)), []).append({
                "role": role, "column": name, "source": "README.md",
                "line": line_number, "quote": line.strip(),
            })
    result: dict[str, dict[str, dict[str, object]]] = {}
    for (filename, column), hints in candidates.items():
        if hints[0]["role"] and len({h["role"] for h in hints}) == 1:
            result.setdefault(filename, {})[column] = hints[0]
    return result


def roles_for_sheet(roles: dict, source_file: str, headers: list[str]) -> dict[str, dict[str, object]]:
    documented = roles.get(_key(source_file), {})
    return {header: documented[_key(header)] for header in headers if _key(header) in documented}

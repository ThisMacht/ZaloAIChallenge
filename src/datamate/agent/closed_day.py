"""Deterministic closed-day date fix for one literal SQL statement.

Questions that mean exactly hôm nay or hôm qua sometimes emit `date <= as_of`,
no date predicate, or equality to hôm nay when the question says hôm qua.
This rewrites that one predicate. It does not call a model and does not touch
comparisons, weeks, or months.
"""

from __future__ import annotations

from datetime import date, timedelta
import re

from datamate.agent.semantic_verifier import _IDENTIFIER, _ascii, _id, _literal_sql

_YESTERDAY = re.compile(r'\b(?:bua qua|hom qua|hqua|ngay hom qua)\b')
_TODAY = re.compile(r'\b(?:hom nay|hnay|ngay hom nay)\b')
_NOT_ONE_DAY = re.compile(
    r'so voi|so vs|tang truong|chenh|tuan |thang |quy |nam ngoai|cung ky|'
    r'30 ngay|7 ngay|tu dau'
)
_DATE_CMP = re.compile(
    rf'(?P<col>{_IDENTIFIER})\s*(?P<op><=|>=|<>|!=|=|<|>)\s*'
    r"(?:DATE\s*)?'(?P<value>\d{4}-\d{2}-\d{2})'",
    re.I,
)
_BETWEEN = re.compile(
    rf'(?P<col>{_IDENTIFIER})\s+BETWEEN\s+(?:DATE\s*)?\'(?P<a>\d{{4}}-\d{{2}}-\d{{2}})\''
    r'\s+AND\s+(?:DATE\s*)?\'(?P<b>\d{4}-\d{2}-\d{2})\'',
    re.I,
)
_FROM = re.compile(rf'\bFROM\s+(?P<table>{_IDENTIFIER})\b', re.I)
_TAIL = re.compile(r'\b(?:GROUP\s+BY|ORDER\s+BY|LIMIT|HAVING)\b', re.I)
_MONTH_QUESTION = re.compile(r'\bthang nao\b')
_MONTH_VALUE = re.compile(r'\d{4}-\d{2}')


def closed_day_target(question: str, as_of: str) -> date | None:
    """Return the single calendar day a question asks for, or None."""
    if not isinstance(question, str):
        return None
    text = _ascii(question)
    if _NOT_ONE_DAY.search(text):
        return None
    yesterday, today = bool(_YESTERDAY.search(text)), bool(_TODAY.search(text))
    if yesterday == today:
        return None
    try:
        anchor = date.fromisoformat(str(as_of)[:10])
    except ValueError:
        return None
    return anchor - timedelta(days=1) if yesterday else anchor


def coerce_month_record(question: str, record: dict | None) -> dict | None:
    """A 'tháng nào' answer of YYYY-MM is a date, even if the model said string."""
    if not isinstance(record, dict) or record.get('type') != 'string':
        return record
    answer = record.get('answer')
    if not isinstance(answer, str) or not _MONTH_VALUE.fullmatch(answer):
        return record
    if not isinstance(question, str) or not _MONTH_QUESTION.search(_ascii(question)):
        return record
    return {**record, 'type': 'date'}


def _date_columns(table) -> list[str]:
    names = list(getattr(table, 'date_columns', []) or [])
    names.extend(name for name in (getattr(table, 'shadow_columns', {}) or {})
                 if str(name).endswith('__date'))
    kept: list[str] = []
    seen: set[str] = set()
    for name in names:
        key = str(name).casefold()
        if key in seen or _ascii(str(name)).startswith('gio'):
            continue
        seen.add(key)
        kept.append(str(name))
    return kept


def _quote(name: str) -> str:
    return '"' + name.replace('"', '""') + '"'


def rewrite_closed_day_sql(sql: str, *, target: date, as_of: date, tables) -> str | None:
    """Return a tightened copy of one SELECT, or None when the statement is left alone."""
    if not isinstance(sql, str) or '?' in sql or len(sql) > 12_000:
        return None
    if re.search(r'\b(?:UNION|WITH|JOIN|OR)\b', sql, re.I):
        return None
    if len(re.findall(r'\bSELECT\b', sql, re.I)) != 1:
        return None
    known = {name.casefold(): name for table in tables for name in _date_columns(table)}
    if not known:
        return None
    if any(_id(match['col']).casefold() in known for match in _BETWEEN.finditer(sql)):
        return None
    comparisons = [match for match in _DATE_CMP.finditer(sql)
                   if _id(match['col']).casefold() in known]
    target_iso, as_of_iso = target.isoformat(), as_of.isoformat()
    if any(match['op'] == '=' and match['value'] == target_iso for match in comparisons):
        return None
    if len(comparisons) > 1:
        return None
    if len(comparisons) == 1:
        match = comparisons[0]
        op, value, column = match['op'], match['value'], match['col']
        day_after = (as_of + timedelta(days=1)).isoformat()
        open_upper = (
            (op == '<=' and value in {as_of_iso, target_iso})
            or (op == '<' and value == day_after)
        )
        wrong_today = op == '=' and value == as_of_iso and target != as_of
        if not open_upper and not wrong_today:
            return None
        replacement = f"{column} = '{target_iso}'"
        return sql[:match.start()] + replacement + sql[match.end():]
    from_match = _FROM.search(sql)
    if from_match is None:
        return None
    table_name = _id(from_match['table']).casefold()
    table = next((item for item in tables
                  if str(getattr(item, 'table_name', '')).casefold() == table_name), None)
    dates = _date_columns(table) if table is not None else []
    if len(dates) != 1:
        return None
    predicate = f'{_quote(dates[0])} = \'{target_iso}\''
    tail = _TAIL.search(sql)
    insert_at = tail.start() if tail else len(sql.rstrip())
    # Keep a trailing semicolon outside the inserted predicate.
    body, suffix = sql[:insert_at].rstrip(), sql[insert_at:]
    if body.endswith(';'):
        body, suffix = body[:-1].rstrip(), ';' + suffix
    keyword = ' AND ' if re.search(r'\bWHERE\b', body, re.I) else ' WHERE '
    return body + keyword + predicate + suffix


def rewrite_closed_day_code(code: str, *, question: str, as_of: str, tables) -> str | None:
    target = closed_day_target(question, as_of)
    if target is None or not code:
        return None
    extraction = _literal_sql(code)
    if (extraction['parse_status'] != 'parsed' or extraction['dynamic_calls']
            or extraction.get('omitted_queries', 0) or len(extraction['queries']) != 1):
        return None
    sql = extraction['queries'][0]
    try:
        anchor = date.fromisoformat(str(as_of)[:10])
    except ValueError:
        return None
    rewritten = rewrite_closed_day_sql(sql, target=target, as_of=anchor, tables=tables)
    if not rewritten or rewritten == sql or code.count(sql) != 1:
        return None
    return code.replace(sql, rewritten, 1)

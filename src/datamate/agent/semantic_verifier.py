"""Conservative, evidence-backed SQL *audit* for DataMate.

This module never judges correctness, changes a RESULT, executes generated Python,
or uses answer labels.  It observes static SQL literals in the executed Python and
reports potential risks with traceable evidence.  Unsupported/dynamic SQL is
explicitly counted rather than silently treated as safe.

Warning-only by design.  Do NOT use findings as automatic repair/abstain signals
without a separate false-positive study on labelled development questions.
"""

from __future__ import annotations

import ast
from datetime import date
import re
from typing import Any, Iterable, Protocol
import unicodedata

# Deliberately restricted SQL grammar. False negatives are preferable to false
# alarms that might later be mistaken for hard invariants.
_IDENTIFIER = r'(?:(?:"(?:[^"]|"")+")|(?:[A-Za-z_][A-Za-z_0-9]*))'
_SIMPLE_COUNT = re.compile(
    rf'^\s*SELECT\s+COUNT\s*\(\s*(?:\*|1)\s*\)\s*'
    rf'(?:AS\s+{_IDENTIFIER}\s*)?FROM\s+(?P<table>{_IDENTIFIER})\s*'
    rf'(?:WHERE\s+.+?)?\s*;?\s*$',
    re.I | re.S,
)
_SIMPLE_FROM = re.compile(rf'\bFROM\s+(?P<table>{_IDENTIFIER})\b', re.I)
_JOIN = re.compile(
    rf'\bFROM\s+(?P<left_table>{_IDENTIFIER})\s+(?:AS\s+)?'
    r'(?P<left_alias>[A-Za-z_][A-Za-z_0-9]*)\s+'
    r'(?:(?:INNER|LEFT(?:\s+OUTER)?)\s+)?JOIN\s+'
    rf'(?P<right_table>{_IDENTIFIER})\s+(?:AS\s+)?'
    r'(?P<right_alias>[A-Za-z_][A-Za-z_0-9]*)\s+ON\s+'
    rf'(?P<on_alias_a>[A-Za-z_][A-Za-z_0-9]*)\.(?P<on_col_a>{_IDENTIFIER})\s*=\s*'
    rf'(?P<on_alias_b>[A-Za-z_][A-Za-z_0-9]*)\.(?P<on_col_b>{_IDENTIFIER})',
    re.I,
)
_UPPER_DATE = re.compile(
    rf'(?:\bWHERE\b|\bAND\b)\s+(?:(?:[A-Za-z_][A-Za-z_0-9]*)\.)?'
    rf'(?P<column>{_IDENTIFIER})\s*(?P<op><=|<)\s*'
    r"(?:DATE\s*)?'(?P<value>\d{4}-\d{2}-\d{2})'",
    re.I,
)
# A bare "don" can mean an order; it must NOT consume the prefix of "don vi".
# This is only a conservative lexical signal, not a semantic proof.
_ORDER_COUNT = re.compile(
    r'\b(?:bao nhieu|may|dem|so luong|tong so|so)\s+'
    r'(?:(?:cai|chiec)\s+)?'
    r'(?:don hang|don(?!\s+vi\b)|hoa don|phieu ban|bill)\b',
    re.I,
)
_UNIT_COUNT = re.compile(
    r'\b(?:bao nhieu|may|dem|so luong|tong so|so)\s+'
    r'(?:don vi|san pham|mat hang|hang hoa|cai|chiec|mon)\b',
    re.I,
)


def explicit_order_count_intent(question: str) -> bool:
    """Fail closed on unit-count or mixed-unit requests; never infer from SQL alone.

    Accept colloquial "mấy đơn" and "đếm số đơn" but reject "đơn vị".
    If both order and unit metrics are asked, keep the repair shadow-only.
    """
    if not isinstance(question, str):
        return False
    text = _ascii(question)
    return bool(_ORDER_COUNT.search(text)) and not bool(_UNIT_COUNT.search(text))


_ITEM_HEADER = re.compile(r'^(?:ten\s*(?:hang|sp|san pham|mon)|san pham|mat hang|mon|hang hoa)$')
_ORDER_HEADERS = frozenset({
    'ma don hang', 'ma don', 'ma hoa don', 'ma phieu',
    'so hd', 'so_hd', 'hd', 'order_id', 'ma_don', 'ma_hd',
})


def _ascii(value: str) -> str:
    value = unicodedata.normalize('NFKD', value.casefold().replace('đ', 'd'))
    return ''.join(ch for ch in value if not unicodedata.combining(ch)).strip()


def _id(value: str) -> str:
    """Dequote a SQL identifier without evaluating SQL."""
    value = value.strip()
    return value[1:-1].replace('""', '"') if value.startswith('"') and value.endswith('"') else value


def _table_map(tables: Iterable[Any]) -> dict[str, Any]:
    return {str(t.table_name).casefold(): t for t in tables}


def _known_col(table: Any, col: str) -> str | None:
    columns = [*getattr(table, 'raw_columns', []), *getattr(table, 'shadow_columns', {})]
    return next((x for x in columns if x.casefold() == col.casefold()), None)


def _order_key_and_item(table: Any) -> tuple[str, str] | None:
    raw = getattr(table, 'raw_columns', [])
    if (getattr(table, 'table_name', None) == 'v_order_lines'
            and 'semantic_view' in getattr(table, 'tags', [])
            and 'order_id' in raw and 'product' in raw):
        return 'order_id', 'product'
    order = next((name for name in raw if _ascii(name) in _ORDER_HEADERS), None)
    item = next((name for name in raw if _ITEM_HEADER.fullmatch(_ascii(name))), None)
    if not order or not item:
        return None
    ffilled = order + '__ffill'
    return (ffilled if ffilled in getattr(table, 'shadow_columns', {}) else order), item


def _literal_sql(code: str, *, limit: int = 12) -> dict[str, Any]:
    """Extract only literal SELECT/WITH queries or statically assigned strings.

    No eval/exec, no interpolation, no dynamic name reconstruction.
    Returned coverage makes the analyzer's blind spots explicit.
    """
    if not code or len(code) > 150_000:
        return {'queries': [], 'dynamic_calls': 0, 'parse_status': 'empty_or_too_long'}
    try:
        tree = ast.parse(code)
    except SyntaxError:
        return {'queries': [], 'dynamic_calls': 0, 'parse_status': 'python_syntax_error'}
    strings: dict[str, str] = {}
    for node in tree.body:
        if isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name):
            if isinstance(node.value, ast.Constant) and isinstance(node.value.value, str):
                strings[node.targets[0].id] = node.value.value
            else:
                strings.pop(node.targets[0].id, None)
    queries: list[str] = []
    dynamic = 0
    for node in ast.walk(tree):
        if not isinstance(node, ast.Call) or not isinstance(node.func, ast.Attribute):
            continue
        if node.func.attr not in ('execute', 'sql') or not node.args:
            continue
        arg = node.args[0]
        sql = arg.value if isinstance(arg, ast.Constant) and isinstance(arg.value, str) else (
            strings.get(arg.id) if isinstance(arg, ast.Name) else None
        )
        if sql is None:
            dynamic += 1
        elif re.match(r'^\s*(?:SELECT|WITH)\b', sql, re.I) and len(sql) <= 12_000:
            queries.append(sql)
        else:
            dynamic += 1
    for node in ast.walk(tree):
        if not isinstance(node, ast.Assign):
            continue
        if not any(isinstance(t, ast.Name) and t.id == 'TASK_CONTRACT' for t in node.targets):
            continue
        try:
            contract = ast.literal_eval(node.value)
        except (ValueError, TypeError, SyntaxError, MemoryError, RecursionError):
            dynamic += 1
            continue
        if isinstance(contract, dict) and contract.get('operation') == 'sql':
            sql = contract.get('query')
            if isinstance(sql, str) and re.match(r'^\s*(?:SELECT|WITH)\b', sql, re.I) and len(sql) <= 12_000:
                queries.append(sql)
            else:
                dynamic += 1
    seen: set[str] = set()
    distinct: list[str] = []
    for query in queries:
        if query not in seen:
            seen.add(query)
            distinct.append(query)
    overflow = max(0, len(distinct) - limit)
    return {'queries': distinct[:limit], 'dynamic_calls': dynamic,
            'omitted_queries': overflow, 'parse_status': 'parsed'}


class CardinalityProbe(Protocol):
    def sampled_duplicate_key(self, table: str, column: str) -> bool: ...
    def sampled_join_multiplication(self, left: str, left_key: str,
                                     right: str, right_key: str) -> bool: ...


class DuckDBEvidenceProbe:
    """Bounded, read-only probes; positive samples are evidence, negative aren't proof.

    At most `sample_rows` source rows per side are materialized in a query.
    Calls are cached for one business. Designed for audit, not runtime enforcement.
    """

    def __init__(self, db_path: Any, *, sample_rows: int = 8192):
        if not (1 <= sample_rows <= 65536):
            raise ValueError('sample_rows must be between 1 and 65536')
        self.db_path = db_path
        self.sample_rows = sample_rows
        self._cache: dict[tuple[str, ...], bool] = {}

    @staticmethod
    def _q(name: str) -> str:
        return '"' + name.replace('"', '""') + '"'

    def _exists(self, query: str) -> bool:
        import duckdb
        with duckdb.connect(str(self.db_path), read_only=True) as con:
            return con.execute(query).fetchone() is not None

    def _sample(self, table: str, key: str) -> str:
        q = self._q
        return (f'SELECT CAST({q(key)} AS VARCHAR) AS k FROM {q(table)} '
                f'WHERE {q(key)} IS NOT NULL AND TRIM(CAST({q(key)} AS VARCHAR)) <> \'\' '
                f'LIMIT {self.sample_rows}')

    def sampled_duplicate_key(self, table: str, column: str) -> bool:
        name = ('duplicate', table, column)
        if name not in self._cache:
            q = (f'SELECT 1 FROM ({self._sample(table, column)}) AS sample '
                 'GROUP BY k HAVING COUNT(*) > 1 LIMIT 1')
            self._cache[name] = self._exists(q)
        return self._cache[name]

    def sampled_join_multiplication(self, left: str, left_key: str,
                                     right: str, right_key: str) -> bool:
        name = ('join', left, left_key, right, right_key)
        if name not in self._cache:
            q = ('WITH l AS (' + self._sample(left, left_key) + '), '
                 'r AS (' + self._sample(right, right_key) + '), '
                 'dupes AS (SELECT k FROM r GROUP BY k HAVING COUNT(*) > 1) '
                 'SELECT 1 FROM l INNER JOIN dupes ON l.k = dupes.k LIMIT 1')
            self._cache[name] = self._exists(q)
        return self._cache[name]


def audit_semantics(*, code: str | None, question: str, as_of_date: str,
                    tables: Iterable[Any], probe: CardinalityProbe | None) -> dict[str, Any]:
    """Return JSON-compatible warning evidence, never a correctness verdict."""
    extraction = _literal_sql(code or '')
    sqls = extraction.pop('queries')
    metadata = _table_map(tables)
    findings: list[dict[str, Any]] = []
    probe_errors: list[str] = []
    for index, sql in enumerate(sqls):
        # 1. Observed duplicate order IDs on a simple COUNT(*) of an item-level table.
        count = _SIMPLE_COUNT.fullmatch(sql)
        if count and explicit_order_count_intent(question):
            table_name = _id(count['table'])
            table = metadata.get(table_name.casefold())
            if table is not None and probe is not None:
                fields = _order_key_and_item(table)
                if fields:
                    key, item = fields
                    try:
                        duplicate = probe.sampled_duplicate_key(table.table_name, key)
                    except Exception as exc:  # analysis must not block the answer
                        probe_errors.append(f'count_probe_failed:{type(exc).__name__}')
                    else:
                        if duplicate:
                            findings.append({
                                'rule_id': 'possible_line_count_instead_of_orders',
                                'level': 'review', 'sql_index': index,
                                'evidence': {'table': table.table_name,
                                             'order_key': key, 'item_column': item,
                                             'sample_has_duplicate_order_ids': True,
                                             'aggregation': 'COUNT(*)'},
                                'interpretation': 'Observed multiple item rows per order key. COUNT(*) may count lines instead of orders.'
                            })
        # 2. SUM(left...) across a one-hop join whose right key has repeated
        # matching values in bounded table samples: risk of multiplicative sum.
        if (probe is not None and len(re.findall(r'\bJOIN\b', sql, re.I)) == 1
                and re.search(r'\bSUM\s*\(', sql, re.I)
                and not re.search(r'\bWITH\b|\bGROUP\s+BY\b|\bDISTINCT\b', sql, re.I)):
            match = _JOIN.search(sql)
            if match:
                left, right = _id(match['left_table']), _id(match['right_table'])
                la, ra = match['left_alias'], match['right_alias']
                aliases = {match['on_alias_a']: _id(match['on_col_a']),
                           match['on_alias_b']: _id(match['on_col_b'])}
                left_meta, right_meta = metadata.get(left.casefold()), metadata.get(right.casefold())
                sum_left = re.search(rf'\bSUM\s*\(\s*{re.escape(la)}\.{_IDENTIFIER}\s*\)', sql, re.I)
                on_tail = re.split(r'\b(?:WHERE|GROUP|ORDER|LIMIT|HAVING)\b', sql[match.end():], 1, re.I)[0]
                if (left_meta is not None and right_meta is not None and la != ra
                        and set(aliases) == {la, ra} and sum_left
                        and not re.search(r'\b(?:AND|OR|JOIN)\b', on_tail, re.I)):
                    lkey = _known_col(left_meta, aliases[la]);rkey = _known_col(right_meta, aliases[ra])
                    if lkey and rkey:
                        try:
                            multiplication = probe.sampled_join_multiplication(left_meta.table_name,lkey,
                                                                                 right_meta.table_name,rkey)
                        except Exception as exc:
                            probe_errors.append(f'join_probe_failed:{type(exc).__name__}')
                        else:
                            if multiplication:
                                findings.append({
                                    'rule_id':'possible_join_sum_multiplication',
                                    'level':'review','sql_index':index,
                                    'evidence':{'left_table':left_meta.table_name,'left_key':lkey,
                                                'right_table':right_meta.table_name,'right_key':rkey,
                                                'matched_repeated_right_keys_in_sample':True,
                                                'aggregation':'SUM(left_column)'},
                                    'interpretation':'Right-side join keys repeat and match sampled left keys; a SUM of left rows may be multiplied.'
                                })
        # 3. Hard-coded future date upper bound on an observed date column.
        asof = None
        try:
            asof = date.fromisoformat(as_of_date)
        except (ValueError, TypeError):
            pass
        if asof is not None:
            fm = re.search(rf'\bFROM\s+({_IDENTIFIER})',sql,re.I)
            table = metadata.get(_id(fm.group(1)).casefold()) if fm else None
            if table is not None:
                dates = {*getattr(table,'date_columns',[]),
                         *(c for c in getattr(table,'shadow_columns',{}) if c.endswith('__date'))}
                for m in _UPPER_DATE.finditer(sql):
                    date_col = _id(m['column'])
                    if date_col.casefold() not in {x.casefold() for x in dates}:
                        continue
                    try:
                        upper = date.fromisoformat(m['value'])
                    except ValueError:
                        continue
                    if upper > asof:
                        findings.append({
                            'rule_id':'upper_date_bound_after_asof',
                            'level':'review','sql_index':index,
                            'evidence':{'table':table.table_name,'date_column':date_col,
                                        'query_upper_bound':m['value'],'as_of_date':as_of_date,
                                        'operator':m['op']},
                            'interpretation':'A literal date upper bound exceeds the question cutoff. Check active rules and the requested period.'
                        })
    return {
        'policy':'audit_only','verdict':'not_a_correctness_verdict',
        'order_count_intent_v1': explicit_order_count_intent(question),
        'analyzed_sql_count':len(sqls),
        'dynamic_or_unsupported_sql_calls':extraction['dynamic_calls'],
        'omitted_sql_count':extraction.get('omitted_queries',0),
        'python_parse_status':extraction['parse_status'],
        'findings':findings,'flagged':bool(findings),
        'probe_errors':probe_errors,
        'coverage_note':'Only simple literal SQL patterns were inspected; no flags does not imply correctness.'
    }

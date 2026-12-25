"""Conservative, label-free promotion gate for one order-count semantic repair.

Phase 3.1 extends the original unfiltered COUNT(*) -> COUNT(DISTINCT key)
proof to an identical *restricted* single-table WHERE clause. This is a
structural/numerical proof, not proof of the user's intended business meaning.
Unsupported filters, changed filters, joins and arbitrary SQL are rejected.
"""

from __future__ import annotations

from decimal import Decimal
import re
from typing import Any

from datamate.agent.semantic_verifier import _id, _literal_sql, explicit_order_count_intent
from datamate.eval_pa import is_json_number

_IDENT = r'(?:(?:"(?:[^"]|"")+")|(?:[A-Za-z_][A-Za-z_0-9]*))'
_RAW_COUNT = re.compile(
    rf'^\s*SELECT\s+COUNT\s*\(\s*(?:\*|1)\s*\)\s*'
    rf'(?:AS\s+{_IDENT}\s*)?FROM\s+(?P<table>{_IDENT})'
    rf'(?:\s+WHERE\s+(?P<where>.+))?\s*$', re.I | re.S,
)
_DISTINCT_COUNT = re.compile(
    rf'^\s*SELECT\s+COUNT\s*\(\s*DISTINCT\s+(?P<key>{_IDENT})\s*\)\s*'
    rf'(?:AS\s+{_IDENT}\s*)?FROM\s+(?P<table>{_IDENT})'
    rf'(?:\s+WHERE\s+(?P<where>.+))?\s*$', re.I | re.S,
)

# Deliberately tiny predicate grammar: conjunctions of simple comparisons,
# IN/NOT IN, BETWEEN and IS [NOT] NULL. No OR, functions, casts, subqueries,
# expressions, comments, joins, or other clauses. Each token must be consumed.
_FILTER_TOKEN = re.compile(
    r'(?P<space>\s+)|'
    r'(?P<quoted_ident>"(?:[^"]|"")+")|'
    r"(?P<string>'(?:[^']|'')*')|"
    r'(?P<number>-?\d+(?:\.\d+)?)|'
    r'(?P<symbol><=|>=|<>|!=|=|<|>|\(|\)|,)|'
    r'(?P<word>[A-Za-z_][A-Za-z_0-9]*)|'
    r'(?P<invalid>.)', re.S,
)


def _sql_single_literal(code: str | None) -> str | None:
    extraction = _literal_sql(code or '')
    if (extraction['parse_status'] != 'parsed' or extraction['dynamic_calls']
            or extraction.get('omitted_queries', 0) or len(extraction['queries']) != 1):
        return None
    return extraction['queries'][0]


def _parse_single_count(sql: str, *, distinct: bool) -> re.Match[str] | None:
    # Reject multi-statements even if the final semicolon would otherwise be
    # accepted. Semicolons in string literals are intentionally unsupported.
    sql = sql.strip()
    if sql.endswith(';'):
        sql = sql[:-1].rstrip()
    if ';' in sql or len(sql) > 12_000:
        return None
    pattern = _DISTINCT_COUNT if distinct else _RAW_COUNT
    return pattern.fullmatch(sql)


def _filter_tokens(expression: str | None) -> tuple[tuple[str, str], ...] | None:
    if expression is None:
        return ()
    if not expression.strip() or len(expression) > 2048:
        return None
    parts: list[tuple[str, str]] = []
    offset = 0
    while offset < len(expression):
        token = _FILTER_TOKEN.match(expression, offset)
        if token is None or token.lastgroup == 'invalid':
            return None
        offset = token.end()
        if token.lastgroup == 'space':
            continue
        kind = token.lastgroup
        value = token.group()
        parts.append((kind, value.upper() if kind == 'word' else value))
        if len(parts) > 128:
            return None
    return tuple(parts)


def _permitted_filter(tokens: tuple[tuple[str, str], ...]) -> bool:
    if not tokens:
        return True
    idx = 0
    n_clauses = 0

    def take(kind: str | None = None, value: str | None = None) -> bool:
        nonlocal idx
        if idx >= len(tokens):
            return False
        k, v = tokens[idx]
        if kind is not None and k != kind:
            return False
        if value is not None and v != value:
            return False
        idx += 1
        return True

    def take_word(value: str) -> bool:
        return take('word', value)

    def take_literal() -> bool:
        return (idx < len(tokens) and
                (take('string') if tokens[idx][0] == 'string' else take('number')))

    while idx < len(tokens):
        n_clauses += 1
        if n_clauses > 8 or not (take('quoted_ident') if tokens[idx][0] == 'quoted_ident'
                                     else take('word')):
            return False
        if idx >= len(tokens):
            return False
        if tokens[idx] == ('word', 'BETWEEN'):
            idx += 1
            if not take_literal() or not take_word('AND') or not take_literal():
                return False
        elif tokens[idx] == ('word', 'IS'):
            idx += 1
            take_word('NOT')
            if not take_word('NULL'):
                return False
        else:
            take_word('NOT')
            if take_word('IN'):
                if not take('symbol', '(') or not take_literal():
                    return False
                count = 1
                while idx < len(tokens) and tokens[idx] == ('symbol', ','):
                    idx += 1
                    count += 1
                    if count > 16 or not take_literal():
                        return False
                if not take('symbol', ')'):
                    return False
            else:
                if idx >= len(tokens) or tokens[idx][0] != 'symbol' or tokens[idx][1] not in {'=', '<', '>', '<=', '>='}:
                    return False
                idx += 1
                if not take_literal():
                    return False
        if idx == len(tokens):
            return True
        if not take_word('AND'):
            return False
    return False


def _same_number(answer: Any, expected: int) -> bool:
    return is_json_number(answer) and Decimal(str(answer)) == Decimal(expected)


def _q(identifier: str) -> str:
    return '"' + identifier.replace('"', '""') + '"'


def verify_order_count_promotion(*, original_code: str, original_record: dict[str, Any] | None,
                                 repaired_code: str | None, repaired_record: dict[str, Any] | None,
                                 original_audit: dict[str, Any], repaired_audit: dict[str, Any],
                                 db_path: Any, question: str | None = None) -> dict[str, Any]:
    """Promote only if the exact selected population and unique-order count are proven.

    Checks exclude untrusted generated Python from proof execution. The only SQL
    executed by the gate is a read-only, constructed aggregate against the
    verified compiler table and a strictly parsed WHERE predicate.
    """
    result: dict[str, Any] = {'promote': False, 'reason': 'no_narrow_order_count_proof'}
    # A numerical COUNT(DISTINCT) proof cannot establish the requested unit.
    # Live guarded inference passes the actual question; direct/replay callers
    # without it must have a verified intent tag from the fresh Phase-2 audit.
    intent_ok = (explicit_order_count_intent(question) if question is not None
                 else original_audit.get('order_count_intent_v1') is True)
    if not intent_ok:
        return {'promote': False, 'reason': 'order_count_intent_not_verified'}
    findings = original_audit.get('findings', [])
    if ([f.get('rule_id') for f in findings] != ['possible_line_count_instead_of_orders']
            or original_audit.get('probe_errors') or original_audit.get('dynamic_or_unsupported_sql_calls')
            or original_audit.get('omitted_sql_count') or repaired_audit.get('probe_errors')
            or repaired_audit.get('findings') or repaired_audit.get('dynamic_or_unsupported_sql_calls')
            or repaired_audit.get('omitted_sql_count')
            or repaired_audit.get('python_parse_status') != 'parsed'):
        return result
    if (not isinstance(original_record, dict) or not isinstance(repaired_record, dict)
            or original_record.get('type') != 'number' or repaired_record.get('type') != 'number'
            or original_record.get('id') != repaired_record.get('id')):
        return result
    old_sql = _sql_single_literal(original_code)
    new_sql = _sql_single_literal(repaired_code)
    if not old_sql or not new_sql:
        return result
    old_match = _parse_single_count(old_sql, distinct=False)
    new_match = _parse_single_count(new_sql, distinct=True)
    if not old_match or not new_match:
        return result
    old_filter = _filter_tokens(old_match['where'])
    new_filter = _filter_tokens(new_match['where'])
    if (old_filter is None or old_filter != new_filter
            or not _permitted_filter(old_filter)):
        return result

    evidence = findings[0].get('evidence', {})
    table, canonical_key = evidence.get('table'), evidence.get('order_key')
    if (not isinstance(table, str) or not table or not isinstance(canonical_key, str)
            or not canonical_key or evidence.get('sample_has_duplicate_order_ids') is not True):
        return result
    candidate_key = _id(new_match['key'])
    if (_id(old_match['table']).casefold() != table.casefold()
            or _id(new_match['table']).casefold() != table.casefold()):
        return result
    # The audited canonical key may be a forward-fill shadow. Accept the raw
    # counterpart only after proving its *filtered* distinct set matches the
    # canonical key; never assume that absent raw IDs are harmless.
    permitted_keys = {canonical_key.casefold()}
    if canonical_key.endswith('__ffill'):
        permitted_keys.add(canonical_key[:-len('__ffill')].casefold())
    if candidate_key.casefold() not in permitted_keys:
        return result

    where_clause = (' WHERE ' + old_match['where'].strip()) if old_match['where'] is not None else ''
    import duckdb
    try:
        with duckdb.connect(str(db_path), read_only=True) as con:
            # FULL selected population, not a sample: count row occurrences,
            # canonical distinct keys, proposed distinct keys and anomalies.
            row = con.execute(
                'WITH selected AS ('
                f'SELECT {_q(canonical_key)} AS canonical_key, {_q(candidate_key)} AS candidate_key '
                f'FROM {_q(table)}{where_clause}'
                ') SELECT COUNT(*), COUNT(DISTINCT canonical_key), '
                'COUNT(DISTINCT candidate_key), '
                "COALESCE(SUM(CASE WHEN canonical_key IS NULL OR TRIM(CAST(canonical_key AS VARCHAR)) = '' THEN 1 ELSE 0 END), 0), "
                "COALESCE(SUM(CASE WHEN candidate_key IS NOT NULL AND TRIM(CAST(candidate_key AS VARCHAR)) = '' THEN 1 ELSE 0 END), 0), "
                "COALESCE(SUM(CASE WHEN candidate_key IS NOT NULL AND "
                "(canonical_key IS NULL OR TRIM(CAST(candidate_key AS VARCHAR)) <> "
                "TRIM(CAST(canonical_key AS VARCHAR))) THEN 1 ELSE 0 END), 0) "
                'FROM selected'
            ).fetchone()
    except Exception as exc:
        return {'promote': False, 'reason': f'proof_query_failed:{type(exc).__name__}'}
    if row is None or len(row) != 6:
        return result
    total, canonical_distinct, proposed_distinct, missing_canonical, blank_candidate, mismatched_keys = row
    if (not all(isinstance(n, int) for n in row) or total <= 0
            or missing_canonical != 0 or blank_candidate != 0 or mismatched_keys != 0
            or canonical_distinct >= total or proposed_distinct != canonical_distinct):
        return {'promote': False, 'reason': 'filtered_key_or_cardinality_proof_failed'}
    if not _same_number(original_record.get('answer'), total):
        return {'promote': False, 'reason': 'original_answer_not_raw_row_count'}
    if not _same_number(repaired_record.get('answer'), proposed_distinct):
        return {'promote': False, 'reason': 'repaired_answer_not_independently_verified'}

    return {'promote': True,
            'reason': ('verified_filtered_distinct_order_count' if old_filter
                       else 'verified_unfiltered_distinct_order_count'),
            'evidence': {'table': table, 'order_key': canonical_key,
                         'candidate_key': candidate_key,
                         'filtered_rows': total,
                         'distinct_orders': canonical_distinct,
                         'null_or_empty_canonical_keys': missing_canonical,
                         'candidate_blank_keys': blank_candidate,
                         'candidate_key_mismatches': mismatched_keys,
                         'preserved_filter': bool(old_filter)}}

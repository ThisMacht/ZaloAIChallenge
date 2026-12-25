"""Phase 3.1 CPU regression: filtered order-grain promotion (real DuckDB).

These synthetic tests do not use any Zalo development answers and do not measure
real-model accuracy. They exercise structural and numeric proof boundaries.
"""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import duckdb
import pytest

from datamate.agent.semantic_promotion import (
    _filter_tokens,
    _permitted_filter,
    _parse_single_count,
    verify_order_count_promotion,
)
from datamate.agent.semantic_verifier import DuckDBEvidenceProbe, audit_semantics

TABLE = 'don_hang_chi_tiet'
RAW = 'Mã đơn hàng'
CANONICAL = 'Mã đơn hàng__ffill'
DATE = 'Ngày đặt hàng__date'
STATUS = '__order_status'

ROWS = [
    ('A', 'A', 'item1', '2026-01-29', 'completed'),
    (None, 'A', 'item2', '2026-01-29', 'completed'),
    ('B', 'B', 'item3', '2026-01-29', 'delivering'),
    ('C', 'C', 'item4', '2025-04-10', 'cancelled'),
    (None, 'C', 'item5', '2025-04-10', 'cancelled'),
    ('D', 'D', 'item6', '2025-04-11', 'cancelled'),
    ('E', 'E', 'item7', '2025-10-08', 'completed'),
    (None, 'E', 'item8', '2025-10-08', 'completed'),
    ('F', 'F', 'item9', '2025-10-08', 'returned'),
    ('G', 'G', 'item10', '2026-03-16', 'completed'),
    (None, 'G', 'item11', '2026-03-16', 'completed'),
    ('H', 'H', 'item12', '2026-03-16', 'delivering'),
]

FILTERS = [
    f'"{DATE}" = \'2026-01-29\' AND "{STATUS}" IN (\'completed\', \'delivering\')',
    f'"{DATE}" BETWEEN \'2025-04-01\' AND \'2025-04-30\' AND "{STATUS}" = \'cancelled\'',
    f'"{DATE}" = \'2025-10-08\' AND "{STATUS}" NOT IN (\'cancelled\', \'returned\')',
    f'"{DATE}" = \'2026-03-16\' AND "{STATUS}" IN (\'completed\', \'delivering\')',
]


def code(sql: str) -> str:
    return 'query = """\n' + sql + '\n"""\nn = con.execute(query).fetchone()[0]\nRESULT = {"type": "number", "answer": n}'


def original(where: str) -> str:
    return f'SELECT COUNT(*) AS num_orders FROM {TABLE} WHERE {where}'


def distinct(where: str, *, key: str = RAW) -> str:
    return f'SELECT COUNT(DISTINCT "{key}") AS unique_orders FROM {TABLE} WHERE {where}'


@pytest.fixture
def db(tmp_path):
    path = tmp_path / 'filtered.duckdb'
    with duckdb.connect(str(path)) as con:
        con.execute(f'''CREATE TABLE {TABLE} (
            "{RAW}" VARCHAR, "{CANONICAL}" VARCHAR, "Tên hàng" VARCHAR,
            "{DATE}" DATE, "{STATUS}" VARCHAR
        )''')
        con.executemany(f'INSERT INTO {TABLE} VALUES (?, ?, ?, ?, ?)', ROWS)
    return path


def audits(path: Path, old_code: str, new_code: str):
    table = SimpleNamespace(table_name=TABLE,
                            raw_columns=[RAW, 'Tên hàng', DATE, STATUS],
                            shadow_columns={CANONICAL: 'VARCHAR'},
                            date_columns=[DATE])
    probe = DuckDBEvidenceProbe(path)
    kw = dict(question='Có bao nhiêu đơn hàng?', as_of_date='2026-04-01',
              tables=[table], probe=probe)
    old_audit = audit_semantics(code=old_code, **kw)
    new_audit = audit_semantics(code=new_code, **kw)
    assert [f['rule_id'] for f in old_audit['findings']] == ['possible_line_count_instead_of_orders']
    assert not new_audit['findings']
    return old_audit, new_audit


def check(db: Path, old: str, new: str, *, old_answer=None, new_answer=None):
    old_code, new_code = code(old), code(new)
    old_audit, new_audit = audits(db, old_code, new_code)
    with duckdb.connect(str(db), read_only=True) as con:
        if old_answer is None:
            old_answer = con.execute(old).fetchone()[0]
        if new_answer is None:
            new_answer = con.execute(new).fetchone()[0]
    return verify_order_count_promotion(
        original_code=old_code, repaired_code=new_code,
        original_record={'id': 'q_test', 'type': 'number', 'answer': old_answer},
        repaired_record={'id': 'q_test', 'type': 'number', 'answer': new_answer},
        original_audit=old_audit, repaired_audit=new_audit, db_path=db,
    )


@pytest.mark.parametrize('filter_idx,key', [
    (0, RAW), (1, CANONICAL), (2, RAW), (3, RAW),
])
def test_filtered_count_distinct_proven_on_four_observed_sql_shapes(db, filter_idx, key):
    where = FILTERS[filter_idx]
    proof = check(db, original(where), distinct(where, key=key))
    assert proof['promote'], proof
    assert proof['reason'] == 'verified_filtered_distinct_order_count'
    assert proof['evidence']['preserved_filter'] is True
    expected_rows, expected_orders = (2, 1) if filter_idx == 2 else (3, 2)
    assert proof['evidence']['distinct_orders'] == expected_orders
    assert proof['evidence']['filtered_rows'] == expected_rows


def test_preserves_filter_even_when_whitespace_changes(db):
    where = FILTERS[0]
    new_where = where.replace(' AND ', '\n  and  ').replace(', ', ',   ')
    proof = check(db, original(where), distinct(new_where))
    assert proof['promote'] is True


@pytest.mark.parametrize('modified_where', [
    FILTERS[0].replace('2026-01-29', '2026-01-28'),
    FILTERS[0].replace("'completed'", "'returned'"),
    FILTERS[0] + ' AND "__order_status" = \'completed\'',
    FILTERS[0] + ' OR 1=1',
    FILTERS[0] + ' /* comment */',
    FILTERS[0] + ' UNION SELECT COUNT(*) FROM don_hang_chi_tiet',
])
def test_rejects_changed_or_unsupported_filters(db, modified_where):
    # No need to execute the potentially unsupported candidate: the gate must
    # reject it structurally, before running its constructed proof query.
    old, new = original(FILTERS[0]), distinct(modified_where)
    a0, a1 = audits(db, code(old), code(new))
    outcome = verify_order_count_promotion(
        original_code=code(old), repaired_code=code(new),
        original_record={'id':'q_test', 'type':'number','answer':3},
        repaired_record={'id':'q_test', 'type':'number','answer':2},
        original_audit=a0, repaired_audit=a1, db_path=db)
    assert not outcome['promote']


def test_rejects_wrong_numeric_candidate(db):
    proof = check(db, original(FILTERS[0]), distinct(FILTERS[0]), new_answer=999)
    assert not proof['promote']
    assert proof['reason'] == 'repaired_answer_not_independently_verified'


def test_rejects_raw_key_missing_a_filtered_order(db):
    # Order B exists only via forward-fill. COUNT(DISTINCT raw) misses it.
    with duckdb.connect(str(db)) as con:
        con.execute(f'UPDATE {TABLE} SET "{RAW}" = NULL WHERE "{RAW}" = \'B\'')
    proof = check(db, original(FILTERS[0]), distinct(FILTERS[0], key=RAW))
    assert not proof['promote']
    assert proof['reason'] == 'filtered_key_or_cardinality_proof_failed'


def test_rejects_raw_key_not_equal_to_canonical_despite_matching_counts(db):
    # Two distinct codes in raw and canonical do not mean the same order sets.
    with duckdb.connect(str(db)) as con:
        con.execute(f'UPDATE {TABLE} SET "{RAW}" = \'WRONG\' WHERE "{RAW}" = \'B\'')
    proof = check(db, original(FILTERS[0]), distinct(FILTERS[0], key=RAW))
    assert not proof['promote']


def test_rejects_missing_canonical_key_even_when_counts_reconcile(db):
    with duckdb.connect(str(db)) as con:
        con.execute(f'UPDATE {TABLE} SET "{CANONICAL}" = NULL WHERE "{RAW}" = \'B\'')
    proof = check(db, original(FILTERS[0]), distinct(FILTERS[0], key=RAW))
    assert not proof['promote']


def test_rejects_raw_key_blank_not_null(db):
    with duckdb.connect(str(db)) as con:
        con.execute(f'UPDATE {TABLE} SET "{RAW}" = \'\' WHERE "{RAW}" = \'B\'')
    proof = check(db, original(FILTERS[0]), distinct(FILTERS[0], key=RAW))
    assert not proof['promote']


def test_rejects_no_duplicates_inside_filter_even_if_global_sample_has_duplicates(db):
    with duckdb.connect(str(db)) as con:
        con.execute(f'UPDATE {TABLE} SET "{DATE}" = \'2026-02-01\' WHERE "{CANONICAL}" = \'A\'')
    proof = check(db, original(FILTERS[0]), distinct(FILTERS[0], key=RAW))
    assert not proof['promote']


def test_disallows_unsafe_predicate_grammar_without_db_execution():
    for expr in [
        'a = 1 OR b = 2', 'a = 1; DROP TABLE things',
        'a = CAST(2 AS INTEGER)', 'a = 2 -- comment',
        'a IN (SELECT code FROM x)', 'a = 1 AND (b = 2)',
    ]:
        tokens = _filter_tokens(expr)
        assert tokens is None or not _permitted_filter(tokens), expr
    for expr in FILTERS:
        tokens = _filter_tokens(expr)
        assert tokens and _permitted_filter(tokens), expr


def test_single_query_shape_disallows_join_and_group_by():
    assert _parse_single_count('SELECT COUNT(*) FROM orders o JOIN items i ON o.id=i.id', distinct=False) is None
    assert _parse_single_count('SELECT COUNT(DISTINCT key) FROM orders GROUP BY status', distinct=True) is None
    assert _parse_single_count('SELECT COUNT(*) FROM orders; DROP TABLE orders', distinct=False) is None

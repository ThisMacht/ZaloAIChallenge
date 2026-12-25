"""Research-only connection settings preserve production execution/vote semantics."""
from copy import deepcopy

import duckdb
import pytest

from datamate.agent.self_consistency import typed_vote_key
from scripts.replay_p5_execution import _ReplayPool


def database(path):
    with duckdb.connect(str(path)) as con:
        con.execute("CREATE TABLE items AS SELECT * FROM (VALUES ('Alpha', 100), ('Zulu', 300), ('Zulu', 200)) AS t(label, amount)")
    return path


@pytest.mark.parametrize('value', [True, False, 0, -1, 2, 1.0, '1'])
def test_cpu_replay_rejects_invalid_setting_before_spawn(monkeypatch, value):
    monkeypatch.setattr(_ReplayPool, '_new_pool', lambda self: pytest.fail('Invalid setting spawned workers'))
    with pytest.raises(ValueError, match='None or integer 1'):
        _ReplayPool(duckdb_threads=value)


@pytest.mark.parametrize('threads', [None, 1])
def test_replay_preserves_order_duplicates_units_and_read_only_database(tmp_path, threads):
    db = database(tmp_path/'synthetic.duckdb')
    with duckdb.connect(str(db), read_only=True) as con:
        default_threads = con.execute("SELECT current_setting('threads')").fetchone()[0]
    pool = _ReplayPool(max_workers=1, duckdb_threads=threads)
    def execute(code, qid): return pool.execute(code, db, qid, '2026-01-01')
    try:
        setting = execute("RESULT={'type':'number','answer':con.execute(\"SELECT current_setting('threads')\").fetchone()[0]}", 'q_setting')
        assert setting.ok and setting.record['answer'] == (default_threads if threads is None else 1)
        ordered = execute("RESULT={'type':'list','answer':[r[0] for r in con.execute('SELECT label FROM items ORDER BY amount DESC').fetchall()]}", 'q_order')
        assert ordered.ok and ordered.record['answer'] == ['Zulu', 'Zulu', 'Alpha']
        reverse = deepcopy(ordered.record); reverse['answer'].reverse()
        assert typed_vote_key(ordered.record, 'q_order') != typed_vote_key(reverse, 'q_order')
        money = execute("RESULT={'type':'number','answer':con.execute('SELECT SUM(amount) FROM items').fetchone()[0]}", 'q_money')
        assert money.ok and money.record['answer'] == 600
        ratio = execute("RESULT={'type':'number','answer':con.execute('SELECT SUM(amount)::DOUBLE/COUNT(*) FROM items').fetchone()[0]}", 'q_ratio')
        assert ratio.ok and ratio.record['answer'] == 200
        write = execute("con.execute(\"DELETE FROM items\"); RESULT={'type':'number','answer':0}", 'q_write')
        assert not write.ok
    finally:
        pool.close()
    with duckdb.connect(str(db), read_only=True) as con:
        assert con.execute('SELECT COUNT(*) FROM items').fetchone()[0] == 3


def test_thread_setting_does_not_hide_python_randomness(tmp_path):
    db = database(tmp_path/'random.duckdb')
    pool = _ReplayPool(max_workers=1, duckdb_threads=1)
    try:
        code = "import secrets\nRESULT={'type':'string','answer':secrets.token_hex(16)}"
        a, b = [pool.execute(code, db, 'q_random', '2026-01-01') for _ in range(2)]
        assert a.ok and b.ok and typed_vote_key(a.record, 'q_random') != typed_vote_key(b.record, 'q_random')
    finally:
        pool.close()

"""Independent worlds and negative controls; no competition answers are read."""
from copy import deepcopy
from types import SimpleNamespace

import duckdb
import pytest

from datamate.agent.graph_path import GuardedValuesTimeOfDayOrchestrator
from datamate.agent.line_grain import LineGrainGuardOrchestrator, verify_line_grain


RULES = '''| Luật | Mặc định |
| Số đơn | bỏ đơn hủy và đơn đã trả |
| Tên gọi, nhãn | File có mã thì theo mã |
'''
QUESTION = {'id': 'q_synthetic', 'business_id': 'synthetic_shop',
            'question': 'Có bao nhiêu đơn hàng?', 'as_of_date': '2026-01-15'}
CODE = '''query = 'SELECT COUNT(*) FROM lines'
r = con.execute(query).fetchone()
RESULT = {'type': 'number', 'answer': r[0]}
'''


def world(tmp_path, rows=None):
    db = tmp_path / 'world.duckdb'
    with duckdb.connect(str(db)) as con:
        con.execute('CREATE TABLE lines("Mã đơn" VARCHAR, d DATE, status VARCHAR)')
        con.executemany('INSERT INTO lines VALUES (?, ?, ?)', rows or [
            ('A', '2026-01-01', 'completed'), ('A', '2026-01-01', 'completed'),
            ('B', '2026-01-01', 'cancelled')])
    table = SimpleNamespace(table_name='lines', source_files=['sales.csv'],
                            raw_columns=['Mã đơn', 'd', 'status'], shadow_columns={}, date_columns=['d'])
    return SimpleNamespace(db_path=db, tables=[table],
                           readme_text='## Cột trong `sales.csv`\n- **Mã đơn**: mã đơn\n')


def verify(biz, code=CODE, answer=3, text=None, rules=RULES):
    return verify_line_grain(biz, {**QUESTION, 'question': text or QUESTION['question']},
                             {'type': 'number', 'answer': answer}, code, rules)


def test_direct_count_uses_documented_identity_and_complete_selected_population(tmp_path):
    biz = world(tmp_path)
    result = verify(biz)
    assert result['flagged'] and result['selected_rows'] == 3 and result['selected_orders'] == 2
    assert result['key_evidence']['source'] == 'README.md'
    assert result['order_key'] == 'Mã đơn'
    # Changing the requested population remains outside this guard's remit.
    code = 'q = "SELECT COUNT(*) FROM lines WHERE status=\'cancelled\'"\n' + CODE.replace("query = 'SELECT COUNT(*) FROM lines'", 'query=q')
    result = verify(biz, code, 1)
    assert not result['flagged'] and result['status'] == 'no_difference'


def test_repeated_markdown_headers_do_not_conflict_with_identity_policy(tmp_path):
    assert verify(world(tmp_path), rules=RULES + '\n## Another section\n| Luật | Mặc định |\n')['flagged']


@pytest.mark.parametrize('predicate', [
    "status IN ('completed','cancelled')", "d BETWEEN DATE '2026-01-01' AND DATE '2026-01-31'",
    "status = 'completed' OR status = 'cancelled'", "CAST(d AS DATE) <= DATE '2026-01-31'",
    "d IS NOT NULL", "NOT status = 'returned'",
])
def test_supported_predicates_and_alias_preserve_exact_population(tmp_path, predicate):
    sql = 'SELECT COUNT(*) AS n FROM lines AS l WHERE ' + predicate
    code = f'q={sql!r}\nRESULT={{"type":"number","answer":con.execute(q).fetchone()[0]}}'
    assert verify(world(tmp_path), code)['flagged']


@pytest.mark.parametrize('sql', [
    'SELECT COUNT(*) FROM (SELECT DISTINCT "Mã đơn" FROM lines)',
    'SELECT COUNT(DISTINCT "Mã đơn") FROM lines',
    'SELECT COUNT(*) FROM lines GROUP BY d',
    'WITH s AS (SELECT * FROM lines) SELECT COUNT(*) FROM s',
    'SELECT COUNT(*) FROM lines a JOIN lines b ON a."Mã đơn"=b."Mã đơn"',
    'SELECT COUNT(*) FROM lines LIMIT 1',
    "SELECT COUNT(*) FROM lines WHERE random() >= 0",
    "SELECT COUNT(*) FROM lines WHERE EXISTS (SELECT 1 FROM lines)",
    "SELECT COUNT(*) FROM read_csv_auto('arbitrary.csv')",
    "SELECT COUNT(*) FROM lines; DELETE FROM lines",
    'SELECT COUNT(*) FILTER (WHERE status IS NOT NULL) FROM lines',
    'SELECT COUNT(*) OVER () FROM lines',
])
def test_unsupported_sql_does_not_abstain(tmp_path, sql):
    code = f'q={sql!r}\nRESULT={{"type":"number","answer":con.execute(q).fetchone()[0]}}'
    assert not verify(world(tmp_path), code)['flagged']


def test_unused_count_cannot_taint_correct_result(tmp_path):
    code = CODE.replace("RESULT =", "n=con.execute('SELECT COUNT(DISTINCT \"Mã đơn\") FROM lines').fetchone()[0]\nRESULT =")
    code = code.replace("'answer': r[0]", "'answer': n")
    assert not verify(world(tmp_path), code, 2)['flagged']


@pytest.mark.parametrize('expression', ['r[0]-1', 'r[0]/1.5', 'int(r[0]/1.5)', '2', 'r[0] if True else 0'])
def test_compensating_arithmetic_and_independent_answers_do_not_abstain(tmp_path, expression):
    assert not verify(world(tmp_path), CODE.replace("'answer': r[0]", "'answer': " + expression), 2)['flagged']


@pytest.mark.parametrize('text', [
    'Có bao nhiêu đơn vị sản phẩm đã bán?', 'Có bao nhiêu dòng đơn hàng?',
    'Có bao nhiêu khách có đơn hàng?', 'Trung bình có bao nhiêu đơn hàng mỗi ngày?',
    'Tỷ lệ đơn hủy bên cửa hàng mẫu?', 'Có bao nhiêu ngày có đơn hàng?',
])
def test_mixed_or_unsupported_intents_stay_shadow(tmp_path, text):
    assert not verify(world(tmp_path), text=text)['flagged']


@pytest.mark.parametrize('rules', ['', RULES.replace('Số đơn', 'Khách hàng'),
    RULES.replace('bỏ đơn hủy và đơn đã trả', 'tính số dòng ghi, mỗi dòng là một đơn'),
    RULES + '| Số đơn | luật khác |\n', RULES.replace('File có mã thì theo mã', 'Đếm theo tên')])
def test_missing_conflicting_or_row_policy_does_not_abstain(tmp_path, rules):
    assert not verify(world(tmp_path), rules=rules)['flagged']


@pytest.mark.parametrize('rows', [
    [('A', '2026-01-01', 'ok'), ('B', '2026-01-01', 'ok')],
    [('A', '2026-01-01', 'ok'), ('A', '2026-01-02', 'ok'), ('B', '2026-01-01', 'ok')],
    [('A', '2026-01-01', 'ok'), (None, '2026-01-01', 'ok'), ('B', '2026-01-01', 'ok')],
    [('A', '2026-01-01', 'ok'), ('', '2026-01-01', 'ok'), ('B', '2026-01-01', 'ok')],
    [('A', '2026-01-01', 'ok'), ('A', None, 'ok'), ('B', '2026-01-01', 'ok')],
])
def test_unique_keys_missing_identity_and_reused_codes_do_not_abstain(tmp_path, rows):
    assert not verify(world(tmp_path, rows), answer=len(rows))['flagged']


def test_identity_is_not_guessed_from_header_or_compiler_ffill(tmp_path):
    biz = world(tmp_path)
    biz.readme_text = ''
    assert verify(biz)['reason'] == 'order_identity_not_documented'
    biz.readme_text = '## Cột trong `sales.csv`\n- **Mã đơn**: mã sản phẩm\n'
    assert not verify(biz)['flagged']


def test_binding_scope_and_date_evidence_are_required(tmp_path):
    biz = world(tmp_path)
    biz.tables[0].source_files.append('other.csv')
    assert not verify(biz)['flagged']
    biz.tables[0].source_files = ['sales.csv']
    biz.tables[0].date_columns = []
    assert verify(biz)['reason'] == 'identity_scope_dates_unknown'


def test_same_code_on_independent_files_or_sheets_does_not_merge_orders(tmp_path):
    biz = world(tmp_path, [('A', '2026-01-01', 'ok'), ('A', '2026-01-01', 'ok')])
    biz.tables[0].source_files = ['first.csv', 'second.csv']
    biz.readme_text = '## Cột trong `first.csv`, `second.csv`\n- **Mã đơn**: mã đơn\n'
    assert verify(biz, answer=2)['reason'] == 'cross_source_identity_scope_unknown'
    biz.tables[0].source_files = ['first.csv']
    biz.tables[0].source_sheets = ['branch_a', 'branch_b']
    assert not verify(biz, answer=2)['flagged']


@pytest.mark.parametrize('collision', [False, True])
def test_cross_file_identity_requires_observed_disjoint_namespaces(tmp_path, collision):
    biz = world(tmp_path)
    table = biz.tables[0]
    table.source_files = ['first.csv', 'second.csv']
    table.shadow_columns = {'__source_file': 'Compiler origin file'}
    table.is_union_view = True
    biz.readme_text = '## Cột trong `first.csv`, `second.csv`\n- **Mã đơn**: mã đơn\n'
    with duckdb.connect(str(biz.db_path)) as con:
        con.execute('ALTER TABLE lines ADD COLUMN __source_file VARCHAR')
        con.execute("UPDATE lines SET __source_file = CASE WHEN \"Mã đơn\"='A' THEN 'first.csv' ELSE 'second.csv' END")
        if collision:
            con.execute("UPDATE lines SET \"Mã đơn\"='A' WHERE __source_file='second.csv'")
    result = verify(biz)
    assert result['flagged'] is (not collision)
    if collision:
        assert result['reason'] == 'identity_missing_or_reused_across_scopes'
    else:
        assert result['identity_scope_columns'] == ['d', '__source_file']
        assert {h['source_file'] for h in result['key_documentation']} == {'first.csv', 'second.csv'}


def test_cross_sheet_identity_collision_is_unknown(tmp_path):
    biz = world(tmp_path)
    biz.tables[0].source_sheets = ['first', 'second']
    biz.tables[0].shadow_columns = {'__source_sheet': 'Compiler origin sheet'}
    with duckdb.connect(str(biz.db_path)) as con:
        con.execute('ALTER TABLE lines ADD COLUMN __source_sheet VARCHAR')
        con.execute("UPDATE lines SET __source_sheet=CASE WHEN rowid=0 THEN 'first' ELSE 'second' END")
    assert verify(biz)['reason'] == 'identity_missing_or_reused_across_scopes'


def test_blank_source_provenance_cannot_prove_unique_identity(tmp_path):
    biz = world(tmp_path)
    biz.tables[0].source_sheets = ['first', 'second']
    biz.tables[0].shadow_columns = {'__source_sheet': 'Compiler origin sheet'}
    with duckdb.connect(str(biz.db_path)) as con:
        con.execute('ALTER TABLE lines ADD COLUMN __source_sheet VARCHAR DEFAULT \'\'')
    assert not verify(biz)['flagged']
    biz.tables[0].source_sheets = []
    biz.tables[0].is_union_view = True
    assert not verify(biz, answer=2)['flagged']


@pytest.mark.parametrize('prefix', ['con = None\n', 'import os as con\n', 'RESULT = {}\nRESULT["answer"]=3\n',
                                     'if True:\n    x=1\n', 'def f():\n    return 3\n',
                                     'x=con.execute("DELETE FROM lines")\n',
                                     'x=mutate_connection()\n',
                                     'x=con.execute("SELECT 1; DELETE FROM lines")\n'])
def test_control_flow_mutation_and_rebinding_are_not_emulated(tmp_path, prefix):
    assert not verify(world(tmp_path), prefix + CODE)['flagged']


def test_mismatch_and_failed_db_proof_keep_original_answer(tmp_path):
    biz = world(tmp_path)
    assert verify(biz, answer=2)['reason'] == 'original_result_not_reproduced'
    biz.db_path = tmp_path / 'missing.duckdb'
    assert not verify(biz)['flagged']


@pytest.mark.parametrize('policy,expected_type', [('shadow', 'number'), ('abstain', 'abstain')])
def test_controller_calls_complete_parent_once_and_preserves_evidence(monkeypatch, tmp_path, policy, expected_type):
    original = {'id': QUESTION['id'], 'type': 'number', 'answer': 3}
    trace = SimpleNamespace(question_id=QUESTION['id'], final_record=deepcopy(original), sql_code=CODE,
                            consensus_status='single_sql', task_contract={'existing': True}, elapsed_ms=0)
    calls = []
    def parent(self, *args):
        calls.append(args)
        return [trace]
    monkeypatch.setattr(GuardedValuesTimeOfDayOrchestrator, 'solve_business_questions', parent)
    # Bypass engine/sandbox construction; this wrapper must make no additional calls.
    agent = LineGrainGuardOrchestrator.__new__(LineGrainGuardOrchestrator)
    agent.line_grain_policy = policy
    assert agent.solve_business_questions(world(tmp_path), RULES, None, [QUESTION]) == [trace]
    assert len(calls) == 1
    assert trace.final_record['type'] == expected_type
    assert trace.task_contract['existing'] is True
    assert trace.task_contract['line_grain_v1']['original_record'] == original
    assert trace.sql_code == CODE and trace.elapsed_ms > 0


def test_probes_do_not_modify_database_and_are_deterministic(tmp_path):
    biz = world(tmp_path)
    original = biz.db_path.read_bytes()
    assert verify(biz) == verify(biz)
    assert biz.db_path.read_bytes() == original


def test_research_mode_requires_opt_in_and_current_source():
    from datamate.provenance import inference_source_fingerprint
    from scripts.research_benchmark import validate_config
    config = dict(experiment='p5_line_grain', semantic_views_enabled=False,
                  mode='semantic_sql_repair_guarded_values_v2_time_of_day_line_grain_guarded',
                  inference_source_sha256=inference_source_fingerprint())
    validate_config(config)
    for changes in ({'semantic_views_enabled': True}, {'semantic_views_enabled': None},
                    {'experiment': 'other'}, {'inference_source_sha256': 'stale'}):
        with pytest.raises(ValueError):
            validate_config({**config, **changes})


def test_real_p3_generation_and_repairs_are_identical_with_guard(monkeypatch, tmp_path):
    from datamate.agent.executor import ExecutionOutcome

    biz = world(tmp_path)
    biz.dossier_markdown = 'Synthetic lines: Mã đơn, d, status'
    biz.global_min_date, biz.global_max_date = '2026-01-01', '2026-01-15'
    table = biz.tables[0]
    table.documented_column_roles = {}
    graph = SimpleNamespace(sha256='synthetic', retrieve=lambda _: {'value_matches': []})
    monkeypatch.setattr('datamate.agent.graph_path.BusinessGraph', lambda *args: graph)

    class Backend:
        tokenizer = SimpleNamespace(encode=lambda text, **kwargs: list(text))
        def __init__(self):
            self.calls = []
            self.last_generation_metadata = []
        def generate_batch(self, conversations, **kwargs):
            self.calls.append((deepcopy(conversations), kwargs))
            self.last_generation_metadata = [{} for _ in conversations]
            return ['```python\n' + CODE + '\n```' for _ in conversations]

    class Pool:
        def execute(self, *, code, question_id, **kwargs):
            return ExecutionOutcome(ok=True, record={'id': question_id, 'type': 'number', 'answer': 3},
                                    stdout='', error=None, elapsed_ms=1, code=code)
        def close(self):
            pass

    monkeypatch.setattr('datamate.agent.orchestrator.PersistentSandboxPool', lambda **kwargs: Pool())
    runs = []
    for cls, options in [(GuardedValuesTimeOfDayOrchestrator, {}),
                         (LineGrainGuardOrchestrator, {'line_grain_policy': 'shadow'}),
                         (LineGrainGuardOrchestrator, {'line_grain_policy': 'abstain'})]:
        backend = Backend()
        agent = cls(backend, sandbox_workers=1, **options)
        try:
            trace = agent.solve_business_questions(biz, RULES, None, [QUESTION])[0]
            runs.append((trace, backend.calls))
        finally:
            agent.close()
    assert runs[0][1] == runs[1][1] == runs[2][1]
    assert runs[0][0].final_record == runs[1][0].final_record
    assert runs[2][0].final_record == {'id': QUESTION['id'], 'type': 'abstain'}
    for trace, _ in runs[1:]:
        assert trace.sql_code == runs[0][0].sql_code
        assert trace.sql_attempts == runs[0][0].sql_attempts
        assert trace.retrieval_evidence == runs[0][0].retrieval_evidence

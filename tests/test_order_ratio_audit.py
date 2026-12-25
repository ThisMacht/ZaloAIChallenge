"""World-fact ratio invariants, without any dataset references or model calls."""
from types import SimpleNamespace

import duckdb
import pytest

from datamate import rt
from scripts.order_ratio_audit import _evaluate, _ratio_shape, ratio_formula, verify_order_ratio


QUESTION = dict(id='q_synthetic', question='Tỷ lệ đơn bị hủy tại cửa hàng mẫu?', as_of_date='2026-01-31')
DEN = "SELECT COUNT(*) FROM lines WHERE d BETWEEN DATE '2026-01-01' AND DATE '2026-01-31'"
NUM = DEN + " AND status='cancelled'"
CODE = f'''total = con.execute({DEN!r}).fetchone()[0]
cancelled = con.execute({NUM!r}).fetchone()[0]
if total == 0:
    percentage = 0.0
else:
    percentage = (cancelled / total) * 100
    percentage = rt.round_2dec(percentage)
RESULT = {{'id': QUESTION_ID, 'type':'percent', 'answer':percentage}}
'''


def world(tmp_path, cancelled_lines=2, completed_lines=1):
    db = tmp_path / 'ratio.duckdb'
    with duckdb.connect(str(db)) as con:
        con.execute('CREATE TABLE lines("Mã đơn" VARCHAR, d DATE, status VARCHAR)')
        rows = [('A', '2026-01-01', 'cancelled')] * cancelled_lines
        rows += [('B', '2026-01-01', 'completed')] * completed_lines
        if rows:
            con.executemany('INSERT INTO lines VALUES (?, ?, ?)', rows)
    table = SimpleNamespace(table_name='lines', source_files=['sales.csv'], source_sheets=['data'],
        raw_columns=['Mã đơn', 'd', 'status'], shadow_columns={}, date_columns=['d'], is_union_view=False)
    return SimpleNamespace(db_path=db, tables=[table],
        readme_text='## Cột trong `sales.csv`\n- **Mã đơn**: mã đơn\n- **status**: trạng thái đơn\n')


def check(biz, code=CODE, answer=66.67, rules='Synthetic rules'):
    return verify_order_ratio(biz, QUESTION, {'type':'percent', 'answer':answer}, code, rules)


@pytest.mark.parametrize('cancelled,completed', [(1,1), (2,2), (5,5), (7,7)])
def test_uniform_duplication_never_flags(tmp_path, cancelled, completed):
    result = check(world(tmp_path, cancelled, completed), answer=50)
    assert result['status'] == 'no_difference' and not result['flagged']
    assert result['raw_answer'] == result['order_weighted_answer'] == 50


@pytest.mark.parametrize('cancelled,completed', [(2,1), (1,3), (7,2)])
def test_nonuniform_duplication_has_conditional_grain_evidence_only(tmp_path, cancelled, completed):
    result = check(world(tmp_path, cancelled, completed), answer=rt.round_2dec(cancelled/(cancelled+completed)*100))
    assert result['flagged'] and result['order_weighted_answer'] == 50
    assert result['auto_abstain_eligible'] is False
    assert result['rulebook_policy_verified'] is False
    assert result['status_and_question_window_verified'] is False


def test_zero_denominator_does_not_invent_a_ratio(tmp_path):
    result = check(world(tmp_path,0,0), answer=0)
    assert result['status'] == 'no_difference' and not result['flagged']


@pytest.mark.parametrize('cancelled,completed,answer', [(2,0,100), (0,3,0)])
def test_empty_numerator_or_all_selected_orders_are_invariant(tmp_path, cancelled, completed, answer):
    assert not check(world(tmp_path,cancelled,completed), answer=answer)['flagged']


def test_nonuniform_duplication_can_leave_the_rounded_answer_unchanged(tmp_path):
    biz = world(tmp_path,1,0)
    with duckdb.connect(str(biz.db_path)) as con:
        con.execute("INSERT INTO lines SELECT CAST(i AS VARCHAR), DATE '2026-01-01', 'completed' FROM range(1,30000) t(i)")
        con.execute("INSERT INTO lines VALUES ('1', DATE '2026-01-01', 'completed')")
    result = check(biz, answer=0)
    assert result['status'] == 'no_difference' and not result['flagged']
    assert result['numerator']['selected_rows'] == 1
    assert result['denominator']['selected_rows'] == 30001
    assert result['denominator']['selected_orders'] == 30000


@pytest.mark.parametrize('formula', [
    '(cancelled / total) * 100', '100 * (cancelled / total)',
    '(cancelled * 100) / total', '(100 * cancelled) / total',
])
def test_supported_formula_reproduces_python_operation_order(tmp_path, formula):
    code = CODE.replace('(cancelled / total) * 100', formula)
    assert check(world(tmp_path), code)['flagged']


@pytest.mark.parametrize('change', [
    lambda c: c.replace('cancelled / total', 'cancelled / 3'),
    lambda c: c.replace('* 100', '* 10'),
    lambda c: c.replace('if total == 0', 'if cancelled == 0'),
    lambda c: c.replace('cancelled / total', '(cancelled - 1) / total'),
    lambda c: c.replace('rt.round_2dec(percentage)', 'round(percentage, 2)'),
    lambda c: 'rt=None\n' + c,
    lambda c: 'x=mutate_connection()\n' + c,
    lambda c: 'x=con.execute("DELETE FROM lines")\n' + c,
])
def test_unproved_formulas_and_side_effects_are_unknown(tmp_path, change):
    result = check(world(tmp_path), change(CODE))
    assert not result['flagged'] and result['status'] == 'unknown'


def test_unused_diagnostic_query_does_not_affect_lineage(tmp_path):
    code = 'unused=con.execute("SELECT COUNT(*) FROM lines").fetchone()[0]\n' + CODE
    assert check(world(tmp_path), code)['flagged']


def test_different_period_or_source_is_not_a_grain_proof(tmp_path):
    biz = world(tmp_path)
    code = CODE.replace(NUM, NUM.replace('2026-01-31','2026-01-15'))
    assert check(biz, code)['reason'] == 'not_same_base_population_plus_one_predicate'
    code = CODE.replace(NUM, NUM.replace('FROM lines', 'FROM other_lines'))
    assert check(biz, code)['reason'] == 'different_sources_or_aliases'
    code = CODE.replace(NUM, NUM.replace('FROM lines','FROM lines AS n'))
    assert check(biz, code)['reason'] == 'different_sources_or_aliases'


def test_correct_distinct_counts_and_distinct_subqueries_do_not_flag(tmp_path):
    biz = world(tmp_path)
    for code in [CODE.replace('COUNT(*)', 'COUNT(DISTINCT "Mã đơn")'),
                 CODE.replace('FROM lines', 'FROM (SELECT DISTINCT "Mã đơn", d, status FROM lines) s')]:
        assert not check(biz, code, 50)['flagged']


def test_incomplete_status_population_cannot_qualify(tmp_path):
    code = CODE.replace(DEN, DEN + " AND status!='returned'")
    assert not check(world(tmp_path), code)['flagged']


def test_status_disagreement_within_one_order_is_unknown(tmp_path):
    biz = world(tmp_path)
    with duckdb.connect(str(biz.db_path)) as con:
        con.execute("UPDATE lines SET status='completed' WHERE rowid=0")
    result = check(biz, answer=33.33)
    assert result['reason'] == 'numerator_splits_order_lines'


def test_unknown_status_on_any_selected_line_cannot_qualify(tmp_path):
    biz = world(tmp_path)
    with duckdb.connect(str(biz.db_path)) as con:
        con.execute('UPDATE lines SET status=NULL WHERE rowid=0')
    assert check(biz, answer=33.33)['reason'] == 'numerator_splits_order_lines'


def test_missing_identity_and_reused_order_code_fail_closed(tmp_path):
    biz = world(tmp_path)
    with duckdb.connect(str(biz.db_path)) as con:
        con.execute("UPDATE lines SET \"Mã đơn\"=NULL WHERE rowid=0")
    assert not check(biz)['flagged']
    with duckdb.connect(str(biz.db_path)) as con:
        con.execute("UPDATE lines SET \"Mã đơn\"='A',d=DATE '2026-01-02' WHERE rowid=0")
    assert not check(biz)['flagged']


def test_mismatched_stored_output_and_unrecognized_status_origin_are_unknown(tmp_path):
    biz = world(tmp_path)
    assert check(biz, answer=50)['reason'] == 'original_result_not_reproduced'
    biz.readme_text = biz.readme_text.replace('trạng thái đơn','ghi chú')
    assert check(biz)['reason'] == 'status_column_origin_unsupported'


def test_rulebook_changes_do_not_become_an_automatic_invariant(tmp_path):
    biz = world(tmp_path)
    before = biz.db_path.read_bytes()
    a = check(biz, rules='Tỷ lệ huỷ tính trên mọi đơn')
    b = check(biz, rules='Tỷ lệ huỷ chỉ tính trên đơn đã thanh toán')
    assert a == b and a['auto_abstain_eligible'] is False
    assert biz.db_path.read_bytes() == before


@pytest.mark.parametrize('text', [
    'Tỷ lệ đơn vị sản phẩm bị huỷ là bao nhiêu phần trăm?',
    'Tỷ lệ doanh thu đơn huỷ là bao nhiêu phần trăm?',
    'Tỷ lệ khách có đơn huỷ là bao nhiêu phần trăm?',
])
def test_non_order_ratio_intent_is_not_called_order_grain_evidence(tmp_path, text):
    result = verify_order_ratio(world(tmp_path), {**QUESTION,'question':text},
                               {'type':'percent','answer':66.67}, CODE, '')
    assert result['reason'] == 'ratio_intent_not_supported' and not result['flagged']


def test_conditional_expression_and_rounding_edge():
    code = CODE[:CODE.index('if total')] + '''
RESULT={'type':'percent','answer':0 if total==0 else rt.round_2dec(cancelled/total*100)}
'''
    formula = ratio_formula(code)
    assert _ratio_shape(formula) == (NUM,DEN)
    assert _evaluate(formula,{NUM:1,DEN:20000}) == .01


def test_qualification_keeps_every_record_and_emits_no_gpu_configs(tmp_path, monkeypatch):
    import hashlib
    import io
    import json
    import shutil
    import tarfile
    from scripts import qualify_line_grain as qualification

    biz = world(tmp_path)
    question = {**QUESTION, 'business_id': 'synthetic_shop'}
    record = {'id': question['id'], 'type': 'percent', 'answer': 66.67}
    trace = dict(question_id=question['id'], sql_code=CODE, final_record=record,
                 **{k: v for k, v in question.items() if k != 'id'})
    archive = tmp_path / 'evidence.tar.gz'
    raw = json.dumps(trace).encode()
    name = 'traces/' + question['id'] + '.json'
    manifest = json.dumps({'files': {name: {'sha256': hashlib.sha256(raw).hexdigest()}}}).encode()
    with tarfile.open(archive, 'w:gz') as tar:
        for path, data in [(name, raw), ('manifest.json', manifest)]:
            member = tarfile.TarInfo(path)
            member.size = len(data)
            tar.addfile(member, io.BytesIO(data))
    split = tmp_path / 'input'
    (split / 'data/synthetic_shop').mkdir(parents=True)
    (split / 'data/synthetic_shop/sales.csv').write_text('synthetic fixture\n')
    (split / 'rulebook.md').write_text('Synthetic rules')
    (split / 'calendar.csv').write_text('date\n2026-01-01\n')
    (split / 'answers.jsonl').write_text('INVALID: never decode, hash or copy')
    databases = tmp_path / 'frozen'
    databases.mkdir()
    shutil.copyfile(biz.db_path, databases / 'synthetic_shop.duckdb')
    study = tmp_path / 'study.json'
    study.write_text(json.dumps(dict(questions=[question], configs={'control': {'question_ids': [question['id']]}})))

    def compile_fixture(directory, *, db_path, **kwargs):
        shutil.copyfile(biz.db_path, db_path)
        return SimpleNamespace(**{**vars(biz), 'db_path': db_path, 'compile_seconds': 0}), None

    monkeypatch.setattr(qualification, 'compile_business', compile_fixture)
    monkeypatch.setattr(qualification, 'get_experiment_split', lambda: SimpleNamespace(development_businesses=['synthetic_shop']))
    out = tmp_path / 'qualification'
    qualification.qualify(SimpleNamespace(audit='ratio', study=study, archive=archive,
                                          split=split, databases=databases, output=out))
    result = json.loads((out / 'qualification.json').read_text())
    assert result['flagged'] == 1
    assert result['model_calls'] == result['labels_read'] == 0
    assert result['cases'][0]['baseline_record'] == result['cases'][0]['guarded_record'] == record
    assert {p.name for p in out.iterdir()} == {'qualification.json', 'provenance.json'}
    assert not any('answers' in p for p in result['input_sha256'])

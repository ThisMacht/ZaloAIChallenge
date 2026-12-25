import json
from pathlib import Path

import duckdb
import pytest

from scripts import p6_experiment as p6


def test_execution_audit_uses_both_snapshots_and_records_four_realizations(tmp_path):
    q=dict(id='q_a',business_id='synthetic',question='Total?',as_of_date='2025-01-01')
    code='RESULT={"type":"number","answer":con.execute("SELECT SUM(amount) FROM sales").fetchone()[0]}'
    record=dict(id=q['id'],type='number',answer=5)
    trace=dict(question_id=q['id'],business_id=q['business_id'],as_of_date=q['as_of_date'],question=q['question'],
        sql_code=code,sql_error=None,sql_record=record,final_record=record,task_contract={},
        sql_attempts=[dict(code=code,error=None,record=record)])
    cells={a:dict(traces={q['id']:trace},records={q['id']:record}) for a in ['control','treatment']}
    for arm in cells:
        path=tmp_path/f'cells/{arm}/databases/synthetic.duckdb';path.parent.mkdir(parents=True)
        con=duckdb.connect(str(path));con.execute('CREATE TABLE sales AS SELECT 2 AS amount UNION ALL SELECT 3');con.close()
    audit=p6.execution_audit(tmp_path,{'questions':[q]},cells)
    assert len(audit['cases'])==1 and len(audit['runs']['synthetic'][0])==4
    assert all(o['ok'] and o['record']['answer']==5 for o in audit['runs']['synthetic'][0])
    assert audit['analysis']['counts']['observed_uncertainty_questions']==0
    assert len(audit['observed_threads'])==4 and audit['labels_read']==audit['model_calls']==0
    con=duckdb.connect(str(tmp_path/'cells/treatment/databases/synthetic.duckdb'))
    con.execute('INSERT INTO sales VALUES (10)');con.close()
    with pytest.raises(ValueError,match='logical|different data'):p6.execution_audit(tmp_path,{'questions':[q]},cells)


def test_admission_failure_never_opens_reference_labels(tmp_path,monkeypatch):
    monkeypatch.setattr(p6,'admit',lambda *args:(_ for _ in ()).throw(ValueError('native evidence missing')))
    monkeypatch.setattr(p6.checks,'selected_gold',lambda *args:pytest.fail('Labels must remain closed'))
    with pytest.raises(ValueError,match='evidence missing'):
        p6.analyze(tmp_path,tmp_path,tmp_path/'out',tmp_path/'gold.jsonl')
    assert not (tmp_path/'out').exists()

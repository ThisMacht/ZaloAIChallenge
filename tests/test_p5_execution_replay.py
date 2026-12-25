"""Synthetic trace provenance and CPU replay controls; no real data/labels."""
import hashlib
import json

import duckdb
import pytest

from scripts.replay_p5_execution import load_cases, replay


def write(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data))
    return hashlib.sha256(path.read_bytes()).hexdigest()


def fixture(root, *, random=False):
    q = dict(id='q_fake', business_id='biz_fake', question='Synthetic', as_of_date='2026-01-01')
    study_hash = write(root/'study.json', {'questions': [q]})
    code = ("import secrets\nRESULT={'type':'string','answer':secrets.token_hex(16)}" if random
            else "RESULT={'type':'list','answer':[row[0] for row in con.execute('SELECT x FROM t ORDER BY x DESC').fetchall()]}")
    attempt = dict(code=code, error=None, record=dict(id=q['id'], type='list', answer=[3, 2, 2]))
    trace = dict(question_id=q['id'], **{k:v for k,v in q.items() if k!='id'},
                 sql_attempts=[attempt, dict(code='invalid', error='failure', record=None), attempt])
    path=root/'cells/one/traces/q_fake.json'
    digest=write(path, trace)
    write(root/'cells/one/manifest.json', {'files': {'traces/q_fake.json': {'sha256':digest}}})
    hashes={}
    for name in ['a','b']:
        path=root/f'{name}_biz_fake.duckdb'
        with duckdb.connect(str(path)) as con: con.execute('CREATE TABLE t AS SELECT * FROM (VALUES (2),(3),(2)) AS v(x)')
        hashes[name]=hashlib.sha256(path.read_bytes()).hexdigest()
    protocol=dict(input_business='biz_fake', source_study_sha256=study_hash, arms=['one'], databases=hashes,
                  gpu_launch_approved=False, design=dict(thread_settings=[None,1], databases=2,
                  fresh_pools_per_setting_per_database=2,pool_workers=4,timeout_seconds=10))
    return protocol


def test_replay_case_inventory_deduplicates_programs_but_checks_provenance(tmp_path):
    protocol=fixture(tmp_path)
    cases=load_cases(tmp_path,protocol)
    assert len(cases)==1 and len(cases[0]['origins'])==2
    assert 'ORDER BY x DESC' in cases[0]['code']
    (tmp_path/'cells/one/traces/q_fake.json').write_text('{}')
    with pytest.raises(ValueError,match='Frozen trace changed'): load_cases(tmp_path,protocol)


@pytest.mark.parametrize('random', [False,True])
def test_cpu_replay_qualifies_ordered_controls_but_not_python_randomness(tmp_path,monkeypatch,random):
    evidence=tmp_path/'evidence';protocol=fixture(evidence,random=random)
    path=tmp_path/'protocol.json';write(path,protocol)
    monkeypatch.setenv('PYTHONHASHSEED','0')
    report=replay(evidence,path,tmp_path/'result')
    assert report['labels_read']==report['model_calls']==0 and report['gpu_launch_approved'] is False
    assert report['original_P1_decision']=='BLOCKED' and report['replay_executions']==8
    assert report['decision']==('CPU_CANDIDATE_UNQUALIFIED' if random else 'CPU_CANDIDATE_QUALIFIED_PENDING_REVIEW')
    if not random:
        run=json.loads((tmp_path/'result/a_0_one.json').read_text())
        assert run['observed_threads']==1 and run['results'][0]['record']['answer']==[3,2,2]
    with pytest.raises(ValueError,match='fresh immutable'): replay(evidence,path,tmp_path/'result')

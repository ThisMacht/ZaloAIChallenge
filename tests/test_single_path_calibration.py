from dataclasses import asdict
import json

import pytest

from datamate.agent.orchestrator import QuestionTrace
from datamate.calibration.single_path import FEATURE_NAMES, SinglePathCalibrator, features, fit_reserved


def trace(qid='q_a', business='a', answer=2):
    return QuestionTrace(question_id=qid,business_id=business,as_of_date='2025-01-01',question='Total?',
        consensus_status='single_sql_uncalibrated',confidence=0.,final_record={'id':qid,'type':'number','answer':answer},
        sql_code='query',sql_record={'id':qid,'type':'number','answer':answer},sql_error=None,
        pandas_code='',pandas_record=None,pandas_error=None,elapsed_ms=1.)


def test_single_path_features_and_raw_candidate_survive_abstention():
    t=trace();f=features(asdict(t))
    assert len(f)==10 and f[1]==1 and f[7]==0
    t.sql_attempts=[{'phase':None},{'phase':None}]
    assert features(asdict(t))[7]==1
    c=SinglePathCalibrator([-2.]+[0.]*9)
    c.apply(t)
    assert t.final_record=={'id':'q_a','type':'abstain'}
    assert t.sql_record['answer']==2 and t.task_contract['calibration_v1']['raw_record']['answer']==2
    with pytest.raises(ValueError,match='already'):c.apply(t)


def test_calibration_schema_and_nonfinite_values_fail_closed(tmp_path):
    c=SinglePathCalibrator([0.]*10,enabled=False);p=tmp_path/'cal.json';c.save(p)
    assert SinglePathCalibrator.load(p).enabled is False
    obj=json.loads(p.read_text());obj['threshold']=.49;p.write_text(json.dumps(obj))
    with pytest.raises(ValueError,match='threshold'):SinglePathCalibrator.load(p)
    for weights in [[0.]*9,[float('nan')]*10,[True]*10]:
        with pytest.raises(ValueError):SinglePathCalibrator(weights)


def test_reserved_group_crossfit_and_leakage_guard():
    traces=[];gold={}
    for business in ['a','b','c','d']:
        for i in range(5):
            t=trace('q_'+business+str(i),business,answer=0 if i<3 else 2)
            traces.append(asdict(t));gold[t.question_id]={'id':t.question_id,'type':'number','answer':2}
    c,report=fit_reserved(traces,gold,{'a':'x','b':'x','c':'y','d':'y'},set('abcd'),{})
    assert report['questions']==20 and report['industries']==2 and report['threshold']==.5
    assert report['wrong_to_abstain']>=report['false_abstentions']
    assert sum(report['transitions'].values())==20 and len(c.weights)==len(FEATURE_NAMES)
    with pytest.raises(ValueError,match='reserved'):
        fit_reserved(traces,gold,{'a':'x','b':'x','c':'y','d':'y'},set('abc'),{})

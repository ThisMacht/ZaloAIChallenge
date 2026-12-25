"""Synthetic prospective B admission/scoring; no real labels, models or GPU."""
from copy import deepcopy
import json

import duckdb
import pytest

from scripts import analyze_p5_controller as legacy
from scripts import p5_controller_study as worker
from scripts import p5_option_b as b
from scripts.audit_p5_execution import collect_cases, summarize
from scripts.research_benchmark import atomic_json
from test_p5_controller_study import protocol, make_process


def b_protocol(n=12):
    p=protocol(n);p.update(schema=b.SCHEMA,option_b_policy=deepcopy(b.POLICY));return p


def test_policy_is_explicit_and_rejects_boolean_numeric_aliases():
    p=b_protocol();b.validate_policy(p)
    for key,value in [('version',True),('original_error_text',1),('threads',1)]:
        changed=deepcopy(p);changed['option_b_policy'][key]=value
        with pytest.raises(ValueError):b.validate_policy(changed)
    with pytest.raises(ValueError):b.validate_policy(protocol())


def test_v1_scoring_cannot_admit_b_without_sensitivity(tmp_path,monkeypatch):
    path=tmp_path/'study.json';atomic_json(path,b_protocol())
    monkeypatch.setattr(worker,'validate_study',lambda *a:None)
    monkeypatch.setattr(legacy,'validate_study',lambda *a:None)
    monkeypatch.setattr(legacy,'selected_gold',lambda *a:pytest.fail('No labels may open'))
    with pytest.raises(ValueError,match='sensitivity-aware'):
        legacy.analyze(path,[tmp_path/'missing'],tmp_path/'out')
    assert not (tmp_path/'out').exists()


def test_b_stops_on_changed_model_output_but_not_execution_only_difference(tmp_path,monkeypatch):
    seen=[]
    def run(cfg,*args,**kw):
        seen.append(cfg['name']);return dict(generated_sequences=1,backend_generation_calls=1)
    drift={'raw':False}
    def admit(root,cfg,p):
        triple=cfg['mode'].endswith('_k3');record=dict(id='q',type='list',answer=[2,1] if triple else [1,2])
        return dict(records={'q':record},signatures={'q':[dict(record=record,
            stages=[dict(record=record,error=None,code='same',raw_output=str(triple) if drift['raw'] else 'same')])]})
    monkeypatch.setattr(worker,'run',run);monkeypatch.setattr(legacy,'admit_cell',admit)
    worker.run_arms(b_protocol(),tmp_path,tmp_path,object(),1)
    assert len(seen)==6
    checks=json.loads((tmp_path/'generation_checks.json').read_text())
    assert checks['0']['pass_'] and not checks['0']['original_strict']['pass_']
    drift['raw']=True;seen.clear()
    with pytest.raises(ValueError,match='Coupling failed'):worker.run_arms(b_protocol(),tmp_path,tmp_path,object(),1)
    assert len(seen)==3


def test_conservative_vectors_and_null_keep_all_unknown_questions():
    left={'a':-1,'b':0};right={'a':1,'b':1};unknown={'a'}
    x,y=b.conservative(left,right,unknown)
    assert x=={'a':1,'b':0} and y=={'a':-1,'b':1}
    assert left['a']==-1 and right['a']==1
    hurdle,null=b.null_hurdle(left,right,unknown)
    assert null['observed_U_interval']==[-.5,1.5] and hurdle==1.5


def fake_audit(root, snapshots, manifest_path, protocol_path, output, **kwargs):
    p=json.loads((root/'study.json').read_text());questions={q['id']:q for q in p['questions']}
    cells={a:legacy.admit_cell(root/'cells'/a,cfg,p) for a,cfg in worker.configs(p).items()}
    cases,refs,skipped=collect_cases(cells,questions);output.mkdir()
    atomic_json(output/'cases.json',cases);atomic_json(output/'skipped.json',skipped)
    runs={}
    for business in sorted({q['business_id'] for q in questions.values()}):
        ids=[i for i,c in enumerate(cases) if c['business_id']==business];runs[business]={i:[] for i in ids}
        for arm in ['s1_1009','s3_1009']:
            for repeat in range(2):
                outcomes=[{k:cases[i]['origins'][0][k] for k in ['ok','record','error']} for i in ids]
                for i,out in zip(ids,outcomes):runs[business][i].append(out)
                atomic_json(output/f'{business}_{arm}_{repeat}.json',dict(case_ids=ids,outcomes=outcomes,observed_threads=4))
    result=summarize(cells,questions,cases,refs,skipped,runs,**kwargs)
    atomic_json(output/'analysis.json',result)
    atomic_json(output/'primary_source_matching.json',summarize(cells,questions,cases,refs,skipped,runs,compare_original_errors=True))
    checks=json.loads((root/'generation_checks.json').read_text())
    atomic_json(output/'generation.json',{s:{k:checks[s][k] for k in ('original_strict','diagnostic')} for s in ('0','1009')})
    from scripts.audit_p5_execution import logical_snapshot_check
    businesses=sorted({q['business_id'] for q in questions.values()})
    atomic_json(output/'logical_snapshots.json',{z:logical_snapshot_check(snapshots/f's1_1009/{z}.duckdb',snapshots/f's3_1009/{z}.duckdb') for z in businesses})
    atomic_json(output/'report.json',dict(labels_read=0,model_calls=0,missing_arms=[],completed_arms=list(cells),
        protocol_sha256=worker.sha(protocol_path),snapshot_manifest_sha256=worker.sha(manifest_path),
        questions=len(questions),businesses=len(businesses),unique_programs=len(cases),recorded_stages=sum(len(c['origins']) for c in cases)+len(skipped),
        replay_executions=4*len(cases),counts=result['counts'],runtime=dict(python=p['python'],packages=p['pins'])))


def fixture(tmp_path,monkeypatch):
    path=tmp_path/'study.json';p=protocol();atomic_json(path,p)
    root=tmp_path/'p1';make_process(root,path)
    p.update(schema=b.SCHEMA,option_b_policy=deepcopy(b.POLICY));atomic_json(path,p);atomic_json(root/'study.json',p)
    for name in ['runtime','summary']:
        value=json.loads((root/(name+'.json')).read_text());value['study_sha256']=worker.sha(path)
        atomic_json(root/(name+'.json'),value)
    (root/'manifest.json').unlink()
    monkeypatch.setattr(worker,'validate_study',lambda p,**kw:b.validate_policy(p))
    monkeypatch.setattr(b,'audit',fake_audit)
    cells={a:legacy.admit_cell(root/'cells'/a,cfg,p) for a,cfg in worker.configs(p).items()}
    checks={}
    for name,a,z in [('0','s1_0','s3_0'),('1009','s1_1009','s3_1009'),('g_repeat','g','g_repeat')]:
        checks[name]=worker.coupling_for_study(p,cells[a]['signatures'],cells[z]['signatures'],cells[a]['records'])
    atomic_json(root/'generation_checks.json',checks)
    for arm in cells:
        for business in {q['business_id'] for q in p['questions']}:
            db=root/f'cells/{arm}/databases/{business}.duckdb';db.parent.mkdir(exist_ok=True)
            with duckdb.connect(str(db)) as con:con.execute('CREATE TABLE synthetic AS SELECT 1 AS x')
    b.qualify_execution(root,p);worker.seal_process(root,root/'process.log')
    return path,root,p


def test_complete_b_admission_and_synthetic_scoring(tmp_path,monkeypatch):
    path,root,p=fixture(tmp_path,monkeypatch)
    result=b.admit_process(root,p,worker.sha(path))
    assert result['execution_audit']['uncertain_ids']==[]
    monkeypatch.setattr(legacy,'selected_gold',lambda *a:{q['id']:dict(id=q['id'],type='number',answer=2) for q in p['questions']})
    out=b.analyze(path,[root],tmp_path/'scores')
    assert out['decision']=='P1_PASS_REVIEW_REQUIRED' and out['labels_read']==12
    assert len(out['cells'])==2 and all(c['conservative_gates']['exceeds_noise_hurdle'] for c in out['cells'].values())


def test_missing_execution_evidence_blocks_before_labels(tmp_path,monkeypatch):
    path,root,p=fixture(tmp_path,monkeypatch);(root/'execution_audit.tar.gz').unlink()
    monkeypatch.setattr(legacy,'selected_gold',lambda *a:pytest.fail('No labels before execution admission'))
    result=b.analyze(path,[root],tmp_path/'blocked')
    assert result['decision']=='BLOCKED_ADMISSION' and result['labels_read']==0


def test_original_error_changes_expose_repair_feedback_and_business():
    from test_p5_option_b import questions,candidate
    q=questions();t={i:candidate(i,repair=True) for i in q}
    t['q_a']['sql_attempts'][0].update(error='original failure',record=None)
    cells={'g':dict(traces=t,records={i:t[i]['final_record'] for i in q})}
    cases,refs,skipped=collect_cases(cells,q)
    runs={'synthetic':{i:[{k:c['origins'][0][k] for k in ['ok','record','error']} for _ in range(4)] for i,c in enumerate(cases)}}
    for r in runs['synthetic'][0]:r['error']='different failure'
    result=summarize(cells,q,cases,refs,skipped,runs,compare_original_errors=True)
    assert result['counts']['branch_exposed_questions']==2
    assert 'original_error_text_change' in result['case_results'][0]['categories']


def test_positive_observed_scores_do_not_override_failed_sensitivity(tmp_path,monkeypatch):
    path,root,p=fixture(tmp_path,monkeypatch)
    actual=b.admit_process
    def uncertain(*args):
        result=actual(*args);result['execution_audit']['uncertain_ids']=[q['id'] for q in p['questions'][:8]]
        return result
    monkeypatch.setattr(b,'admit_process',uncertain)
    monkeypatch.setattr(legacy,'selected_gold',lambda *a:{q['id']:dict(id=q['id'],type='number',answer=2) for q in p['questions']})
    out=b.analyze(path,[root],tmp_path/'sensitivity')
    assert out['decision']=='INCONCLUSIVE'
    for cell in out['cells'].values():
        assert cell['overall']['s3']['correct']==12 and cell['overall']['g']['wrong']==12
        assert all(cell['observed_gates'].values()) and not all(cell['conservative_gates'].values())
        assert cell['observed']['transitions']['-1->1']==12


def test_rehashed_cpu_outcome_corruption_is_rejected_before_labels(tmp_path,monkeypatch):
    path,root,p=fixture(tmp_path,monkeypatch)
    from scripts.collect_research_evidence import verify_and_extract
    folder=tmp_path/'corrupt';archive=root/'execution_audit.tar.gz'
    verify_and_extract(archive.read_bytes(),worker.sha(archive),folder)
    row_path=next(folder.glob('biz_*_0.json'));row=json.loads(row_path.read_text())
    row['outcomes'][0]['record']['answer']=99;atomic_json(row_path,row)
    archive.unlink();b.pack_owned({f.name:f for f in folder.glob('*.json') if f.name!='manifest.json'},archive)
    manifest=json.loads((root/'manifest.json').read_text())
    manifest['files'][archive.name]=dict(bytes=archive.stat().st_size,sha256=worker.sha(archive))
    atomic_json(root/'manifest.json',manifest)
    monkeypatch.setattr(legacy,'selected_gold',lambda *a:pytest.fail('Corrupt CPU evidence must not open labels'))
    result=b.analyze(path,[root],tmp_path/'corrupt_analysis')
    assert result['decision']=='BLOCKED_ADMISSION' and result['labels_read']==0
    assert 'raw outcomes' in result['error']

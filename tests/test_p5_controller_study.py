"""Synthetic process evidence only: no real labels, models or GPU environment."""
from copy import deepcopy
import hashlib
import json
from pathlib import Path

import pytest

from datamate.agent.self_consistency import vote_three
from datamate.provenance import inference_source_fingerprint
from datamate.splits import get_experiment_split
from scripts import analyze_p5_controller as analyzer
from scripts import p5_controller_study as study
from scripts.research_benchmark import atomic_json, package_evidence
from scripts.research_benchmark import run as benchmark_run
from scripts.p5_native_pilot import token_sha


def protocol(n=12):
    businesses = list(get_experiment_split().development_businesses)
    questions = [dict(id=f'q_{i:x}', business_id=businesses[i % min(n, 16)],
                      as_of_date='2026-01-01', question='Có bao nhiêu đơn hàng?') for i in range(n)]
    return dict(schema='p5_controller_study_v1', gpu_launch_approved=False, schedule=[s[0] for s in study.SCHEDULE],
        questions=questions, inference_source_sha256=inference_source_fingerprint(), source_sha256=study.source_hashes(),
        pins=study.PINS, python='3.13.11', model_asset_sha256={'config.json': 'asset'},
        model_weight_sha256={'model.safetensors': 'weight'}, input_sha256={},
        gates=dict(noise_floor=.023, ci_lower=-.01, category_min_n=10, category_max_drop=.05,
                   minimum_touched_questions=10, minimum_touched_businesses=3,
                   runtime_review_slowdown=.20, bootstrap_draws=5000, bootstrap_seed=20261103),
        bounds=dict(processes=2, cells=12, sequences=29200, native_calls=832, decode_tokens=18688000),
        initial_prompts={q['id']: dict(sha256=hashlib.sha256(prompt(q).encode()).hexdigest(), tokens=1,
                                      token_sha256=token_sha([7])) for q in questions})


def prompt(q): return f"- **`question_id`**: `{q['id']}`"


def make_cell(root, cfg, p, *, raw_drift=False, helps=True):
    root.mkdir(parents=True); (root/'traces').mkdir(); (root/'native_calls').mkdir()
    triple = cfg['mode'].endswith('_k3'); n = 3 if triple else 1
    sp = dict(n=n, seed=cfg['seed'], temperature=cfg['temperature'], top_p=1.0, max_tokens=640)
    records, native = [], []
    for q in p['questions']:
        candidates, children = [], []
        for i in range(n):
            answer = 2 if triple and i > 0 and helps else 1
            text = f'RESULT={answer}' + (' # drift' if raw_drift else '')
            record = dict(id=q['id'], type='number', answer=answer)
            meta = dict(tokens_generated=1, prompt_tokens=1, native_call=1,
                        prompt_sha256=p['initial_prompts'][q['id']]['sha256'],
                        sampling={k: sp[k] for k in ('n', 'seed', 'temperature', 'top_p')})
            attempt = dict(raw_output=text, code=text, record=record, error=None, generation=meta)
            candidate = dict(question_id=q['id'], business_id=q['business_id'], as_of_date=q['as_of_date'],
                question=q['question'], sql_error=None, sql_code=text, sql_record=record,
                sql_attempts=[attempt], final_record=record, retrieval_evidence={}, elapsed_ms=5)
            candidates.append(candidate)
            children.append(dict(index=i, text=text, token_ids=[answer], finish_reason='stop', stop_reason=None))
        trace = deepcopy(candidates[0])
        if triple:
            result, vote = vote_three([dict(candidate_index=i, execution_ok=True, record=t['final_record'])
                                      for i, t in enumerate(candidates)], q['id'])
            trace = deepcopy(candidates[vote['selected_index']]); trace['final_record'] = result
            trace['task_contract'] = dict(self_consistency_v1=dict(**vote, candidates=candidates,
                diagnostic_path0_fallback=result, parent_seed=cfg['seed'], temperature=.3))
        atomic_json(root/'traces'/(q['id']+'.json'), trace)
        records.append(trace['final_record'])
        native.append(dict(prompt=prompt(q), prompt_token_ids=[7], candidates=children))
    atomic_json(root/'native_calls/call_000001.json', dict(status='returned', sampling=sp,
        requested_sequences=len(records)*n, prompts=[prompt(q) for q in p['questions']], outputs=native, elapsed_seconds=.2))
    runtime = dict(inference_source_sha256=p['inference_source_sha256'], shared_engine=True, parameters=14768307200,
        model=cfg['model'], revision=cfg['revision'], backend='vllm', vllm_batch_invariant='1', packages=p['pins'])
    summary = dict(runtime=runtime, question_ids=cfg['question_ids'], generated_sequences=len(records)*n,
        generated_tokens=len(records)*n, backend_generation_calls=1, elapsed_seconds=1)
    atomic_json(root/'config.json', cfg); atomic_json(root/'runtime.json', runtime)
    atomic_json(root/'summary.json', summary); atomic_json(root/'progress.json', dict(state='complete'))
    (root/'submission.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in records))
    package_evidence(root)


def make_process(root, study_path, process=1, *, bad_coupling=False, p1_manifest=None, helps=True):
    p = json.loads(study_path.read_text()); root.mkdir()
    (root/'study.json').write_bytes(study_path.read_bytes())
    configs = study.configs(p)
    for name, cfg in configs.items(): make_cell(root/'cells'/name, cfg, p, raw_drift=bad_coupling and name=='g_repeat', helps=helps)
    continuation = None
    if process == 2:
        (root/'continuation').mkdir()
        report=dict(decision='P1_PASS_REVIEW_REQUIRED',study_sha256=study.sha(study_path),process_manifest_sha256={'1':p1_manifest})
        atomic_json(root/'continuation/analysis.json',report)
        receipt=dict(approved=True,reviewer='synthetic',study_sha256=study.sha(study_path),p1_manifest_sha256=p1_manifest,
                     p1_analysis_sha256=study.sha(root/'continuation/analysis.json'))
        atomic_json(root/'continuation/approval.json',receipt)
        continuation=dict(p1_manifest_sha256=p1_manifest,analysis_sha256=study.sha(root/'continuation/analysis.json'),
                          approval_sha256=study.sha(root/'continuation/approval.json'))
    runtime = dict(process=process, pid=process, study_sha256=study.sha(study_path), labels_read=0,
        parameters=14768307200, python=p['python'], cuda='13.0', gpu='uuid, model, driver, 96, 0', packages=p['pins'],
        preflight_seconds=.1, load_seconds=.2,
        weights=dict(files={'model.safetensors': dict(sha256='weight')}), model_assets=p['model_asset_sha256'],
        env=dict(VLLM_BATCH_INVARIANT='1', VLLM_USE_FLASHINFER_SAMPLER='0'),
        fresh_cache_roots={k:f'/cache/{process}/{k}' for k in study.CACHE_KEYS},
        continuation=continuation)
    atomic_json(root/'runtime.json', runtime)
    atomic_json(root/'summary.json', dict(process=process, study_sha256=study.sha(study_path), labels_read=0,
        arm_names=list(configs), native_calls=6, sequences=len(p['questions'])*10, elapsed_seconds=6.3))
    atomic_json(root/'progress.json', dict(state='complete_pending_seal'))
    atomic_json(root/'cache_inventory.json', {k:['compiled'] for k in study.CACHE_KEYS})
    log=root.parent/(root.name+'.log'); log.write_text('Captured compile log\n')
    study.seal_process(root, log)


def test_configs_are_frozen_and_gpu_blocked_before_environment_checks(tmp_path,monkeypatch):
    p=protocol(610)
    monkeypatch.setattr(study,'registered_questions',lambda:deepcopy(p['questions']))
    study.validate_study(p)
    configs=study.configs(p)
    assert list(configs)==[s[0] for s in study.SCHEDULE]
    assert all(c['gpu_launch_approved'] is False for c in configs.values())
    path=tmp_path/'study.json'; atomic_json(path,p)
    with pytest.raises(ValueError, match='GPU launch remains blocked'):
        study.run_process(path, tmp_path/'missing_data', tmp_path/'gpu_output', 1)
    assert not (tmp_path/'gpu_output').exists()
    p['gates']['noise_floor']=.01
    with pytest.raises(ValueError, match='gates differ'): study.validate_study(p)


def test_another_development_cohort_cannot_be_scored(tmp_path,monkeypatch):
    p=protocol(610); registered=deepcopy(p['questions']); registered[0]['id']='q_fffffff'
    monkeypatch.setattr(study,'registered_questions',lambda:registered)
    path=tmp_path/'study.json'; atomic_json(path,p)
    monkeypatch.setattr(analyzer,'selected_gold',lambda *a:pytest.fail('Unregistered cohort must not access labels'))
    with pytest.raises(ValueError,match='registered exposed screen610'):
        analyzer.analyze(path,[tmp_path/'p1'],tmp_path/'analysis')


def test_generic_benchmark_cannot_load_an_unverified_study_engine(tmp_path,monkeypatch):
    p=protocol(); p['gpu_launch_approved']=True
    monkeypatch.setenv('VLLM_BATCH_INVARIANT','1')
    monkeypatch.setenv('VLLM_USE_FLASHINFER_SAMPLER','0')
    cfg=study.configs(p)['g']
    with pytest.raises(ValueError,match='shared, offline-verified'):
        benchmark_run(cfg,tmp_path,tmp_path/'out')
    assert not (tmp_path/'out').exists()


def test_run_arms_reuses_one_backend_and_preserves_schedule(tmp_path, monkeypatch):
    p=protocol(); seen=[]; backend=object()
    def run(cfg, split, out, **kwargs):
        assert kwargs['backend'] is backend
        seen.append((cfg['name'],cfg['seed'],cfg['temperature'],cfg['mode'].endswith('_k3')))
        return dict(generated_sequences=3,backend_generation_calls=1)
    monkeypatch.setattr(study,'run',run)
    monkeypatch.setattr(analyzer,'admit_cell',lambda *a:dict(records={'q':{}},
        signatures={'q':[dict(stages=[],record=dict(id='q',type='abstain'))]}))
    study.run_arms(p,tmp_path,tmp_path,backend,1)
    assert seen==[('p5_'+name,seed,temp,triple) for name,seed,temp,triple in study.SCHEDULE]


def test_coupling_failure_stops_before_more_gpu_arms(tmp_path,monkeypatch):
    seen=[]
    def run(cfg,*args,**kwargs):
        seen.append(cfg['name']); return dict(generated_sequences=1,backend_generation_calls=1)
    def admit(root,cfg,p):
        return dict(records={'q':{}},signatures={'q':[dict(stages=[dict(record=None,raw_output=str(cfg['mode'].endswith('_k3')))],
            record=dict(id='q',type='abstain'))]})
    monkeypatch.setattr(study,'run',run); monkeypatch.setattr(analyzer,'admit_cell',admit)
    with pytest.raises(ValueError,match='Coupling failed'):
        study.run_arms(protocol(),tmp_path,tmp_path,object(),1)
    assert seen==['p5_g','p5_s1_0','p5_s3_0']


def test_cost_overflow_stops_before_next_arm(tmp_path,monkeypatch):
    calls=[]
    def run(*args,**kwargs):
        calls.append(1); return dict(generated_sequences=999,backend_generation_calls=1)
    monkeypatch.setattr(study,'run',run)
    with pytest.raises(ValueError,match='cost exceeded'): study.run_arms(protocol(),tmp_path,tmp_path,object(),1)
    assert len(calls)==1


@pytest.mark.parametrize('change',['native_seed','orphan','wrong_vote','reported_cost'])
def test_cell_admission_rejects_corrupt_cost_or_vote(tmp_path,change):
    p=protocol(); cfg=study.configs(p)['s3_0']; root=tmp_path/'cell'; make_cell(root,cfg,p)
    if change in ('native_seed','orphan'):
        path=root/'native_calls/call_000001.json'; data=json.loads(path.read_text())
        if change=='native_seed': data['sampling']['seed']=1009
        else: data['outputs'][0]['candidates'].append(dict(data['outputs'][0]['candidates'][0]))
    elif change=='wrong_vote':
        path=root/'traces/q_0.json'; data=json.loads(path.read_text()); data['final_record']['answer']=1
    else:
        path=root/'summary.json'; data=json.loads(path.read_text()); data['generated_tokens']+=1
    atomic_json(path,data)
    with pytest.raises(ValueError): analyzer.admit_cell(root,cfg,p)


def test_two_execution_repairs_are_rejected_even_under_total_sequence_bound(tmp_path):
    p=protocol(); cfg=study.configs(p)['s1_0']; root=tmp_path/'cell'; make_cell(root,cfg,p)
    trace_path=root/'traces/q_0.json'; trace=json.loads(trace_path.read_text())
    original=json.loads((root/'native_calls/call_000001.json').read_text())
    for call in (2,3):
        journal=deepcopy(original); text=original['prompts'][0]+f' repair {call}'
        journal['prompts']=[text]; journal['requested_sequences']=1
        journal['outputs']=[deepcopy(original['outputs'][0])]; journal['outputs'][0]['prompt']=text
        atomic_json(root/'native_calls'/f'call_{call:06d}.json',journal)
        attempt=deepcopy(trace['sql_attempts'][0]); attempt['generation'].update(native_call=call,
            prompt_sha256=hashlib.sha256(text.encode()).hexdigest())
        trace['sql_attempts'].append(attempt)
    atomic_json(trace_path,trace)
    with pytest.raises(ValueError,match='repair count exceeded'): analyzer.admit_cell(root,cfg,p)


@pytest.mark.parametrize('bad',['manifest','coupling'])
def test_admission_failure_blocks_all_label_reads(tmp_path,monkeypatch,bad):
    p=protocol(); path=tmp_path/'study.json'; atomic_json(path,p)
    root=tmp_path/'p1'; make_process(root,path,bad_coupling=bad=='coupling')
    if bad=='manifest': (root/'process.log').write_text('tampered')
    monkeypatch.setattr(analyzer,'validate_study',lambda *a:None)
    monkeypatch.setattr(analyzer,'selected_gold',lambda *a:pytest.fail('Labels accessed before admission'))
    result=analyzer.analyze(path,[root],tmp_path/'report')
    assert result['decision']=='BLOCKED_ADMISSION' and result['labels_read']==0


def test_two_process_analysis_reports_null_all_cells_and_false_abstentions(tmp_path,monkeypatch):
    p=protocol(); path=tmp_path/'study.json'; atomic_json(path,p)
    a,b=tmp_path/'p1',tmp_path/'p2'; make_process(a,path)
    make_process(b,path,2,p1_manifest=study.sha(a/'manifest.json'))
    monkeypatch.setattr(analyzer,'validate_study',lambda *a:None)
    seen=[]
    def gold(*args):
        seen.append(1); return {q['id']:dict(id=q['id'],type='number',answer=2) for q in p['questions']}
    monkeypatch.setattr(analyzer,'selected_gold',gold)
    result=analyzer.analyze(path,[a,b],tmp_path/'report')
    assert len(seen)==1 and result['labels_read']==len(p['questions'])
    assert result['null_comparison']['right_minus_left_pa']==0
    assert len(result['null_comparison']['transitions'])==9
    assert len(result['cells'])==4 and result['decision']=='KEEP_CANDIDATE_REVIEW_REQUIRED'
    for cell in result['cells'].values():
        assert cell['versus_greedy']['right_minus_left_pa']==2
        assert sum(v['delta_pa_contribution'] for v in cell['decomposition_g'].values())==2


def test_p1_analysis_requests_review_never_auto_approves_p2(tmp_path,monkeypatch):
    p=protocol(); path=tmp_path/'study.json'; atomic_json(path,p)
    a=tmp_path/'p1'; make_process(a,path)
    monkeypatch.setattr(analyzer,'validate_study',lambda *a:None)
    monkeypatch.setattr(analyzer,'selected_gold',lambda *a:{q['id']:dict(type='number',answer=2) for q in p['questions']})
    result=analyzer.analyze(path,[a],tmp_path/'report')
    assert result['decision']=='P1_PASS_REVIEW_REQUIRED'
    receipt=tmp_path/'report/continuation_request.json'
    assert json.loads(receipt.read_text())['approved'] is False
    with pytest.raises(ValueError,match='not approved'):
        study.check_continuation(path,a,tmp_path/'report/report.json',receipt)
    data=json.loads(receipt.read_text()); data.update(approved=True,reviewer='synthetic reviewer'); atomic_json(receipt,data)
    study.check_continuation(path,a,tmp_path/'report/report.json',receipt)
    (a/'process.log').write_text('modified after approval')
    with pytest.raises(ValueError,match='evidence changed'):
        study.check_continuation(path,a,tmp_path/'report/report.json',receipt)


def test_noise_band_gate_and_strict_positive_s1():
    quality=dict(right_minus_left_pa=.023,business_cluster_percentile_interval_95=[0,.1],regressed_categories=[])
    single=dict(right_minus_left_pa=.02)
    coverage=dict(final_records_changed=10,changed_businesses=3)
    assert analyzer.cell_decision(quality,single,.023,coverage)[0]=='INCONCLUSIVE'
    quality['right_minus_left_pa']=.04
    assert analyzer.cell_decision(quality,single,.023,coverage)[0]=='PASS'
    single['right_minus_left_pa']=0
    assert analyzer.cell_decision(quality,single,.023,coverage)[0]=='REJECT'
    assert analyzer.cell_decision(quality,single,.023,dict(final_records_changed=10,changed_businesses=1))[0]=='INCONCLUSIVE'


@pytest.mark.parametrize('helps,gold_value,expected',[(False,2,'INCONCLUSIVE'),(True,1,'REJECT')])
def test_p1_failed_gate_never_requests_p2(tmp_path,monkeypatch,helps,gold_value,expected):
    p=protocol(); path=tmp_path/'study.json'; atomic_json(path,p)
    root=tmp_path/'p1'; make_process(root,path,helps=helps)
    monkeypatch.setattr(analyzer,'validate_study',lambda *a:None)
    monkeypatch.setattr(analyzer,'selected_gold',lambda *a:{q['id']:dict(type='number',answer=gold_value) for q in p['questions']})
    assert analyzer.analyze(path,[root],tmp_path/'report')['decision']==expected
    assert not (tmp_path/'report/continuation_request.json').exists()


def test_all_nine_transitions_and_false_abstention_accounting():
    pairs=[(a,b) for a in (1,-1,0) for b in (1,-1,0)]
    left={str(i):a for i,(a,b) in enumerate(pairs)}; right={str(i):b for i,(a,b) in enumerate(pairs)}
    questions={i:dict(business_id='synthetic',question='Synthetic total') for i in left}
    records=lambda values:{i:dict(type='abstain' if v==0 else 'number',answer=v) for i,v in values.items()}
    report=analyzer.paired(left,right,questions)
    assert len(report['transitions'])==9 and set(report['transitions'].values())=={1}
    parts=analyzer.decomposition(left,right,records(left),records(right))
    assert parts['answered_to_abstain']['n']==2
    assert sum(v['delta_pa_contribution'] for v in parts.values())==0


@pytest.mark.parametrize('kind,answer,permuted,passes',[
    ('table',dict(columns=['item'],rows=[['A'],['B']]),dict(columns=['item'],rows=[['B'],['A']]),True),
    ('list',['A','B'],['B','A'],False),
    ('table',dict(columns=['item'],rows=[['A'],['A']]),dict(columns=['item'],rows=[['A']]),False)])
def test_coupling_applies_typed_equality_to_every_stage_record(kind,answer,permuted,passes):
    left=dict(stages=[dict(record=dict(id='q',type=kind,answer=answer),raw_output='same',error=None)],
              record=dict(id='q',type=kind,answer=answer))
    right=deepcopy(left); right['stages'][0]['record']['answer']=permuted; right['record']['answer']=permuted
    result=analyzer.compare_coupling({'q':[left]},{'q':[right]},['q'])
    assert result['pass_'] is passes
    if passes: assert result['typed_equal_record_variations']==['q']


def test_coupling_still_rejects_raw_token_or_error_changes_with_equal_records():
    left=dict(stages=[dict(record=None,raw_output='same',error='same',output_tokens_sha256='a')],record=dict(id='q',type='abstain'))
    for field in ('raw_output','error','output_tokens_sha256'):
        right=deepcopy(left);right['stages'][0][field]='changed'
        assert not analyzer.compare_coupling({'q':[left]},{'q':[right]},['q'])['pass_']

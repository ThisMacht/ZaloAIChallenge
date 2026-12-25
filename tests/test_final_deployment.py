import hashlib
import json
from pathlib import Path

import pytest

from datamate import deployment as d
from datamate.agent.graph_path import GuardedValuesTimeOfDayOrchestrator
from datamate.calibration.single_path import SinglePathCalibrator
from datamate.provenance import inference_source_fingerprint


def manifest(tmp_path,calibrated=False,tp=1):
    primary=tmp_path/'primary';primary.mkdir(exist_ok=True)
    names=[f'model-{i:05d}-of-00008.safetensors' for i in range(1,9)]+[
        'config.json','tokenizer_config.json','tokenizer.json','vocab.json','merges.txt',
        'generation_config.json','model.safetensors.index.json']
    for n in names:(primary/n).write_bytes(b'synthetic fixture, never loaded as a model')
    m=dict(schema=d.SCHEMA,inference=dict(controller=d.CONTROLLER,backend='vllm',max_tokens=640,
        context_tokens=32768,thinking=False,seed=0,temperature=0.,repair=True,semantic_views_enabled=False,
        semantic_views_scope='order_lines',sandbox_workers=4,tensor_parallel_size=tp,gpu_memory_utilization=.88,
        dtype='bfloat16',enable_prefix_caching=True),model=dict(path='primary',id='Qwen/Qwen3-14B',
        revision='40c069824f4251a91eefaf281ebe4c544efd3e18',parameters=14768307200,
        files={n:d.sha(primary/n) for n in names}),example_bank=None,
        runtime=dict(python='3.13.11',cuda=d.RUNTIME_CUDA,packages=dict(d.RUNTIME_PACKAGES),env={
            'VLLM_BATCH_INVARIANT':'1','VLLM_USE_FLASHINFER_SAMPLER':'0','PYTHONHASHSEED':'0',
            'HF_HUB_OFFLINE':'1','TRANSFORMERS_OFFLINE':'1'}),
        inference_source_sha256=inference_source_fingerprint(),calibration=None)
    if calibrated:
        c=SinglePathCalibrator([1.]+[0.]*9,provenance=dict(source='fresh_final_single_path_reserved_calibration',
            inference_manifest_sha256=d.inference_hash(m),inference_source_sha256=m['inference_source_sha256']))
        c.save(tmp_path/'calibrator.json');m['calibration']=dict(path='calibrator.json',sha256=d.sha(tmp_path/'calibrator.json'))
    path=tmp_path/'deployment.json';path.write_text(json.dumps(m));return path,m


def test_final_manifest_asset_calibrator_and_profile_binding(tmp_path):
    path,m=manifest(tmp_path,calibrated=True)
    assert d.load_manifest(path,verify_assets=True)==m
    changed={**m,'inference':{**m['inference'],'tensor_parallel_size':2}}
    path.write_text(json.dumps(changed))
    with pytest.raises(ValueError,match='different final'):d.load_manifest(path)
    path.write_text(json.dumps(m));(tmp_path/'primary/model-00001-of-00008.safetensors').write_bytes(b'corrupt')
    with pytest.raises(ValueError,match='asset changed'):d.load_manifest(path,verify_assets=True)


def test_raw_collection_is_explicit_and_original_prompt_hooks_are_used(tmp_path):
    path,m=manifest(tmp_path)
    with pytest.raises(ValueError,match='calibration is required'):d.load_manifest(path)
    actor=d.make_orchestrator(object(),path,collect_traces=True)
    try:
        assert type(actor) is GuardedValuesTimeOfDayOrchestrator
        assert actor.calibrator is None and actor.max_gen_tokens==640
    finally:actor.close()


def test_line_grain_controller_is_explicit_and_invalidates_baseline_calibrator(tmp_path):
    from datamate.agent.line_grain import LineGrainGuardOrchestrator
    path,m=manifest(tmp_path,calibrated=True)
    m['inference']['controller']=d.LINE_GRAIN_CONTROLLER
    path.write_text(json.dumps(m))
    with pytest.raises(ValueError,match='different final configuration'):
        d.load_manifest(path)
    actor=d.make_orchestrator(object(),path,collect_traces=True)
    try:
        assert type(actor) is LineGrainGuardOrchestrator
        assert actor.line_grain_policy == 'abstain'
    finally:actor.close()


def test_calibration_follows_guard_and_cannot_restore_its_abstention(tmp_path,monkeypatch):
    from datamate.agent.orchestrator import QuestionTrace
    from datamate.agent.line_grain import LineGrainGuardOrchestrator
    path,m=manifest(tmp_path)
    m['inference']['controller']=d.LINE_GRAIN_CONTROLLER
    c=SinglePathCalibrator([1.]+[0.]*9,provenance=dict(source='fresh_final_single_path_reserved_calibration',
        inference_manifest_sha256=d.inference_hash(m),inference_source_sha256=m['inference_source_sha256']))
    c.save(tmp_path/'calibrator.json')
    m['calibration']=dict(path='calibrator.json',sha256=d.sha(tmp_path/'calibrator.json'))
    path.write_text(json.dumps(m))
    record={'id':'q_fixture','type':'abstain'}
    trace=QuestionTrace(question_id='q_fixture',business_id='synthetic',as_of_date='2026-01-01',
        question='Count orders?',consensus_status='single_sql_line_grain_abstain',confidence=0.,
        final_record=record.copy(),sql_code='',sql_record=None,sql_error=None,
        pandas_code='',pandas_record=None,pandas_error=None,task_contract={})
    monkeypatch.setattr(LineGrainGuardOrchestrator,'solve_business_questions',lambda *a,**k:[trace])
    actor=d.make_orchestrator(object(),path)
    try:
        assert isinstance(actor,d.CalibratedLineGrainP3)
        assert actor.solve_business_questions(None,None,None,[]) == [trace]
        assert trace.final_record == record
    finally:actor.close()


def test_manifest_refuses_bad_paths_counts_and_unknown_settings(tmp_path):
    path,m=manifest(tmp_path)
    for key,value in [('max_tokens',640.),('semantic_views_enabled',True),('seed',False)]:
        changed={**m,'inference':{**m['inference'],key:value}};path.write_text(json.dumps(changed))
        with pytest.raises(ValueError):d.load_manifest(path,calibrated=False)
    with pytest.raises(ValueError):d.asset_path(tmp_path,'../outside')
    changed={**m,'model':{**m['model'],'parameters':15000000001}};path.write_text(json.dumps(changed))
    with pytest.raises(ValueError,match='parameter count'):d.load_manifest(path,calibrated=False)


def test_cli_defaults_and_override_guard_before_outputs_or_model(tmp_path,monkeypatch):
    from datamate import cli
    path,m=manifest(tmp_path,calibrated=True)
    monkeypatch.setenv('DATAMATE_DEPLOYMENT_JSON',str(path))
    monkeypatch.setenv('CUDA_VISIBLE_DEVICES','0')
    monkeypatch.setattr(d,'verify_runtime',lambda m:None)
    args=cli.build_arg_parser().parse_args(['predict','--result-dir',str(tmp_path/'result')])
    assert args.backend=='vllm' and args.num_gpus==1 and args.no_data_parallel and args.disable_thinking
    cli._apply_final_manifest(args)
    assert args.seed==0 and args.temperature==0. and args.model_revision==m['model']['revision']
    args.max_gen_tokens=1024
    with pytest.raises(ValueError,match='override'):cli.cmd_predict(args)
    assert not (tmp_path/'result').exists()


def test_entrypoint_leaves_output_creation_to_validated_cli(tmp_path):
    import os
    import subprocess
    bin_dir=tmp_path/'bin';bin_dir.mkdir()
    python=bin_dir/'python3'
    python.write_text('#!/bin/sh\n[ ! -e "$RESULT_DIR/logs" ] || exit 11\n'
        '[ "$VLLM_BATCH_INVARIANT" = 1 ] || exit 12\n'
        '[ "$VLLM_USE_FLASHINFER_SAMPLER" = 0 ] || exit 13\n'
        'printf "%s\\n" "$@"\n')
    python.chmod(0o755)
    env={**os.environ,'PATH':str(bin_dir)+':'+os.environ['PATH'],
         'RESULT_DIR':str(tmp_path/'results'),'DATA_DIR':str(tmp_path/'inputs')}
    result=subprocess.run(['bash',str(Path(__file__).resolve().parents[1]/'predict.sh')],env=env,
                          capture_output=True,text=True,check=True)
    assert 'datamate.cli\npredict\n--data-dir\n' in result.stdout
    assert not (tmp_path/'results').exists()


def test_stage_only_registered_calibration_inputs_without_labels(tmp_path,monkeypatch):
    from types import SimpleNamespace
    from scripts import prepare_p8_delivery as p8
    path,m=manifest(tmp_path)
    monkeypatch.setattr(p8,'get_experiment_split',lambda:SimpleNamespace(calibration_businesses=('fixture',)))
    train=tmp_path/'train';(train/'data/fixture').mkdir(parents=True)
    (train/'data/fixture/input.csv').write_text('quantity\n2\n')
    (train/'rulebook.md').write_text('Synthetic rules')
    (train/'calendar.csv').write_text('date\n2025-01-01\n')
    (train/'answers.jsonl').write_text('INVALID: must never be decoded or copied')
    (train/'questions.jsonl').write_text(json.dumps(dict(id='q_fixture',business_id='fixture',question='Count?',as_of_date='2025-01-01'))+'\n')
    protocol=tmp_path/'protocol.json'
    protocol.write_text(json.dumps(dict(calibration=dict(business_ids=['fixture'],question_ids=['q_fixture']))))
    out=tmp_path/'calibration_inputs'
    report=p8.stage_calibration(train,out,path,protocol)
    assert report['labels_read']==0 and not (out/'answers.jsonl').exists()
    receipt=json.loads((tmp_path/'calibration_inputs_receipt.json').read_text())
    assert receipt['inference_manifest_sha256']==d.inference_hash(m)
    assert set(receipt['input_sha256'])=={'questions.jsonl','rulebook.md','calendar.csv','data/fixture/input.csv'}
    with pytest.raises(FileExistsError):p8.stage_calibration(train,out,path,protocol)
    protocol.write_text(json.dumps(dict(calibration=dict(business_ids=['fixture'],question_ids=['wrong']))))
    with pytest.raises(ValueError,match='registration'):
        p8.stage_calibration(train,tmp_path/'bad',path,protocol)
    assert not (tmp_path/'bad').exists()


def test_both_cli_paths_use_the_shared_factory(tmp_path,monkeypatch,capsys):
    from datamate import cli
    from types import SimpleNamespace
    path,_=manifest(tmp_path,calibrated=True)
    monkeypatch.setenv('DATAMATE_DEPLOYMENT_JSON',str(path))
    monkeypatch.setenv('CUDA_VISIBLE_DEVICES','0')
    monkeypatch.setattr(d,'verify_runtime',lambda m:None)
    def record_runtime(args,backend,result_dir):
        (result_dir/'inference_runtime.json').write_text('{"labels_read":0}')
    monkeypatch.setattr(cli,'_record_final_runtime',record_runtime)
    calls=[]
    backend_calls=[]
    class Orch:
        def run_split(self,*,output_submission_path,on_trace=None,**kw):
            assert kw['semantic_views_enabled'] is False and kw['semantic_views_scope']=='order_lines'
            record={'id':'q_a','type':'number','answer':2}
            Path(output_submission_path).write_text(json.dumps(record)+'\n')
            if kw.get('logs_dir'):
                Path(kw['logs_dir']).mkdir(parents=True,exist_ok=True)
                (Path(kw['logs_dir'])/'q_a.json').write_text('{}')
            if on_trace:on_trace(SimpleNamespace(final_record=record))
        def close(self):pass
    backend=SimpleNamespace(close=lambda:None)
    monkeypatch.setattr(d,'make_orchestrator',lambda b,p,**kw:calls.append((b,p,kw)) or Orch())
    monkeypatch.setattr(cli,'_build_inference_backend',lambda **kw:backend_calls.append(kw) or backend)
    data=tmp_path/'data';data.mkdir();(data/'questions.jsonl').write_text(json.dumps(dict(
        id='q_a',business_id='synthetic',question='Total?',as_of_date='2025-01-01'))+'\n')
    args=cli.build_arg_parser().parse_args(['predict','--data-dir',str(data),'--result-dir',str(tmp_path/'result')])
    out=tmp_path/'result'
    out.mkdir()
    (out/'mounted.txt').write_text('keep')
    cli.cmd_predict(args)
    assert 'result directory is not empty' in capsys.readouterr().out
    assert (out/'mounted.txt').read_text()=='keep'
    assert json.loads((out/'submission.jsonl').read_text())['answer']==2
    final=tmp_path/'worker_final.jsonl';final.write_text('')
    spec={**vars(args),'gpu_id':0,'business_ids':['synthetic'],'question_ids':['q_a'],
          'logs_dir':str(tmp_path/'logs'),'shard_submission_path':str(tmp_path/'shard.jsonl'),
          'final_submission_path':str(final)}
    cli._worker_shard_run(spec)
    assert len(calls)==2 and all(c[0] is backend and c[1]==str(path) for c in calls)
    assert all(c[2]=={'collect_traces':False} for c in calls)
    assert all(k['seed']==0 and k['temperature']==0. and k['model_revision']=='40c069824f4251a91eefaf281ebe4c544efd3e18'
               for k in backend_calls)
    assert json.loads(final.read_text())['answer']==2


def test_final_base_model_stages_without_an_adapter_and_preserves_old_assets(tmp_path):
    import struct
    from scripts.stage_docker_models import stage_final_manifest
    path,m=manifest(tmp_path,calibrated=False)
    primary=tmp_path/'primary'
    for i in range(1,9):
        count=14768307200 if i==1 else 0
        header=json.dumps({'weight':{'dtype':'BF16','shape':[count],'data_offsets':[0,2*count]}}).encode()
        (primary/f'model-{i:05d}-of-00008.safetensors').write_bytes(struct.pack('<Q',len(header))+header+b'fixture')
    m['model']['files']={n:d.sha(primary/n) for n in m['model']['files']}
    c=SinglePathCalibrator([1.]+[0.]*9,provenance=dict(source='fresh_final_single_path_reserved_calibration',
        inference_manifest_sha256=d.inference_hash(m),inference_source_sha256=m['inference_source_sha256']))
    c.save(tmp_path/'calibrator.json');m['calibration']=dict(path='calibrator.json',sha256=d.sha(tmp_path/'calibrator.json'))
    path.write_text(json.dumps(m))
    result=stage_final_manifest(path,tmp_path/'staged')
    assert result['adapter_required'] is False and result['network_downloads']==0
    assert result['inference_parameter_count']==14768307210
    assert d.load_manifest(tmp_path/'staged/deployment.json',verify_assets=True)==m
    (tmp_path/'staged/primary/config.json').write_text('existing unrelated asset')
    with pytest.raises(FileExistsError,match='prior model asset'):stage_final_manifest(path,tmp_path/'staged')
    assert (tmp_path/'staged/primary/config.json').read_text()=='existing unrelated asset'


def test_reserved_fit_admits_only_original_raw_traces_and_stages_gate(tmp_path, monkeypatch):
    from types import SimpleNamespace
    from scripts import prepare_p8_delivery as p8

    path, m = manifest(tmp_path, tp=2)
    shops = ('demo_a', 'demo_b')
    monkeypatch.setattr(p8, 'get_experiment_split', lambda: SimpleNamespace(calibration_businesses=shops))
    monkeypatch.setattr(p8, 'BUSINESS_TO_INDUSTRY', {'demo_a': 'x', 'demo_b': 'y'})
    train = tmp_path/'train'
    run = tmp_path/'run'
    (run/'logs').mkdir(parents=True)
    questions, records, labels = [], [], []
    for shop in shops:
        (train/'data'/shop).mkdir(parents=True)
        for i in range(6):
            qid = f'{shop}_{i}'
            q = dict(id=qid, business_id=shop, as_of_date='2026-01-01', question='Total?')
            questions.append(q)
            labels.append(dict(id=qid, type='number', answer=2))
            record = dict(id=qid, type='number', answer=0 if i < 4 else 2)
            records.append(record)
            (run/'logs'/f'{qid}.json').write_text(json.dumps(dict(
                **q, question_id=qid, final_record=record)))
    for name in ('calendar.csv', 'rulebook.md'):
        (train/name).write_text('synthetic')
    (train/'questions.jsonl').write_text('\n'.join(map(json.dumps, questions)))
    (run/'submission.jsonl').write_text('\n'.join(map(json.dumps, records)))
    p8.stage_calibration(train, tmp_path/'inputs', path)
    receipt = tmp_path/'inputs_receipt.json'
    r = json.loads(receipt.read_text())
    runtime = dict(completed=True, collect_traces=True, labels_read=0,
        questions=len(questions), settings=m['inference'], input_sha256=r['input_sha256'],
        inference_manifest_sha256=d.inference_hash(m), inference_source_sha256=m['inference_source_sha256'],
        python=m['runtime']['python'], packages={**m['runtime']['packages'], 'torch':'2.11.0+cu129'},
        trace_sha256={f.stem:d.sha(f) for f in (run/'logs').glob('*.json')},
        submission_sha256=d.sha(run/'submission.jsonl'))
    runtime_file = run/'inference_runtime.json'
    for change in [dict(collect_traces=False), dict(settings={}), dict(input_sha256={}),
                   dict(trace_sha256={}), dict(completed=False), dict(packages={'torch':'1.0'})]:
        runtime_file.write_text(json.dumps({**runtime, **change}))
        with pytest.raises(ValueError, match='mismatch'):
            p8.fit_calibration(train, path, receipt, run)
    runtime_file.write_text(json.dumps(runtime))
    log = run/'logs/demo_a_0.json'
    original = log.read_text()
    log.write_text('{}')
    with pytest.raises(ValueError, match='Invalid calibration log'):
        p8.fit_calibration(train, path, receipt, run)
    log.write_text(original)
    (train/'answers.jsonl').write_text('\n'.join(map(json.dumps, labels)) +
                                      '\n{"id":"outside","answer":INVALID_JSON}')
    report = p8.fit_calibration(train, path, receipt, run)
    assert report['enabled'] and report['wrong_to_abstain'] > report['false_abstentions']
    assert d.load_manifest(path, calibrated=False) == m
    actor = d.make_orchestrator(object(), report['manifest'])
    try:
        assert actor.decision_calibrator.enabled
        assert actor.decision_calibrator.probability({'final_record':records[0]}) <= .5
    finally:
        actor.close()
    with pytest.raises(FileExistsError):
        p8.fit_calibration(train, path, receipt, run)

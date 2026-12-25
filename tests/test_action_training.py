from dataclasses import asdict
import hashlib
import io
import json
from pathlib import Path
import tarfile

import pytest

from datamate.agent.action_agent import ActionOrchestrator,action_script,parse_action
from datamate.agent.executor import _run_script_in_worker
from datamate.compiler import compile_business
from datamate.synth.action_curriculum import build_action_curriculum
from scripts.collect_research_evidence import rebuild_model_transport
from scripts.train_action_model import encode_completion,load_corpus,package_model


def test_action_host_formats_percent_and_checks_physical_absence(tmp_path):
    business=tmp_path/'shop';business.mkdir()
    (business/'sales.csv').write_text('Ngày,amount\n2025-05-01,100\n')
    compiled,_=compile_business(business,db_path=tmp_path/'business.duckdb',keep_connection=False)
    action={'action':'execute','task':{'operation':'sql','query':'SELECT 12.4','answer_spec':{'type':'percent'}}}
    result=_run_script_in_worker(action_script(action,rulebook='',readme=''),str(compiled.db_path),'q_test','2025-06-01')
    assert result.ok and result.record['type']=='percent' and result.record['answer']==12.4
    rule='Wholly unsupported periods must be unanswerable.'
    action={'action':'unsupported','reason':'No dates in period','rule_quote':rule,
        'proof':{'kind':'outside_coverage','table':'sales','date_column':'Ngày__date','start':'2025-05-01','end':'2025-05-31'}}
    result=_run_script_in_worker(action_script(action,rulebook=rule,readme=''),str(compiled.db_path),'q_test','2025-06-01')
    assert not result.ok and 'not proven' in result.error
    action['proof'].update(start='2025-04-01',end='2025-04-30')
    assert _run_script_in_worker(action_script(action,rulebook=rule,readme=''),str(compiled.db_path),'q_test','2025-06-01').record['type']=='unanswerable'
    with pytest.raises(ValueError):parse_action('<think>{"action":"abstain"}')


def test_inspection_is_observed_then_a_final_action_is_executed(tmp_path):
    business=tmp_path/'shop';business.mkdir();(business/'sales.csv').write_text('amount\n100\n200\n')
    compiled,_=compile_business(business,db_path=tmp_path/'business.duckdb',keep_connection=False)
    class Backend:
        calls=[]
        def generate_batch(self,conversations,**kwargs):
            self.calls.append(conversations)
            action={'action':'inspect','query':'SELECT COUNT(*) AS n FROM sales'} if len(self.calls)==1 else {
                'action':'execute','task':{'operation':'sql','query':'SELECT SUM(amount__vnd) FROM sales','answer_spec':{'type':'number','unit':'VND'}}}
            return [json.dumps(action)]
    backend=Backend();agent=ActionOrchestrator(backend,sandbox_workers=1)
    question={'id':'q_action','business_id':'shop','as_of_date':'2026-01-01','question':'Tổng tiền?'}
    try:trace=agent.solve_business_questions(compiled,'Sum amount.',None,[question])[0]
    finally:agent.close()
    assert trace.final_record['answer']==300
    assert [a['action_kind'] for a in trace.sql_attempts]==['inspect','execute']
    assert 'observation' in backend.calls[1][0][-1]['content']
    assert json.loads(json.dumps(asdict(trace)))['task_contract']['action']=='execute'


def test_curriculum_has_all_types_and_keeps_paired_worlds_together(tmp_path):
    report=build_action_curriculum(tmp_path/'corpus',worlds=5,seed=73)
    manifest,splits=load_corpus(tmp_path/'corpus')
    assert report['samples']==130 and set(report['types'])=={'number','percent','date','string','boolean','list','table','unanswerable'}
    rows=splits['train']+splits['validation']
    for world in range(5):
        group=[r for r in rows if r['world_id']==world]
        assert len({r['split'] for r in group})==1 and len({r['export_sha256'] for r in group})==1
        for a in group[:13]:
            partner=next(b for b in group if b['policy_includes_delivery']!=a['policy_includes_delivery'] and b['messages'][1]['content'].split('**Question**:')[1]==a['messages'][1]['content'].split('**Question**:')[1])
            assert partner['canonical_sha256']==a['canonical_sha256']


def test_training_masks_the_entire_prompt_and_never_truncates_it():
    class Tokenizer:
        eos_token='!'
        def apply_chat_template(self,messages,**kwargs):return 'PREFIX:'+messages[-1]['content']
        def encode(self,text,**kwargs):return list(text.encode())
    messages=[{'role':'system','content':'rules'},{'role':'user','content':'question'},{'role':'assistant','content':'ACTION'}]
    row=encode_completion(Tokenizer(),messages,100)
    count=len('PREFIX:question')
    assert row['labels'][:count]==[-100]*count and row['labels'][count:]==list(b'ACTION!')
    assert encode_completion(Tokenizer(),messages,5) is None


def test_adapter_transport_reconstruction_is_checksum_verified(tmp_path):
    adapter=tmp_path/'adapter';adapter.mkdir()
    (adapter/'adapter_config.json').write_text('{}');(adapter/'adapter_model.safetensors').write_bytes(b'weights')
    info=package_model(adapter,tmp_path/'transport')
    chunks=[Path(p['path']).read_bytes() for p in info['parts']]
    result=rebuild_model_transport(chunks,info,tmp_path/'downloaded')
    assert result['state']=='adapter_downloaded_and_verified'
    assert (tmp_path/'downloaded/adapter_model.safetensors').read_bytes()==b'weights'
    with pytest.raises(ValueError,match='checksum'):
        rebuild_model_transport([chunks[0]+b'x'],info,tmp_path/'tampered')

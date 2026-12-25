"""Option B measurements never admit the original process or relax typed voting."""
from copy import deepcopy

import pytest

from scripts.analyze_p5_controller import compare_coupling
from datamate.agent.self_consistency import vote_three
from scripts.audit_p5_execution import collect_cases, difference, final_source, generation_coupling, sensitivity_interval, summarize


def record(qid='q_a', answer=1, kind='number'):
    return dict(id=qid,type=kind,answer=answer)


def signatures(answer):
    r=record(answer=answer,kind='list')
    return {'q_a':[dict(record=r,stages=[dict(phase=None,raw_output='code',code='code',record=r,
        error=None,prompt_sha256='prompt',input_tokens_sha256='in',output_tokens_sha256='out',seed=0)])]}


def test_generation_diagnostic_keeps_ordered_record_failure_visible():
    a,b=signatures([1,2]),signatures([2,1])
    result=generation_coupling(a,b,['q_a'])
    assert result['generation_identity_pass'] and result['execution_differences']==['q_a']
    assert result['admits_process'] is False and not compare_coupling(a,b,['q_a'])['pass_']
    for key in ['code','raw_output','prompt_sha256','input_tokens_sha256','output_tokens_sha256','seed','phase']:
        changed=deepcopy(b);changed['q_a'][0]['stages'][0][key]='changed'
        assert generation_coupling(a,changed,['q_a'])['generation_mismatches']==['q_a']
    changed=deepcopy(b);changed['q_a'][0]['stages'].append(deepcopy(changed['q_a'][0]['stages'][0]))
    assert not generation_coupling(a,changed,['q_a'])['generation_identity_pass']


def test_execution_diagnosis_preserves_types_duplicates_and_table_policy():
    out=lambda r:dict(ok=True,record=r,error=None)
    assert difference(out(record(answer=[True,1],kind='list')),out(record(answer=[1,True],kind='list')),'q_a')=='list_order_change'
    assert difference(out(record(answer=[1,1,2],kind='list')),out(record(answer=[1,2],kind='list')),'q_a')=='list_content_change'
    assert difference(out(record(answer=1)),out(record(answer=2)),'q_a')=='numeric_value_change'
    assert difference(out(record()),dict(ok=False,record=None,error='error'),'q_a')=='execution_status_change'
    a=record(answer={'columns':['x'],'rows':[[1],[2],[2]]},kind='table')
    b=record(answer={'columns':['x'],'rows':[[2],[1],[2]]},kind='table')
    assert difference(out(a),out(b),'q_a')=='typed_equal_serialization'
    b['answer']['rows'].pop()
    assert difference(out(a),out(b),'q_a')=='table_content_or_columns_change'
    nested_a=record(answer=[['a'],['b']],kind='list')
    nested_b=record(answer=[['b'],['a']],kind='list')
    assert difference(out(nested_a),out(nested_b),'q_a')=='unsupported_list_permutation'
    nested_b['answer'][0]=['c']
    assert difference(out(nested_a),out(nested_b),'q_a')=='unsupported_list_change'


def questions():
    return {i:dict(id=i,business_id='synthetic',as_of_date='2026-01-01',question='Synthetic') for i in ['q_a','q_b']}


def candidate(qid, *, repair=False):
    r=record(qid)
    stages=[dict(code='code',error=None,record=r)]
    if repair:stages.append(dict(code='repair',error=None,record=r,phase='semantic_repair_v1'))
    return dict(sql_code='repair' if repair else 'code',sql_error=None,sql_attempts=stages,
        final_record=r,task_contract={})


def test_inventory_counts_failed_and_missing_code_stages():
    q=questions();t={i:candidate(i) for i in q}
    t['q_a']['sql_attempts'] += [dict(code='broken',error='Catalog Error',record=None),dict(code='',error='No code',record=None)]
    cases,refs,skipped=collect_cases({'g':dict(traces=t)},q)
    assert len(cases)==3 and len(skipped)==1
    assert cases[1]['origins'][0]['ok'] is False
    assert refs[('g','q_a',0,2)] is None


def test_repair_uncertainty_propagates_to_same_business_without_fabricating_vote():
    q=questions();t={'q_a':candidate('q_a',repair=True),'q_b':candidate('q_b')}
    cells={'g':dict(traces=t,records={i:record(i) for i in q})}
    cases,refs,skipped=collect_cases(cells,q)
    runs={'synthetic':{i:[dict(ok=True,record=record(c['question_id']),error=None) for _ in range(4)] for i,c in enumerate(cases)}}
    runs['synthetic'][0][1]['record']=record(answer=2)
    result=summarize(cells,q,cases,refs,skipped,runs)
    assert result['counts']['branch_sensitive_paths']==1
    assert result['counts']['branch_exposed_questions']==2
    assert all(r['status']=='unresolved_lineage' for r in result['conditional_outputs'])
    assert all(r['in_observed_uncertainty_set'] for r in result['question_ledger'])


def test_sensitivity_uses_full_possible_paired_score_range():
    assert sensitivity_interval(0,10,0)==[0,0]
    assert sensitivity_interval(4,10,2)==[0,.8]
    assert sensitivity_interval(0,10,10)==[-2,2]
    with pytest.raises(ValueError):sensitivity_interval(1,10,10)
    with pytest.raises(ValueError):sensitivity_interval(0,10,11)
    with pytest.raises(ValueError):sensitivity_interval(0,True,0)


def test_conditional_vote_keeps_list_permutation_and_quorum_loss():
    q={'q_a':questions()['q_a']};a=record(answer=['a','b'],kind='list');b=record(answer=['c'],kind='list')
    candidates=[]
    for i,r in enumerate([a,a,b]):
        c=candidate('q_a');c.update(question_id='q_a',sql_code=str(i),sql_record=r,final_record=r)
        c['sql_attempts']=[dict(code=str(i),error=None,record=r)];candidates.append(c)
    voted,meta=vote_three([dict(candidate_index=i,execution_ok=True,record=c['final_record']) for i,c in enumerate(candidates)],'q_a')
    trace=deepcopy(candidates[0]);trace['final_record']=voted
    trace['task_contract']={'self_consistency_v1':dict(**meta,candidates=candidates,diagnostic_path0_fallback=voted)}
    cells={'s3_0':dict(traces={'q_a':trace},records={'q_a':voted})}
    cases,refs,skipped=collect_cases(cells,q)
    runs={'synthetic':{i:[dict(ok=True,record=c['origins'][0]['record'],error=None) for _ in range(4)] for i,c in enumerate(cases)}}
    runs['synthetic'][0][1]['record']=record(answer=['b','a'],kind='list')
    out=summarize(cells,q,cases,refs,skipped,runs)['conditional_outputs'][0]
    assert out['status']=='conditional_fixed_programs' and out['vote_metadata_varies']
    assert out['records'][0]==a and out['records'][1]['type']=='abstain'


def test_new_timeout_stays_uncertain_even_if_every_replay_times_out():
    q={'q_a':questions()['q_a']};c=candidate('q_a')
    c['sql_attempts'][0].update(record=None,error='original failure')
    c.update(sql_error='original failure',final_record=dict(id='q_a',type='abstain'))
    cells={'g':dict(traces={'q_a':c},records={'q_a':c['final_record']})}
    cases,refs,skipped=collect_cases(cells,q)
    runs={'synthetic':{0:[dict(ok=False,record=None,error='Execution timed out after 10.0s') for _ in range(4)]}}
    out=summarize(cells,q,cases,refs,skipped,runs)
    assert out['counts']['branch_exposed_questions']==1
    assert 'new_timeout' in out['case_results'][0]['categories']


def test_secondary_failed_repeat_proof_is_narrow_and_opt_in():
    c=candidate('q_a');c['sql_attempts'][0].update(record=None,error='failure')
    c['sql_attempts'].append(deepcopy(c['sql_attempts'][0]))
    c.update(sql_error='failure',sql_record=None,final_record=dict(id='q_a',type='abstain'))
    assert final_source(c) is None and final_source(c,resolve_failed_repeat=True)==1
    for field,value in [('phase','semantic_repair_v1'),('error',None)]:
        changed=deepcopy(c);changed['sql_attempts'][1][field]=value
        assert final_source(changed,resolve_failed_repeat=True) is None
    changed=deepcopy(c);changed['task_contract']={'semantic_repair_v1':{'promoted':True}}
    assert final_source(changed,resolve_failed_repeat=True) is None
    changed=deepcopy(c);changed['sql_record']=record()
    assert final_source(changed,resolve_failed_repeat=True) is None
    changed=deepcopy(c);changed['sql_error']='different failure'
    assert final_source(changed,resolve_failed_repeat=True) is None

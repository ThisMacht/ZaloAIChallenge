"""Qualify synthetic structural examples against facts, exports and the real P3 prompt.

No model calls, training or real answer files. Failed cases are retained, never filtered
into an apparently qualified training set.
"""
from __future__ import annotations

import argparse
from collections import Counter,defaultdict
from decimal import Decimal
import hashlib
import importlib.metadata
import json
from pathlib import Path
import sys
import time
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[1]
if __package__ in (None,''):
    sys.path[:0] = [str(ROOT/'src'),str(ROOT)]

import duckdb
from datamate.agent.context import prepare_chat_prompts
from datamate.agent.executor import PersistentSandboxPool
from datamate.agent.graph_path import GuardedValuesTimeOfDayOrchestrator
from datamate.agent.knowledge_graph import BusinessGraph
from datamate.agent.prompts import build_question_prompt
from datamate.compiler import compile_business
from datamate.eval_pa import score_single_prediction
from datamate.provenance import inference_source_fingerprint
from datamate.rt.calendar_tool import SolarLunarCalendar
from datamate.synth.structural_generator import (LAYOUTS,METRICS,POLICIES,UNSEEN_DOMAINS,
    make_world,oracle,programs,questions,relations,write_business)
from scripts.audit_p5_prompts import verify_tokenizer
from scripts.research_benchmark import atomic_json

REVISION = '40c069824f4251a91eefaf281ebe4c544efd3e18'


def sha(path):
    with Path(path).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()


def validate_protocol(p):
    train,val = p['train_domains'],p['validation_domains']
    if (p.get('schema')!='p7_structural_cpu_v1' or not train or not val or set(train)&set(val)
            or len(set(train+val))!=len(train+val) or set(train+val)-set(UNSEEN_DOMAINS)
            or type(p['seed']) is not int or type(p['worlds_per_domain']) is not int or p['worlds_per_domain']<1
            or p['metrics']!=list(METRICS) or p['train_layouts']!=list(LAYOUTS[:3])
            or p['validation_layouts']!=list(LAYOUTS) or p['train_policies']!=list(POLICIES[:3])
            or p['validation_policies']!=list(POLICIES)):
        raise ValueError('Require nonempty disjoint synthetic domains and preregistered schema/rule holdouts')
    contract=dict(controller='semantic_sql_repair_guarded_values_v2_time_of_day',semantic_views_enabled=False,
        grain_evidence_enabled=False,thinking=False,max_tokens=640,context_tokens=32768,model_revision=REVISION)
    gates=dict(all_templates_oracle_agreement=1.,all_mutants_detected=1.,complete_prompt_and_completion_fit=1.,
        no_think_in_completions=True,world_group_overlap=0,known_and_unknown_conversion_cases=True,
        min_train_cases_per_template=20,min_validation_cases_per_template=10)
    mutations=['row_count_instead_orders','raw_qty_without_conversion','header_sum_after_line_join',
               'wrong_event_date','growth_instead_rate']
    if (json.dumps(p.get('contract'),sort_keys=True)!=json.dumps(contract,sort_keys=True)
            or p.get('gates')!=gates or p.get('negative_controls')!=mutations):
        raise ValueError('Frozen P3 contract, qualification gates or negative controls differ')


def coverage_gates(cases):
    return dict(unique_ids=len({c['id'] for c in cases})==len(cases),
        minimum_per_metric=all(sum(c['split']==s and c['metric']==m and c['status']=='agree' for c in cases)>=n
            for s,n in [('train',20),('validation',10)] for m in METRICS),
        known_and_unknown_conversion=all({'number','unanswerable'}<=
            {c['expected']['type'] for c in cases if c['split']==s and c['metric']=='base_quantity'}
            for s in ('train','validation')))


def verify_export(world,compiled,binding):
    """Compare every reconstructed line with pre-export facts, not just totals."""
    r=relations(compiled,binding)
    prefix=f"WITH h AS ({r['header']}),l AS ({r['line']}),u AS ({r['unit']}) "
    query=prefix+'''SELECT h.id,h.d,h.delivered,h.status,h.amount,l.lid,l.product,l.unit,l.qty,l.amount,l.qty*u.factor
        FROM h JOIN l ON h.id=l.oid LEFT JOIN u ON l.product=u.product AND l.unit=u.unit ORDER BY l.lid'''
    expected=[]
    for o in world['orders']:
        for l in o['lines']:
            expected.append((o['oid'],o['booked'],o['received'],o['status'],o['amount'],l['lid'],l['product'],
                             l['unit'],Decimal(l['qty']),l['amount'],None if l['base_qty'] is None else Decimal(l['base_qty'])))
    with duckdb.connect(str(compiled.db_path),read_only=True) as con:
        duplicate_units=con.execute(f"SELECT COUNT(*) FROM (SELECT product,unit FROM ({r['unit']}) GROUP BY 1,2 HAVING COUNT(*)<>1)").fetchone()[0]
        inconsistent=con.execute(f"SELECT COUNT(*) FROM (SELECT id FROM ({r['raw_header']}) GROUP BY id HAVING id IS NULL OR COUNT(DISTINCT d)<>1 OR COUNT(DISTINCT delivered)<>1 OR COUNT(DISTINCT status)<>1 OR COUNT(DISTINCT amount)<>1)").fetchone()[0]
        headers=con.execute(f"SELECT COUNT(*),COUNT(DISTINCT id) FROM ({r['header']})").fetchone()
        actual=con.execute(query).fetchall()
    actual=[(*row[:1],str(row[1]),str(row[2]),*row[3:8],Decimal(str(row[8])),row[9],None if row[10] is None else Decimal(str(row[10]))) for row in actual]
    if duplicate_units or inconsistent or headers!=(len(world['orders']),len(world['orders'])) or actual!=sorted(expected,key=lambda row:row[5]):
        raise ValueError('Export/compiled rows disagree with canonical world or identity/cardinality proof')
    return dict(order_rows=headers[0],line_rows=len(actual),conversion_rows=len(world['units']),
                joined_rows=len(actual),duplicate_conversion_keys=duplicate_units,inconsistent_order_metadata=inconsistent)


def qualify(protocol,output,tokenizer_path,calendar_path):
    protocol,output,tokenizer_path,calendar_path = map(Path,(protocol,output,tokenizer_path,calendar_path))
    p=json.loads(protocol.read_text());validate_protocol(p)
    if duckdb.__version__!='1.5.4' or importlib.metadata.version('transformers')!='5.14.1':
        raise ValueError('Use pinned CPU DuckDB1.5.4/Transformers5.14.1')
    assets=verify_tokenizer(tokenizer_path,REVISION)
    from transformers import AutoTokenizer
    tokenizer=AutoTokenizer.from_pretrained(tokenizer_path,local_files_only=True)
    source=inference_source_fingerprint()
    inputs={str(x):sha(x) for x in [protocol,calendar_path,Path(__file__),ROOT/'scripts/audit_p5_prompts.py',
        ROOT/'tests/test_p7_structural.py',*sorted((ROOT/'src/datamate/synth').glob('*.py'))]}
    output.mkdir(parents=True,exist_ok=False)
    calendar=SolarLunarCalendar.from_csv(calendar_path)
    cases,mutations,businesses,failures,world_splits=[],[],[],[],{}
    pool=PersistentSandboxPool(max_workers=2);started=time.perf_counter()
    try:
        for domain_index,domain in enumerate(p['train_domains']+p['validation_domains']):
            split='train' if domain in p['train_domains'] else 'validation'
            for index in range(p['worlds_per_domain']):
                world=make_world(p['seed']+domain_index*1000+index,domain)
                world_hash=hashlib.sha256(json.dumps(world,sort_keys=True).encode()).hexdigest()
                if world_hash in world_splits and world_splits[world_hash]!=split:raise ValueError('World leakage')
                world_splits[world_hash]=split
                for layout in p[split+'_layouts']:
                    for policy in p[split+'_policies']:
                        biz='syns_'+hashlib.sha256(f"{world_hash}/{layout}/{policy}".encode()).hexdigest()[:16]
                        root=output/'businesses'/biz
                        try:
                            binding=write_business(world,root/'data',layout,policy)
                            compiled,_=compile_business(root/'data',db_path=root/'business.duckdb',
                                calendar_csv_path=calendar_path,rulebook_text=binding['rulebook'],semantic_views_enabled=False)
                            before=sha(compiled.db_path)
                            proof=verify_export(world,compiled,binding)
                            teachers,mutants=programs(compiled,binding)
                            actor=object.__new__(GuardedValuesTimeOfDayOrchestrator)
                            actor.backend=SimpleNamespace(tokenizer=tokenizer)
                            actor.graph,actor.retrieved=BusinessGraph(compiled,binding['rulebook']),{}
                            actor.grain_evidence_enabled=False
                            prefix=actor.build_prefix(compiled,binding['rulebook'])
                            for metric,text in questions(world).items():
                                qid='q_'+hashlib.sha256((biz+metric).encode()).hexdigest()[:12]
                                question=dict(id=qid,business_id=biz,as_of_date='2025-06-30',question=text)
                                expected=oracle(world,metric,policy)
                                code=teachers[metric]
                                out=pool.execute(code,compiled.db_path,qid,question['as_of_date'])
                                prompt=build_question_prompt(question,calendar=calendar,rulebook_text=binding['rulebook'], global_min_date=compiled.global_min_date,global_max_date=compiled.global_max_date)
                                prompt=actor.augment_question_prompt(compiled,question,prompt)
                                messages=[dict(role='system',content=prefix),dict(role='user',content=prompt)]
                                accepted,_=prepare_chat_prompts(tokenizer,[messages],input_budget=32768-640,enable_thinking=False)
                                if not accepted:raise ValueError('P3 complete input exceeds context budget')
                                rendered=accepted[0][1];completion='```python\n'+code+'\n```'+tokenizer.eos_token
                                prompt_ids=tokenizer.encode(rendered,add_special_tokens=False)
                                full_ids=tokenizer.encode(rendered+completion,add_special_tokens=False)
                                boundary=full_ids[:len(prompt_ids)]==prompt_ids
                                tokens=len(full_ids)-len(prompt_ids)
                                passed=(out.ok and score_single_prediction(out.record,dict(id=qid,**expected))[0]==1
                                        and tokens<=640 and boundary and '<think>' not in completion)
                                cases.append(dict(id=qid,business_id=biz,domain=domain,world_sha256=world_hash,split=split,
                                    layout=layout,policy=policy,metric=metric,question=question,expected=expected,
                                    actual=out.record,error=out.error,status='agree' if passed else 'failed',
                                    messages=messages,completion=completion,rendered_prompt=rendered,input_tokens=len(prompt_ids),
                                    completion_tokens=tokens,prompt_token_prefix_preserved=boundary,
                                    retrieval_evidence=dict(value_matches=actor.retrieved[qid],graph_sha256=actor.graph.sha256)))
                            for name,(metric,code) in mutants.items():
                                qid='q_mutant_'+name
                                out=pool.execute(code,compiled.db_path,qid,'2025-06-30')
                                killed=out.ok and score_single_prediction(out.record,dict(id=qid,**oracle(world,metric,policy)))[0]==-1
                                mutations.append(dict(business_id=biz,mutation=name,metric=metric,killed=killed,
                                    executed=out.ok,record=out.record,error=out.error))
                            if sha(compiled.db_path)!=before:raise ValueError('Read-only qualification changed database')
                            businesses.append(dict(business_id=biz,split=split,layout=layout,policy=policy,
                                proof=proof,database_sha256=before,compile_seconds=compiled.compile_seconds))
                        except Exception as exc:
                            failures.append(dict(business_id=biz,error=type(exc).__name__+': '+str(exc)))
                        print(json.dumps(dict(business=biz,cases=len(cases),failures=len(failures))),flush=True)
    finally:pool.close()
    expected_businesses=sum(p['worlds_per_domain']*len(p[s+'_domains'])*len(p[s+'_layouts'])*len(p[s+'_policies']) for s in ('train','validation'))
    by_metric={m:dict(Counter(c['status'] for c in cases if c['metric']==m)) for m in METRICS}
    layout_groups=defaultdict(set)
    for c in cases:
        payload=c['actual'] or {}
        layout_groups[(c['world_sha256'],c['policy'],c['metric'])].add(
            json.dumps([payload.get('type'),payload.get('answer')],sort_keys=True))
    metamorphic_failures=[list(k) for k,v in layout_groups.items() if len(v)!=1]
    coverage=coverage_gates(cases)
    qualified=(all(coverage.values()) and not failures and len(businesses)==expected_businesses and len(cases)==expected_businesses*len(METRICS)
        and all(c['status']=='agree' for c in cases) and len(mutations)==expected_businesses*5 and all(m['killed'] for m in mutations)
        and not metamorphic_failures)
    if inference_source_fingerprint()!=source or any(sha(Path(n))!=v for n,v in inputs.items()):
        raise ValueError('Inputs/source changed during qualification')
    report=dict(decision='CPU_QUALIFIED_FOR_PILOT_REVIEW' if qualified else 'NO_GO',
        cases=len(cases),expected_businesses=expected_businesses,businesses=len(businesses),by_metric=by_metric,
        failures=failures,failed_cases=[c['id'] for c in cases if c['status']!='agree'],
        mutations=dict(total=len(mutations),killed=sum(m['killed'] for m in mutations)),
        by_split={s:dict(Counter(c['status'] for c in cases if c['split']==s)) for s in ('train','validation')},
        by_layout={l:dict(Counter(c['status'] for c in cases if c['layout']==l)) for l in LAYOUTS},
        metamorphic_groups=len(layout_groups),metamorphic_failures=metamorphic_failures,coverage_gates=coverage,
        max_input_tokens=max((c['input_tokens'] for c in cases),default=0),max_completion_tokens=max((c['completion_tokens'] for c in cases),default=0),
        types=dict(Counter(c['expected']['type'] for c in cases)),world_splits=world_splits,
        input_sha256=inputs,tokenizer_sha256=assets,inference_source_sha256=source,
        model_calls=0,real_labels_read=0,elapsed_seconds=time.perf_counter()-started,
        limitation='Finite synthetic metric/policy families; not SFT, PA improvement or real held-out generalization.')
    for name,value in [('report.json',report),('business_proofs.json',businesses),('mutations.json',mutations)]:atomic_json(output/name,value)
    with (output/'candidates.jsonl').open('w') as f:
        for c in cases:f.write(json.dumps(c,ensure_ascii=False)+'\n')
    if qualified:
        for split in ('train','validation'):
            with (output/(split+'.jsonl')).open('w') as f:
                for c in cases:
                    if c['split']==split:f.write(json.dumps(c,ensure_ascii=False)+'\n')
    return report


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--protocol',type=Path,required=True);parser.add_argument('--out',type=Path,required=True)
    parser.add_argument('--tokenizer',type=Path,required=True)
    parser.add_argument('--calendar',type=Path,default=Path('dataset/train/calendar.csv'))
    args=parser.parse_args()
    report=qualify(args.protocol,args.out,args.tokenizer,args.calendar)
    print(json.dumps({k:report[k] for k in ('decision','cases','by_metric','failures','mutations','max_completion_tokens')},indent=2))

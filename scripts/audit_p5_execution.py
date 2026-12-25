"""Option B: label-free full-screen execution audit, never process admission/scoring."""
from __future__ import annotations

import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import platform
import sys
import time

if __package__ in (None, ''):
    sys.path[:0] = [str(Path(__file__).resolve().parents[1]), str(Path(__file__).resolve().parents[1]/'src')]

import duckdb
from datamate.agent.closed_day import coerce_month_record
from datamate.agent.executor import PersistentSandboxPool
from datamate.agent.self_consistency import typed_vote_key, vote_three
from datamate.splits import BUSINESS_TO_INDUSTRY, get_experiment_split
from scripts.analyze_p5_controller import admit_cell, compare_coupling, record_equal, paths
from scripts.eval_report import categorize
from scripts.p5_controller_study import SCHEDULE, configs, encoded, require, sha
from scripts.research_benchmark import atomic_json


def generation_coupling(left, right, ids):
    """A separate diagnostic: do not change the original strict comparator."""
    mismatches, execution_differences = [], []
    for qid in ids:
        a, b = left[qid][0], right[qid][0]
        stage_keys = lambda s: {k:v for k,v in s.items() if k not in {'record', 'error'}}
        if [stage_keys(s) for s in a['stages']] != [stage_keys(s) for s in b['stages']]:
            mismatches.append(qid)
        if (not record_equal(a['record'], b['record'], qid)
                or len(a['stages']) != len(b['stages'])
                or any(x['error'] != y['error'] or not record_equal(x['record'], y['record'], qid)
                       for x,y in zip(a['stages'], b['stages']))):
            execution_differences.append(qid)
    return dict(generation_identity_pass=not mismatches, generation_mismatches=mismatches,
                execution_differences=execution_differences, admits_process=False)


def difference(a, b, qid):
    if a['ok'] != b['ok']: return 'execution_status_change'
    x,y = a['record'], b['record']
    if record_equal(x, y, qid):
        if encoded(x) != encoded(y): return 'typed_equal_serialization'
        return 'error_text_change' if a['error'] != b['error'] else None
    if isinstance(x,dict) and isinstance(y,dict):
        if x.get('type') != y.get('type'): return 'answer_type_change'
        kind=x.get('type')
        if kind=='list':
            def multiset(r):
                if not isinstance(r.get('answer'),list): return None
                keys=[typed_vote_key(dict(id=qid,type='list',answer=[v]),qid) for v in r['answer']]
                return Counter(keys) if None not in keys else None
            left,right=multiset(x),multiset(y)
            if left is None or right is None:
                if isinstance(x.get('answer'),list) and isinstance(y.get('answer'),list):
                    if Counter(map(encoded,x['answer']))==Counter(map(encoded,y['answer'])):
                        return 'unsupported_list_permutation'
                return 'unsupported_list_change'
            return 'list_order_change' if left is not None and left==right else 'list_content_change'
        if kind in {'number','percent'}: return 'numeric_value_change'
        if kind=='table': return 'table_content_or_columns_change'
    return 'record_content_change'


def sensitivity_interval(stable_delta_sum, n, uncertain):
    require(type(n) is int and n>0 and type(uncertain) is int and 0<=uncertain<=n,
            'Invalid sensitivity cohort')
    require(abs(stable_delta_sum)<=2*(n-uncertain), 'Stable delta sum exceeds its possible range')
    return [(stable_delta_sum-2*uncertain)/n, (stable_delta_sum+2*uncertain)/n]


def logical_snapshot_check(left, right):
    quote=lambda s:'"'+s.replace('"','""')+'"'
    result={}
    with duckdb.connect(str(left),read_only=True) as con:
        con.execute("ATTACH '"+str(right).replace("'","''")+"' AS other (READ_ONLY)")
        current=con.execute('SELECT current_database()').fetchone()[0]
        tables=lambda cat:con.execute('SELECT table_schema,table_name FROM information_schema.tables WHERE table_catalog=? ORDER BY 1,2',[cat]).fetchall()
        require(tables(current)==tables('other'), 'Snapshot table inventory differs')
        for schema,table in tables(current):
            a='.'.join(map(quote,[current,schema,table]));b='.'.join(map(quote,['other',schema,table]))
            require(con.execute('DESCRIBE '+a).fetchall()==con.execute('DESCRIBE '+b).fetchall(), 'Snapshot schema differs')
            count=con.execute(f'SELECT COUNT(*) FROM ((SELECT * FROM {a} EXCEPT ALL SELECT * FROM {b}) UNION ALL (SELECT * FROM {b} EXCEPT ALL SELECT * FROM {a}))').fetchone()[0]
            require(count==0,'Snapshot logical rows differ')
            result[table]=dict(two_way_except_all_rows=count,rows=con.execute('SELECT COUNT(*) FROM '+a).fetchone()[0])
    return result


def collect_cases(cells, questions):
    cases, references, skipped = [], {}, []
    by_key={}
    for arm,cell in cells.items():
        for qid,q in questions.items():
            candidates=paths(cell['traces'][qid],arm.startswith('s3_'))
            for index,candidate in enumerate(candidates):
                for stage,a in enumerate(candidate['sql_attempts']):
                    ref=(arm,qid,index,stage)
                    if not a['code'] or 'timed out' in (a['error'] or '').lower():
                        references[ref]=None
                        skipped.append(dict(arm=arm,question_id=qid,path=index,stage=stage,
                                            reason='no_code' if not a['code'] else 'preexisting_timeout'))
                        continue
                    key=(q['business_id'],qid,q['as_of_date'],a['code'])
                    if key not in by_key:
                        by_key[key]=len(cases)
                        cases.append(dict(question_id=qid,business_id=q['business_id'],as_of_date=q['as_of_date'],
                            code=a['code'],code_sha256=hashlib.sha256(a['code'].encode()).hexdigest(),origins=[]))
                    case_id=by_key[key];references[ref]=case_id
                    cases[case_id]['origins'].append(dict(arm=arm,path=index,stage=stage,
                        ok=a['error'] is None,record=a['record'],error=a['error'],phase=a.get('phase')))
    return cases,references,skipped


def stage_outcome(a): return dict(ok=a['error'] is None,record=a['record'],error=a['error'])


def final_source(candidate, *, resolve_failed_repeat=False):
    matches=[i for i,a in enumerate(candidate['sql_attempts']) if a['code']==candidate['sql_code']]
    if resolve_failed_repeat and matches==[0,1] and len(candidate['sql_attempts'])==2:
        attempts=candidate['sql_attempts']
        promoted=(candidate.get('task_contract') or {}).get('semantic_repair_v1',{}).get('promoted')
        if (candidate['sql_error'] and candidate.get('sql_record') is None
                and candidate['sql_error']==attempts[1]['error']
                and candidate['final_record'].get('type')=='abstain' and not promoted
                and all(a.get('phase') is None and a['error'] for a in attempts)):
            # Frozen P3 always replaces a failed initial outcome with the execution-repair outcome.
            return 1
    return matches[0] if len(matches)==1 else None


def present(question, candidate, outcome):
    if not outcome['ok']: return dict(id=question['id'],type='abstain')
    promoted=(candidate.get('task_contract') or {}).get('semantic_repair_v1',{}).get('promoted')
    return outcome['record'] if promoted else coerce_month_record(question['question'],outcome['record'])


def summarize(cells, questions, cases, references, skipped, runs, *, resolve_failed_repeat=False, compare_original_errors=False):
    case_rows=[];unstable=set();risky_businesses=set();risk_paths=set();mapping_unknown=set()
    for i,case in enumerate(cases):
        qid=case['question_id'];outcomes=runs[case['business_id']][i]
        native=[dict(ok=o['ok'],record=o['record'],error=o['error']) for o in case['origins']]
        categories={difference(outcomes[0],o,qid) for o in outcomes[1:]}
        if any('timed out' in (o['error'] or '').lower() for o in outcomes):
            categories.add('new_timeout')
        # Different frozen source paths would change traceback text without changing a failure.
        original_changed=any(o['ok']!=r['ok'] or not record_equal(o['record'],r['record'],qid) for o in native for r in outcomes)
        if compare_original_errors and any(o['error']!=r['error'] for o in native for r in outcomes):
            original_changed=True;categories.add('original_error_text_change')
        meaningful=categories-{None,'typed_equal_serialization'}
        varied=bool(meaningful) or original_changed
        if varied:unstable.add(qid)
        case_rows.append(dict(case_id=i,question_id=qid,business_id=case['business_id'],
            categories=sorted(c for c in categories if c),varies_across_replays=bool(meaningful),
            differs_from_original=original_changed,code_sha256=case['code_sha256']))
        if not varied:continue
        for origin in case['origins']:
            arm,index=origin['arm'],origin['path']
            candidate=paths(cells[arm]['traces'][qid],arm.startswith('s3_'))[index]
            # Recorded repair selection, promotion and closed-day branches are not regenerated.
            types={r['record'].get('type') if isinstance(r['record'],dict) else None for r in native+outcomes}
            if (len(candidate['sql_attempts'])>1 or len(types)>1 or bool(meaningful & {'execution_status_change','new_timeout','original_error_text_change'})
                    or bool(types & {'number','percent'})):
                risky_businesses.add((arm,case['business_id']));risk_paths.add((arm,qid,index))
    for item in skipped:
        if item['reason']=='preexisting_timeout':
            risky_businesses.add((item['arm'],questions[item['question_id']]['business_id']))
    conditional=[];unknown_questions=set();vote_changed=set()
    for arm,cell in cells.items():
        for qid,q in questions.items():
            candidates=paths(cell['traces'][qid],arm.startswith('s3_'))
            sources=[final_source(c,resolve_failed_repeat=resolve_failed_repeat) for c in candidates]
            unknown=any(s is None for s in sources)
            if unknown:mapping_unknown.add((arm,qid));unknown_questions.add(qid)
            if unknown or (arm,q['business_id']) in risky_businesses:
                conditional.append(dict(arm=arm,question_id=qid,status='unresolved_lineage',
                    source_mapping_unknown=unknown,business_branch_risk=(arm,q['business_id']) in risky_businesses))
                continue
            outputs=[];votes=[];unsupported=False
            for r in range(4):
                inputs=[]
                for index,(c,source) in enumerate(zip(candidates,sources)):
                    key=references[(arm,qid,index,source)]
                    a=c['sql_attempts'][source]
                    if key is None and a['code']:unsupported=True;break
                    out=runs[q['business_id']][key][r] if key is not None else stage_outcome(a)
                    inputs.append(dict(candidate_index=index,execution_ok=out['ok'],record=present(q,c,out)))
                if unsupported:break
                record,info=vote_three(inputs,qid) if arm.startswith('s3_') else (inputs[0]['record'],{})
                outputs.append(record);votes.append(info)
            if unsupported:
                unknown_questions.add(qid);conditional.append(dict(arm=arm,question_id=qid,status='unresolved_stage'));continue
            changed=any(not record_equal(outputs[0],o,qid) for o in outputs[1:])
            original_changed=any(not record_equal(o,cell['records'][qid],qid) for o in outputs)
            vote_variation=any(v!=votes[0] for v in votes[1:])
            if changed or original_changed or vote_variation:vote_changed.add(qid)
            conditional.append(dict(arm=arm,question_id=qid,status='conditional_fixed_programs',
                varies_across_replays=changed,differs_from_original=original_changed,
                vote_metadata_varies=vote_variation,records=outputs,vote_metadata=votes))
    exposed={qid for qid,q in questions.items() if any((arm,q['business_id']) in risky_businesses for arm in cells)}
    uncertain=unstable|unknown_questions|exposed|vote_changed
    ledger=[dict(question_id=qid,business_id=q['business_id'],category=categorize(q['question']),
        industry=BUSINESS_TO_INDUSTRY.get(q['business_id'],'unknown'),
        stage_instability_observed=qid in unstable,conditional_output_or_vote_change=qid in vote_changed,
        source_mapping_unresolved=qid in unknown_questions,business_branch_exposed=qid in exposed,
        in_observed_uncertainty_set=qid in uncertain) for qid,q in questions.items()]
    return dict(case_results=case_rows,conditional_outputs=conditional,question_ledger=ledger,
        counts=dict(stage_unstable_questions=len(unstable),source_mapping_unknown_arm_questions=len(mapping_unknown),
            branch_sensitive_paths=len(risk_paths),branch_exposed_arm_businesses=len(risky_businesses),
            branch_exposed_questions=len(exposed),conditional_output_or_vote_changed_questions=len(vote_changed),
            observed_uncertainty_questions=len(uncertain)))


def audit(evidence, database_root, manifest_path, protocol_path, output, *, resolve_failed_repeat=False, compare_original_errors=False):
    require(not output.exists(),'Use a fresh audit directory; preserve earlier trials')
    require(os.environ.get('PYTHONHASHSEED')=='0','Start with PYTHONHASHSEED=0')
    protocol=json.loads(protocol_path.read_text());study=json.loads((evidence/'study.json').read_text())
    require(protocol['schema']=='p5_option_b_cpu_audit_v1' and protocol['gpu_launch_approved'] is False,
            'Only the frozen CPU research protocol is supported')
    require(sha(evidence/'study.json')==protocol['source_study_sha256'],'Frozen study differs')
    questions={q['id']:q for q in study['questions']};businesses=sorted({q['business_id'] for q in questions.values()})
    require(len(questions)==610 and set(businesses)==set(get_experiment_split().development_businesses),
            'Only all610 exposed development questions/businesses are authorized')
    manifests=json.loads(manifest_path.read_text())['files']
    expected={f'{a}/{b}.duckdb' for a in protocol['database_arms'] for b in businesses}
    require(set(manifests)==expected,'Snapshot inventory differs')
    for name,info in manifests.items():
        path=database_root/name
        require(not path.is_symlink() and path.stat().st_size==info['bytes'] and sha(path)==info['sha256'],'Snapshot changed')
    output.mkdir(parents=True)
    cells={};generation={};arm_configs=configs(study)
    for arm in protocol['arms']:
        cells[arm]=admit_cell(evidence/'cells'/arm,arm_configs[arm],study)
    for seed in (0,1009):
        a,b=(cells[f'{kind}_{seed}'] for kind in ('s1','s3'))
        generation[str(seed)]=dict(original_strict=compare_coupling(a['signatures'],b['signatures'],questions),
            diagnostic=generation_coupling(a['signatures'],b['signatures'],questions))
    atomic_json(output/'generation.json',generation)
    cases,references,skipped=collect_cases(cells,questions)
    atomic_json(output/'cases.json',cases);atomic_json(output/'skipped.json',skipped)
    all_runs={};logical={};start=time.perf_counter()
    for business in businesses:
        snapshots=[database_root/f'{a}/{business}.duckdb' for a in protocol['database_arms']]
        logical[business]=logical_snapshot_check(*snapshots)
        indices=[i for i,c in enumerate(cases) if c['business_id']==business]
        all_runs[business]={i:[] for i in indices}
        for snapshot,arm in zip(snapshots,protocol['database_arms']):
            for repeat in range(2):
                started=time.perf_counter();pool=PersistentSandboxPool(max_workers=4)
                try:
                    control=pool.execute("RESULT={'type':'number','answer':con.execute(\"SELECT current_setting('threads')\").fetchone()[0]}",snapshot,'q_setting','2026-01-01')
                    require(control.ok,'Could not inspect default thread setting')
                    def execute(i):
                        c=cases[i];out=pool.execute(c['code'],snapshot,c['question_id'],c['as_of_date'],timeout_s=10)
                        return dict(ok=out.ok,record=out.record,error=out.error,elapsed_ms=out.elapsed_ms)
                    with ThreadPoolExecutor(max_workers=4) as executor:outcomes=list(executor.map(execute,indices))
                finally:pool.close()
                for i,o in zip(indices,outcomes):all_runs[business][i].append(o)
                atomic_json(output/f'{business}_{arm}_{repeat}.json',dict(case_ids=indices,outcomes=outcomes,
                    observed_threads=control.record['answer'],seconds=time.perf_counter()-started))
                print(json.dumps(dict(business=business,snapshot=arm,repeat=repeat,cases=len(indices),
                    failed=sum(not o['ok'] for o in outcomes),elapsed=time.perf_counter()-start)),flush=True)
    for name,info in manifests.items():require(sha(database_root/name)==info['sha256'],'Read-only audit mutated snapshot')
    analysis=summarize(cells,questions,cases,references,skipped,all_runs,
                       resolve_failed_repeat=resolve_failed_repeat,compare_original_errors=compare_original_errors)
    if resolve_failed_repeat:
        atomic_json(output/'primary_source_matching.json',summarize(cells,questions,cases,references,skipped,all_runs,
                    compare_original_errors=compare_original_errors))
    atomic_json(output/'analysis.json',analysis);atomic_json(output/'logical_snapshots.json',logical)
    report=dict(decision='RESEARCH_ONLY_REVIEW_REQUIRED',original_P1_decision='BLOCKED',admits_process=False,
        labels_read=0,model_calls=0,gpu_launch_approved=False,questions=len(questions),businesses=len(businesses),
        completed_arms=protocol['arms'],missing_arms=[n for n,*_ in SCHEDULE if n not in cells],paths=sum(len(paths(t,a.startswith('s3_'))) for a,c in cells.items() for t in c['traces'].values()),
        recorded_stages=sum(len(c['origins']) for c in cases)+len(skipped),unique_programs=len(cases),
        replay_executions=4*len(cases),skipped_stages=len(skipped),counts=analysis['counts'],generation=generation,
        elapsed_cpu_seconds=time.perf_counter()-start,protocol_sha256=sha(protocol_path),snapshot_manifest_sha256=sha(manifest_path),
        runtime=dict(python=platform.python_version(),packages={n:importlib.metadata.version(n) for n in ('duckdb','pandas','numpy')}),
        limits='Fixed recorded programs only; repair/promotion/closed-day selection not regenerated. Observed uncertainty is not a bound on unseen instability. No scores or old-P1 admission.')
    atomic_json(output/'report.json',report)
    return report


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ('evidence','database-root','manifest','protocol','out'):parser.add_argument('--'+name,type=Path,required=True)
    args=parser.parse_args()
    print(json.dumps(audit(args.evidence,args.database_root,args.manifest,args.protocol,args.out),indent=2))

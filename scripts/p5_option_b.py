"""Prospective option-B execution admission and conservative PA evaluation."""
from __future__ import annotations

import argparse
from collections import Counter
import csv
import io
import json
from pathlib import Path
import shutil
import sys
import tarfile
import tempfile

if __package__ in (None, ''):
    sys.path[:0] = [str(Path(__file__).resolve().parents[1]), str(Path(__file__).resolve().parents[1]/'src')]

from datamate.eval_pa import score_single_prediction
from datamate.splits import BUSINESS_TO_INDUSTRY
from scripts import analyze_p5_controller as legacy
from scripts import p5_controller_study as worker
from scripts.audit_p5_execution import audit, collect_cases, logical_snapshot_check, summarize
from scripts.collect_research_evidence import verify_and_extract
from scripts.eval_report import categorize
from scripts.research_benchmark import atomic_json

SCHEMA = 'p5_controller_study_b_v1'
POLICY = dict(version=1, source_mapping='narrow_failed_repeat_v1', original_error_text=True,
              snapshots=2, repetitions=2, workers=4, threads='default', all_arm_logical_equality=True,
              uncertainty='union_all_admitted_processes', paired_unknown=[-2,2],
              quality='observed_and_conservative_original_gates', null='maximum_absolute_interval_endpoint')
EXTRA_FILES = ('generation_checks.json', 'execution_protocol.json', 'database_manifest.json',
               'all_databases.json', 'execution_audit.tar.gz', 'execution_snapshots.tar.gz')


def validate_policy(study):
    worker.require(study.get('schema') == SCHEMA and worker.encoded(study.get('option_b_policy')) == worker.encoded(POLICY),
                   'Option B policy differs from the reviewed prospective protocol')


def pack_owned(files, target):
    worker.require(not target.exists(), 'Preserve the earlier sealed archive')
    manifest=dict(files={n:dict(bytes=p.stat().st_size,sha256=worker.sha(p)) for n,p in files.items()})
    raw=(json.dumps(manifest,indent=2)+'\n').encode()
    partial=target.with_suffix('.partial')
    with tarfile.open(partial,'w:gz') as tar:
        for name,p in files.items():tar.add(p,arcname=name,recursive=False)
        member=tarfile.TarInfo('manifest.json');member.size=len(raw);tar.addfile(member,io.BytesIO(raw))
    partial.replace(target)


def qualify_execution(root, study):
    """Runs after all six GPU arms and engine shutdown; no model calls or labels."""
    validate_policy(study)
    arms=[a for a,*_ in worker.SCHEDULE];businesses=sorted({q['business_id'] for q in study['questions']})
    files={f'{a}/{b}.duckdb':root/f'cells/{a}/databases/{b}.duckdb' for a in arms for b in businesses}
    hashes={n:dict(bytes=p.stat().st_size,sha256=worker.sha(p)) for n,p in files.items()}
    reference='s1_1009';logical={}
    for arm in arms:
        if arm==reference:continue
        for business in businesses:
            logical[f'{arm}/{business}']=logical_snapshot_check(files[f'{reference}/{business}.duckdb'],files[f'{arm}/{business}.duckdb'])
    atomic_json(root/'all_databases.json',dict(files=hashes,reference_arm=reference,logical_equal=logical))
    snapshots=root/'execution_snapshots';snapshots.mkdir()
    selected={}
    for arm in ('s1_1009','s3_1009'):
        for business in businesses:
            name=f'{arm}/{business}.duckdb';dest=snapshots/name;dest.parent.mkdir(exist_ok=True)
            shutil.copyfile(files[name],dest);selected[name]=dest
    snapshot_manifest=dict(files={n:hashes[n] for n in selected})
    atomic_json(root/'database_manifest.json',snapshot_manifest)
    protocol=dict(schema='p5_option_b_cpu_audit_v1',gpu_launch_approved=False,
        source_study_sha256=worker.sha(root/'study.json'),arms=arms,database_arms=['s1_1009','s3_1009'])
    atomic_json(root/'execution_protocol.json',protocol)
    audit(root,snapshots,root/'database_manifest.json',root/'execution_protocol.json',root/'execution_audit',
          resolve_failed_repeat=True,compare_original_errors=True)
    for n,p in files.items():worker.require(worker.sha(p)==hashes[n]['sha256'],'Original arm database changed during audit')
    pack_owned({p.name:p for p in (root/'execution_audit').glob('*.json')},root/'execution_audit.tar.gz')
    pack_owned(selected,root/'execution_snapshots.tar.gz')


def admit_execution(root, study, cells, coupling):
    """Recompute uncertainty from owned raw CPU outcomes before any reference access."""
    validate_policy(study)
    worker.require(json.loads((root/'generation_checks.json').read_text())==coupling,'Native generation checks differ')
    questions={q['id']:q for q in study['questions']};businesses=sorted({q['business_id'] for q in questions.values()})
    native=json.loads((root/'all_databases.json').read_text())
    arms=[a for a,*_ in worker.SCHEDULE]
    expected={f'{a}/{b}.duckdb' for a in arms for b in businesses}
    logical_expected={f'{a}/{b}' for a in arms if a!='s1_1009' for b in businesses}
    worker.require(set(native['files'])==expected and native['reference_arm']=='s1_1009'
                   and set(native['logical_equal'])==logical_expected,'All-arm snapshot inventory differs')
    worker.require(all(tables and all(v['two_way_except_all_rows']==0 for v in tables.values())
                       for tables in native['logical_equal'].values()),'Arm datasets differ')
    protocol=dict(schema='p5_option_b_cpu_audit_v1',gpu_launch_approved=False,
        source_study_sha256=worker.sha(root/'study.json'),arms=arms,database_arms=['s1_1009','s3_1009'])
    worker.require(json.loads((root/'execution_protocol.json').read_text())==protocol,'Execution protocol changed')
    with tempfile.TemporaryDirectory() as tmp:
        folder=Path(tmp);audit_root=folder/'audit';snapshots=folder/'snapshots'
        verify_and_extract((root/'execution_audit.tar.gz').read_bytes(),worker.sha(root/'execution_audit.tar.gz'),audit_root,max_uncompressed_bytes=512*1024*1024)
        snapshot_manifest=verify_and_extract((root/'execution_snapshots.tar.gz').read_bytes(),worker.sha(root/'execution_snapshots.tar.gz'),snapshots,max_uncompressed_bytes=512*1024*1024)
        worker.require(snapshot_manifest==json.loads((root/'database_manifest.json').read_text()),'Snapshot manifests differ')
        snapshot_names={f'{a}/{b}.duckdb' for a in protocol['database_arms'] for b in businesses}
        worker.require(set(snapshot_manifest['files'])==snapshot_names and all(snapshot_manifest['files'][n]==native['files'][n] for n in snapshot_names),'Audit snapshots differ from native arm data')
        logical={b:logical_snapshot_check(snapshots/f's1_1009/{b}.duckdb',snapshots/f's3_1009/{b}.duckdb') for b in businesses}
        worker.require(logical==json.loads((audit_root/'logical_snapshots.json').read_text()),'Saved logical audit differs from snapshot contents')
        worker.require(all(tables==logical[key.rsplit('/',1)[1]] for key,tables in native['logical_equal'].items()),'All-arm logical metadata contradicts the snapshots')
        cases,refs,skipped=collect_cases(cells,questions)
        worker.require(worker.encoded(cases)==worker.encoded(json.loads((audit_root/'cases.json').read_text()))
                       and skipped==json.loads((audit_root/'skipped.json').read_text()),'CPU cases do not bind to native traces')
        runs={};expected_audit={'cases.json','skipped.json','generation.json','analysis.json','report.json','logical_snapshots.json','primary_source_matching.json'}
        for business in businesses:
            indices=[i for i,c in enumerate(cases) if c['business_id']==business];runs[business]={i:[] for i in indices}
            for arm in protocol['database_arms']:
                for repeat in range(2):
                    name=f'{business}_{arm}_{repeat}.json';expected_audit.add(name)
                    row=json.loads((audit_root/name).read_text())
                    worker.require(row['case_ids']==indices and len(row['outcomes'])==len(indices)
                                   and type(row['observed_threads']) is int and row['observed_threads']>=1,'CPU replay coverage differs')
                    for i,out in zip(indices,row['outcomes']):runs[business][i].append(out)
        worker.require(set(json.loads((audit_root/'manifest.json').read_text())['files'])==expected_audit,'CPU archive has missing/extra evidence')
        expected_generation={s:{k:coupling[s][k] for k in ('original_strict','diagnostic')} for s in ('0','1009')}
        worker.require(json.loads((audit_root/'generation.json').read_text())==expected_generation,'CPU generation comparison differs from native evidence')
        result=summarize(cells,questions,cases,refs,skipped,runs,resolve_failed_repeat=True,compare_original_errors=True)
        worker.require(result==json.loads((audit_root/'analysis.json').read_text()),'Saved uncertainty/conditional votes differ from raw outcomes')
        primary=summarize(cells,questions,cases,refs,skipped,runs,compare_original_errors=True)
        worker.require(primary==json.loads((audit_root/'primary_source_matching.json').read_text()),'Primary source comparison changed')
        report=json.loads((audit_root/'report.json').read_text())
        worker.require(report['labels_read']==report['model_calls']==0 and report['missing_arms']==[]
                       and report['completed_arms']==arms and report['protocol_sha256']==worker.sha(root/'execution_protocol.json')
                       and report['snapshot_manifest_sha256']==worker.sha(root/'database_manifest.json')
                       and report['questions']==len(questions) and report['businesses']==len(businesses)
                       and report['unique_programs']==len(cases) and report['recorded_stages']==sum(len(c['origins']) for c in cases)+len(skipped)
                       and report['replay_executions']==4*len(cases) and report['counts']==result['counts'], 'Execution report/provenance differs')
        worker.require(report['runtime']['python']==study['python'] and all(report['runtime']['packages'][k]==study['pins'][k]
                       for k in ('duckdb','pandas')), 'Execution audit runtime differs from the frozen study')
    uncertain={r['question_id'] for r in result['question_ledger'] if r['in_observed_uncertainty_set']}
    for check in coupling.values():uncertain.update(check['diagnostic']['execution_differences'])
    worker.require(uncertain<=set(questions),'Uncertainty includes an unregistered question')
    return dict(uncertain_ids=sorted(uncertain),counts=result['counts'],report=report,
                audit_sha256=worker.sha(root/'execution_audit.tar.gz'))


def admit_process(root, study, study_sha256):
    worker.validate_study(study)
    validate_policy(study)
    return legacy.admit_process(root,study,study_sha256)


def conservative(left, right, uncertain):
    return ({i:1 if i in uncertain else s for i,s in left.items()},
            {i:-1 if i in uncertain else s for i,s in right.items()})


def null_hurdle(left, right, uncertain, floor=.023):
    worker.require(left.keys()==right.keys() and bool(left) and uncertain<=set(left),'Invalid paired null cohort')
    stable=sum(right[i]-left[i] for i in left if i not in uncertain)
    interval=[(stable-2*len(uncertain))/len(left),(stable+2*len(uncertain))/len(left)]
    observed=sum(right[i]-left[i] for i in left)/len(left)
    return max(floor,abs(observed),*(abs(v) for v in interval)),dict(observed_delta=observed,observed_U_interval=interval)


def analyze(study_path, roots, output, *, admit_only=False, gold_path=worker.ROOT/'dataset/train/answers.jsonl'):
    study=json.loads(study_path.read_text());worker.validate_study(study);validate_policy(study)
    worker.require(len(roots) in (1,2) and not output.exists(),'Use fresh analysis output and ordered P1[,P2]')
    output.mkdir(parents=True);admitted=[]
    try:
        for index,root in enumerate(roots,1):
            result=admit_process(root,study,worker.sha(study_path))
            worker.require(result['runtime']['process']==index,'Processes must be P1 then P2')
            admitted.append(result)
        if len(admitted)==2:
            a,b=(p['runtime'] for p in admitted)
            hardware=lambda r:[','.join(line.split(',')[:4]).strip() for line in r['gpu'].splitlines()]
            worker.require(a['pid']!=b['pid'] and hardware(a)==hardware(b) and a['packages']==b['packages'], 'Processes/hardware/packages differ')
            worker.require({k:v for k,v in a['env'].items() if k not in a['fresh_cache_roots']}
                =={k:v for k,v in b['env'].items() if k not in b['fresh_cache_roots']}
                and not set(a['fresh_cache_roots'].values())&set(b['fresh_cache_roots'].values()), 'Environment/cache drift')
            worker.require(b['continuation']['p1_manifest_sha256']==admitted[0]['manifest_sha256'],'P2 bound to another P1')
    except (ValueError,KeyError,TypeError,OSError) as exc:
        result=dict(decision='BLOCKED_ADMISSION',labels_read=0,error=str(exc),study_sha256=worker.sha(study_path))
        atomic_json(output/'report.json',result);return result
    questions={q['id']:q for q in study['questions']}
    uncertain=set().union(*(set(p['execution_audit']['uncertain_ids']) for p in admitted))
    admission=dict(policy_schema=SCHEMA,decision='ADMITTED_OPTION_B',labels_read=0,study_sha256=worker.sha(study_path),
        process_manifest_sha256={str(i):p['manifest_sha256'] for i,p in enumerate(admitted,1)},uncertain_ids=sorted(uncertain),
        coupling={str(i):p['coupling'] for i,p in enumerate(admitted,1)})
    atomic_json(output/'admission.json',admission)
    if admit_only:return admission
    gold=legacy.selected_gold(gold_path,set(questions))
    scores=lambda c:{i:score_single_prediction(r,gold[i])[0] for i,r in c['records'].items()}
    greedies=[scores(p['cells']['g']) for p in admitted];hurdle=.023;nulls={}
    pairs=[(f'p{i}_repeat',g,scores(p['cells']['g_repeat'])) for i,(g,p) in enumerate(zip(greedies,admitted),1)]
    if len(admitted)==2:pairs.append(('between_process',*greedies))
    for name,a,b in pairs:
        h,interval=null_hurdle(a,b,uncertain);hurdle=max(hurdle,h)
        nulls[name]=dict(**interval,observed=legacy.paired(a,b,questions))
    cells_report={};ledger=[];runtime_review=False
    for process,p in enumerate(admitted,1):
        for seed in (0,1009):
            g,s,t=(p['cells'][n] for n in ('g',f's1_{seed}',f's3_{seed}'))
            left,one,right=greedies[process-1],scores(s),scores(t)
            actual=legacy.paired(left,right,questions);versus_one=legacy.paired(one,right,questions)
            worst=legacy.paired(*conservative(left,right,uncertain),questions)
            worst_one=legacy.paired(*conservative(one,right,uncertain),questions)
            coverage=legacy.diversity(g,t,questions)
            observed_decision,observed_gates=legacy.cell_decision(actual,versus_one,hurdle,coverage)
            robust_decision,robust_gates=legacy.cell_decision(worst,worst_one,hurdle,coverage)
            decision='PASS' if observed_decision==robust_decision=='PASS' else 'REJECT' if observed_decision=='REJECT' else 'INCONCLUSIVE'
            slowdown=t['summary']['elapsed_seconds']/g['summary']['elapsed_seconds']-1;runtime_review|=slowdown>.20
            groups={}
            for dimension,classify in [('business',lambda q:q['business_id']),('category',lambda q:categorize(q['question'])),
                    ('industry',lambda q:BUSINESS_TO_INDUSTRY.get(q['business_id'],'unknown')),('reference_type',lambda q:gold[q['id']]['type'])]:
                groups[dimension]={name:{arm:legacy.bucket([v[i] for i,q in questions.items() if classify(q)==name])
                    for arm,v in [('g',left),('s1',one),('s3',right)]} for name in sorted({classify(q) for q in questions.values()})}
            cells_report[f'p{process}_seed{seed}']=dict(decision=decision,observed_gates=observed_gates,conservative_gates=robust_gates,
                observed=actual,versus_s1=versus_one,conservative=worst,conservative_versus_s1=worst_one,
                overall={a:legacy.bucket(list(v.values())) for a,v in [('g',left),('s1',one),('s3',right)]},by=groups,
                decomposition_g=legacy.decomposition(left,right,g['records'],t['records']),
                decomposition_s1=legacy.decomposition(one,right,s['records'],t['records']),
                runtime_review_required=slowdown>.20,slowdown=slowdown,diversity_vs_g=coverage,
                diversity_vs_s1=legacy.diversity(s,t,questions),
                diagnostic_path0_fallback=legacy.paired(left,{i:score_single_prediction(trace['task_contract']['self_consistency_v1']['diagnostic_path0_fallback'],gold[i])[0]
                    for i,trace in t['traces'].items()},questions),diagnostic_is_gate=False)
            for i,q in questions.items():ledger.append(dict(process=process,seed=seed,question_id=i,business_id=q['business_id'],
                category=categorize(q['question']),reference_type=gold[i]['type'],g_score=left[i],s1_score=one[i],s3_score=right[i],
                delta_score=right[i]-left[i],in_observed_U=i in uncertain))
    decisions=[c['decision'] for c in cells_report.values()]
    decision=('P1_PASS_REVIEW_REQUIRED' if len(admitted)==1 else 'INCONCLUSIVE_RUNTIME_REVIEW' if runtime_review else 'KEEP_CANDIDATE_REVIEW_REQUIRED')
    if 'REJECT' in decisions:decision='REJECT'
    elif 'INCONCLUSIVE' in decisions:decision='INCONCLUSIVE'
    report=dict(**{k:v for k,v in admission.items() if k not in ('decision','labels_read')},decision=decision,labels_read=len(gold),
        noise_hurdle=hurdle,null_comparisons=nulls,cells=cells_report,
        execution={f'p{i}_{n}':legacy.execution(c) for i,p in enumerate(admitted,1) for n,c in p['cells'].items()},
        process_cost={str(i):dict(total_wall_seconds=p['summary']['elapsed_seconds'],load_seconds=p['runtime']['load_seconds'],
            preflight_seconds=p['runtime']['preflight_seconds'],native_calls=p['summary']['native_calls'],sequences=p['summary']['sequences']) for i,p in enumerate(admitted,1)},
        early_vote_diagnostic={f'p{i}_{seed}':legacy.early_vote_diagnostic(p['cells'][f's3_{seed}'])
                              for i,p in enumerate(admitted,1) for seed in (0,1009)},
        limitations=['All610 exposed development; no independent generalization claim.','Conservative gates conditional on observed U; finite replays cannot bound unseen instability.',
            'CIs conditional on fixed process/seed cells; repeated questions are not independent samples.','Fixed arm order warms later arms; slowdown>20% requires review.',
            'No automatic P2, deployment or six-hour budget approval.'])
    atomic_json(output/'report.json',report)
    with (output/'ledger.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(ledger[0]));w.writeheader();w.writerows(ledger)
    if decision=='P1_PASS_REVIEW_REQUIRED':atomic_json(output/'continuation_request.json',dict(approved=False,reviewer='',
        study_sha256=worker.sha(study_path),p1_manifest_sha256=admitted[0]['manifest_sha256'],p1_analysis_sha256=worker.sha(output/'report.json')))
    return report


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--study',type=Path,required=True);parser.add_argument('--process-results',type=Path,nargs='+',required=True)
    parser.add_argument('--out',type=Path,required=True);parser.add_argument('--admit-only',action='store_true')
    args=parser.parse_args();result=analyze(args.study,args.process_results,args.out,admit_only=args.admit_only)
    print(json.dumps({k:result[k] for k in ('decision','labels_read')},indent=2))

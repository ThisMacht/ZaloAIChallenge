"""Frozen P6 pair, native admission, execution sensitivity and selected-label analysis."""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import platform
import shutil
import subprocess
import sys
import tempfile
import time

if __package__ in (None, ''):
    sys.path[:0] = [str(Path(__file__).resolve().parents[1]/'src'), str(Path(__file__).resolve().parents[1])]

from datamate.agent.executor import PersistentSandboxPool
from datamate.eval_pa import score_single_prediction
from datamate.provenance import inference_source_fingerprint
from datamate.splits import get_experiment_split, BUSINESS_TO_INDUSTRY
from scripts import analyze_p5_controller as checks
from scripts.audit_p5_execution import collect_cases, logical_snapshot_check, summarize
from scripts.collect_research_evidence import verify_and_extract
from scripts.p5_native_pilot import ENV, CACHE_KEYS, inspect_weights, gpu_snapshot
from scripts.p5_option_b import conservative, pack_owned
from scripts.research_benchmark import atomic_json, load_backend, run, validate_p6_pair


def sha(path):
    with Path(path).open('rb') as f:
        return hashlib.file_digest(f,'sha256').hexdigest()


def validate(root):
    manifest=json.loads((root/'manifest.json').read_text())['files']
    for name,info in manifest.items():
        p=root/name
        if not p.is_file() or p.is_symlink() or p.stat().st_size!=info['bytes'] or sha(p)!=info['sha256']:
            raise ValueError('Changed P6 payload: '+name)
    study=json.loads((root/'study.json').read_text())
    if study.get('schema') == 'p5_grain_pair_v1':
        from scripts.p5_grain_experiment import validate_study
        return validate_study(root, study)
    if (study['schema']!='p6_pair_v1' or study['inference_source_sha256']!=inference_source_fingerprint()
            or list(study['configs'])!=['control','treatment']
            or len(study['questions'])!=610 or len({q['id'] for q in study['questions']})!=610):
        raise ValueError('P6 source/schema differs')
    actual=[json.loads(line) for line in (root/'dataset/train/questions.jsonl').read_text().splitlines()]
    if actual!=study['questions']:
        raise ValueError('P6 question content/order differs')
    if {q['business_id'] for q in actual}!=set(get_experiment_split().development_businesses):
        raise ValueError('P6 requires development businesses only')
    before=Path.cwd()
    try:
        os.chdir(root)
        validate_p6_pair(study['configs']['control'],study['configs']['treatment'])
    finally:
        os.chdir(before)
    return study


def cell(root, study, arm):
    specific={**study,'initial_prompts':study['initial_prompts'][arm]}
    return checks.admit_cell(root/'cells'/arm,study['configs'][arm],specific)


def execution_audit(output, study, cells):
    questions={q['id']:q for q in study['questions']}
    cases,refs,skipped=collect_cases(cells,questions)
    runs={};logical={};database_hashes={};metadata={}
    for business in sorted({q['business_id'] for q in questions.values()}):
        paths=[output/f'cells/{arm}/databases/{business}.duckdb' for arm in cells]
        logical[business]=logical_snapshot_check(*paths)
        if any(v['two_way_except_all_rows'] for v in logical[business].values()):
            raise ValueError('P6 arms compiled different data')
        indices=[i for i,c in enumerate(cases) if c['business_id']==business]
        runs[business]={i:[] for i in indices}
        for path in paths:
            database_hashes[path.relative_to(output).as_posix()]=sha(path)
            for repeat in range(2):
                pool=PersistentSandboxPool(max_workers=4)
                try:
                    control=pool.execute("RESULT={'type':'number','answer':con.execute(\"SELECT current_setting('threads')\").fetchone()[0]}",path,'q_setting','2026-01-01')
                    if not control.ok:
                        raise ValueError('P6 CPU thread probe failed')
                    def execute(i):
                        c=cases[i];o=pool.execute(c['code'],path,c['question_id'],c['as_of_date'],timeout_s=10)
                        return dict(ok=o.ok,record=o.record,error=o.error)
                    with ThreadPoolExecutor(max_workers=4) as executor:
                        outcomes=list(executor.map(execute,indices))
                finally:
                    pool.close()
                for i,o in zip(indices,outcomes):
                    runs[business][i].append(o)
                metadata[f'{business}/{path.parents[1].name}/{repeat}']=control.record['answer']
        print('P6_CPU_EXECUTION',business,len(indices),flush=True)
    for name,digest in database_hashes.items():
        if sha(output/name)!=digest:
            raise ValueError('Read-only replay changed a database')
    analysis=summarize(cells,questions,cases,refs,skipped,runs,
                       resolve_failed_repeat=True,compare_original_errors=True)
    result=dict(cases=cases,skipped=skipped,runs=runs,logical=logical,database_sha256=database_hashes,
                observed_threads=metadata,analysis=analysis,labels_read=0,model_calls=0)
    atomic_json(output/'execution.json',result)
    return result


def run_pair(root, output, result_path):
    study=validate(root)
    if platform.python_version()!=study['python'] or any(
            importlib.metadata.version(k).split('+')[0]!=v for k,v in study['pins'].items()):
        raise ValueError('P6 pinned environment differs')
    if any(os.environ.get(k)!=v for k,v in ENV.items()) or os.environ.get('PYTHONHASHSEED')!='0':
        raise ValueError('Use isolated P6 environment')
    if subprocess.check_output(['nvidia-smi','--query-compute-apps=pid','--format=csv,noheader'],text=True).strip():
        raise ValueError('Another GPU process is active')
    from huggingface_hub import snapshot_download
    snapshot=Path(snapshot_download('Qwen/Qwen3-14B',revision=study['revision'],local_files_only=True))
    if any(sha(snapshot/name)!=digest for name,digest in study['model_asset_sha256'].items()):
        raise ValueError('P6 tokenizer/model assets changed')
    weights=inspect_weights(snapshot,study['model_weight_sha256'])
    if weights['parameters']!=14768307200:
        raise ValueError('P6 model parameter count changed')
    output.mkdir(parents=True,exist_ok=False)
    caches={k:output/'cache'/k.lower() for k in CACHE_KEYS}
    for k,p in caches.items():
        if p.exists():raise ValueError('P6 requires fresh caches')
        os.environ[k]=str(p)
    atomic_json(output/'study.json',study)
    started=time.perf_counter();backend=load_backend(study['configs']['control'])
    backend.verified_parameter_count=weights['parameters']
    runtime=dict(python=platform.python_version(),gpu=gpu_snapshot(),weights=weights,
        packages={k:importlib.metadata.version(k) for k in study['pins']},
        load_seconds=time.perf_counter()-started,cache_roots={k:str(v) for k,v in caches.items()},
        env={k:os.environ.get(k) for k in (*ENV,'PYTHONHASHSEED')},labels_read=0)
    atomic_json(output/'runtime.json',runtime)
    try:
        os.chdir(root)
        for arm,config in study['configs'].items():
            atomic_json(output/'progress.json',dict(state='running',arm=arm,labels_read=0))
            run(config,root/'dataset/train',output/'cells'/arm,backend=backend,emit_artifacts=False)
            admitted=cell(output,study,arm)
            if admitted['counts']['calls']>48:
                raise ValueError('P6 native-call bound exceeded')
    finally:
        backend.close()
    cells={arm:cell(output,study,arm) for arm in study['configs']}
    atomic_json(output/'progress.json',dict(state='cpu_execution_audit',labels_read=0))
    execution_audit(output,study,cells)
    atomic_json(output/'progress.json',dict(state='complete',labels_read=0,elapsed_seconds=time.perf_counter()-started))
    owned={n:output/n for n in ['study.json','runtime.json','progress.json','execution.json']}
    for arm in cells:
        owned[f'cells/{arm}/evidence.tar.gz']=output/f'cells/{arm}/evidence.tar.gz'
    for p in (output/'cells').glob('*/databases/*.duckdb'):
        owned[p.relative_to(output).as_posix()]=p
    pack_owned(owned,result_path)
    print('RESULT_FILE',result_path,flush=True);print('RESULT_SHA256',sha(result_path),flush=True)


def admit(root, collected):
    study=validate(root)
    if json.loads((collected/'study.json').read_text())!=study:
        raise ValueError('P6 sealed study differs')
    manifest=json.loads((collected/'manifest.json').read_text())['files']
    businesses={q['business_id'] for q in study['questions']}
    expected={'study.json','runtime.json','progress.json','execution.json'}
    expected|={f'cells/{a}/evidence.tar.gz' for a in study['configs']}
    expected|={f'cells/{a}/databases/{b}.duckdb' for a in study['configs'] for b in businesses}
    if set(manifest)!=expected or json.loads((collected/'progress.json').read_text())['state']!='complete':
        raise ValueError('P6 result incomplete or inventory differs')
    for n,v in manifest.items():
        p=collected/n
        if p.is_symlink() or p.stat().st_size!=v['bytes'] or sha(p)!=v['sha256']:
            raise ValueError('Changed P6 result: '+n)
    runtime=json.loads((collected/'runtime.json').read_text())
    if (runtime['python']!=study['python'] or runtime['labels_read']!=0
            or any(runtime['packages'][k].split('+')[0]!=v for k,v in study['pins'].items())
            or {k:v['sha256'] for k,v in runtime['weights']['files'].items() if k.endswith('.safetensors')}
               !=study['model_weight_sha256']
            or any(runtime['env'][k]!=v for k,v in ENV.items())):
        raise ValueError('P6 process runtime differs')
    cells={}
    with tempfile.TemporaryDirectory() as temporary:
        work=Path(temporary)
        for arm in study['configs']:
            archive=collected/f'cells/{arm}/evidence.tar.gz'
            dest=work/'cells'/arm
            verify_and_extract(archive.read_bytes(),sha(archive),dest,max_uncompressed_bytes=1024*1024*1024)
            cells[arm]=cell(work,study,arm)
    execution=json.loads((collected/'execution.json').read_text())
    questions={q['id']:q for q in study['questions']}
    cases,refs,skipped=collect_cases(cells,questions)
    if execution['cases']!=cases or execution['skipped']!=skipped:
        raise ValueError('P6 CPU programs differ from native traces')
    runs={b:{int(i):out for i,out in row.items()} for b,row in execution['runs'].items()}
    for business in {q['business_id'] for q in questions.values()}:
        indices={i for i,c in enumerate(cases) if c['business_id']==business}
        if set(runs[business])!=indices or any(len(out)!=4 for out in runs[business].values()):
            raise ValueError('P6 CPU replay coverage differs')
        paths=[collected/f'cells/{arm}/databases/{business}.duckdb' for arm in cells]
        logical=logical_snapshot_check(*paths)
        if (logical!=execution['logical'][business] or not logical
                or any(v['two_way_except_all_rows'] for v in logical.values())):
            raise ValueError('P6 logical database evidence differs')
    if set(execution['database_sha256'])!=expected-{'study.json','runtime.json','progress.json','execution.json',
            'cells/control/evidence.tar.gz','cells/treatment/evidence.tar.gz'}:
        raise ValueError('P6 CPU database inventory differs')
    if len(execution['observed_threads'])!=4*len(businesses) or any(
            type(n) is not int or n<1 for n in execution['observed_threads'].values()):
        raise ValueError('P6 thread evidence incomplete')
    for n,digest in execution['database_sha256'].items():
        if sha(collected/n)!=digest:raise ValueError('P6 replay database changed')
    derived=summarize(cells,questions,cases,refs,skipped,runs,resolve_failed_repeat=True,compare_original_errors=True)
    if derived!=execution['analysis'] or execution['labels_read']!=0 or execution['model_calls']!=0:
        raise ValueError('P6 uncertainty differs from raw replay evidence')
    if study['schema'] == 'p5_grain_pair_v1':
        from scripts.p5_grain_experiment import admit_feature
        admit_feature(root, study, cells)
    else:
        expected={q['question_id']:q for q in json.loads((root/'cpu_prompts.json').read_text())}
        for qid,t in cells['treatment']['traces'].items():
            meta=t['task_contract']['examples_v1'];cpu=expected[qid]
            keys={'bank_sha256','retrieved','dropped_for_context','example_ids','source_businesses','source_questions'}
            if set(meta)!=keys or meta!={k:cpu[k] for k in keys}:
                raise ValueError('P6 retrieval differs from qualified CPU selection')
    return study,cells,derived


def analyze(root, collected, output, gold, admit_only=False):
    study,cells,audit=admit(root,collected)
    output.mkdir(parents=True,exist_ok=False)
    U={r['question_id'] for r in audit['question_ledger'] if r['in_observed_uncertainty_set']}
    result=dict(decision='ADMITTED_GRAIN' if study['schema']=='p5_grain_pair_v1' else 'ADMITTED_P6',labels_read=0,uncertain_ids=sorted(U),source_manifest_sha256=sha(root/'manifest.json'),
                result_manifest_sha256=sha(collected/'manifest.json'))
    if study['schema']=='p5_grain_pair_v1':
        selected={r['question_id'] for r in json.loads((root/'cpu_prompts.json').read_text()) if r['changed']}
        result['outside_initial_generation_changes']=[q['id'] for q in study['questions'] if q['id'] not in selected
            and cells['control']['traces'][q['id']]['sql_attempts'][0]['raw_output'] != cells['treatment']['traces'][q['id']]['sql_attempts'][0]['raw_output']]
    atomic_json(output/'admission.json',result)
    if admit_only:return result
    questions={q['id']:q for q in study['questions']}
    references=checks.selected_gold(gold,set(questions))
    scores={a:{i:score_single_prediction(r,references[i])[0] for i,r in c['records'].items()} for a,c in cells.items()}
    left,right=scores['control'],scores['treatment']
    actual=checks.paired(left,right,questions);worst=checks.paired(*conservative(left,right,U),questions)
    def gate(p):
        return dict(delta=p['right_minus_left_pa']>study['gates']['minimum_delta_pa'],
            ci=p['business_cluster_percentile_interval_95'][0]>=-.01,category=not p['regressed_categories'])
    observed,robust=gate(actual),gate(worst)
    decision=('CANDIDATE_REVIEW_REQUIRED' if all(observed.values()) and all(robust.values()) else
              'INCONCLUSIVE' if all(observed.values()) or abs(actual['right_minus_left_pa'])<=study['gates']['minimum_delta_pa'] else 'REJECT')
    result.update(decision=decision,labels_read=len(references),overall={a:checks.bucket(list(v.values())) for a,v in scores.items()},
        observed=actual,conservative=worst,observed_gates=observed,conservative_gates=robust,
        decomposition=checks.decomposition(left,right,cells['control']['records'],cells['treatment']['records']),
        by_business={b:{a:checks.bucket([v[i] for i,q in questions.items() if q['business_id']==b]) for a,v in scores.items()}
                     for b in sorted({q['business_id'] for q in questions.values()})},
        execution={a:checks.execution(c) for a,c in cells.items()},
        slowdown=cells['treatment']['summary']['elapsed_seconds']/cells['control']['summary']['elapsed_seconds']-1,
        limitation='Single process, exposed610; no independent improvement or six-hour deployment qualification.')
    selected={r['question_id'] for r in json.loads((root/'cpu_prompts.json').read_text())
              if (r['changed'] if study['schema']=='p5_grain_pair_v1' else r['example_ids'])}
    outside=set(questions)-selected
    result['outside_example_scope']=(checks.paired({i:left[i] for i in outside},{i:right[i] for i in outside},
        {i:questions[i] for i in outside}) if outside else None)
    result['by_industry']={industry:{a:checks.bucket([v[i] for i,q in questions.items()
        if BUSINESS_TO_INDUSTRY.get(q['business_id'],'unknown')==industry]) for a,v in scores.items()}
        for industry in sorted({BUSINESS_TO_INDUSTRY.get(q['business_id'],'unknown') for q in questions.values()})}
    result['by_reference_type']={kind:{a:checks.bucket([v[i] for i in questions if references[i]['type']==kind])
        for a,v in scores.items()} for kind in sorted({v['type'] for v in references.values()})}
    if study['schema']=='p5_grain_pair_v1':
        changed={i for i in questions if not checks.record_equal(cells['control']['records'][i],cells['treatment']['records'][i],i)}
        target_changes=changed & selected
        result['feature_scope']=dict(prompt_changed=len(selected),prompt_unchanged=len(outside),
            records_changed_in_scope=len(target_changes),records_changed_outside_scope=len(changed & outside),
            changed_businesses_in_scope=len({questions[i]['business_id'] for i in target_changes}))
        if result['decision']=='CANDIDATE_REVIEW_REQUIRED' and (
                len(target_changes)<10 or result['feature_scope']['changed_businesses_in_scope']<3
                or result['outside_initial_generation_changes']):
            result['decision']='INCONCLUSIVE'
        result['outside_grain_scope']=result.pop('outside_example_scope')
    atomic_json(output/'report.json',result)
    atomic_json(output/'scores.json',scores)
    return result


def stage(output, *, approved=False, variant='v1'):
    """Reuse the reviewed raw-data transport; never package reference labels.

    variant 'v1': control=no examples, treatment=v1 examples (admitted P6).
    variant 'v2': control=v1 examples, treatment=v2 compatible examples (single-factor follow-up).
    """
    work=Path('outputs/p6_20261115' if variant=='v1' else 'outputs/p6v2_20261115')
    from scripts.p5_controller_study import SCRIPT_FILES
    base=Path('outputs/p5_b_p1_20261114/approved_bundle/p5_controller_fc4f4e3dbe69.tar.gz')
    cpu=json.loads((work/'prompts/report.json').read_text())
    if cpu['decision']!='CPU_QUALIFIED' or cpu['inference_source_sha256']!=inference_source_fingerprint():
        raise ValueError('Matching P6 CPU qualification is required')
    output.mkdir(parents=True,exist_ok=False)
    with tempfile.TemporaryDirectory() as temporary:
        root=Path(temporary)/'input'
        verify_and_extract(base.read_bytes(),'fc4f4e3dbe6969f70805b8f40f25347caa38aac15529d7fdb9ae4d23b5ba2501',
                           root,max_uncompressed_bytes=96*1024*1024)
        old=json.loads((root/'study.json').read_text())
        files={p.relative_to(root).as_posix():p for p in (root/'dataset/train').rglob('*') if p.is_file()}
        files.update({p.as_posix():p for p in Path('src/datamate').rglob('*.py')})
        files.update({f'scripts/{name}':Path('scripts')/name for name in [*SCRIPT_FILES,'p6_experiment.py']})
        bank=Path('outputs/p6_20261115/library/bank.json')
        files['bank.json']=bank
        files['cpu_prompts.json']=work/('prompts/prompts.json' if variant=='v1' else 'prompts/cpu_prompts_pair.json')
        files['protocol.json']=work/'protocol.json'
        files['execution_amendment.json']=Path('outputs/p6_20261115/execution_amendment.json')
        common=dict(experiment='p6_examples',mode='semantic_sql_repair_guarded_values_v2_time_of_day',
            model='Qwen/Qwen3-14B',revision='40c069824f4251a91eefaf281ebe4c544efd3e18',backend='vllm',
            max_tokens=640,context_tokens=32768,thinking=False,repair=True,temperature=0.0,seed=0,
            semantic_views_enabled=False,semantic_views_scope='order_lines',question_ids=[q['id'] for q in old['questions']],
            selection='Frozen exposed screen610; P6 cross-business examples only, no extra model paths',
            example_bank='bank.json',example_bank_sha256=sha(bank),inference_source_sha256=inference_source_fingerprint(),
            p6_gate_status='qualified' if approved else 'awaiting_review',gpu_launch_approved=approved)
        if variant=='v1':
            configs={a:dict(common,name='p6_'+a,mode=common['mode']+('_examples' if a=='treatment' else '')) for a in ['control','treatment']}
        else:
            rulebook=root/'dataset/train/rulebook.md'
            if sha(rulebook)!=json.loads(bank.read_text())['rulebook_sha256']:
                raise ValueError('P6 v2 source rulebook must be the bank rulebook')
            common.update(example_source_rulebook='dataset/train/rulebook.md',example_source_rulebook_sha256=sha(rulebook),
                          selection='Frozen exposed screen610; P6 v1 vs v2 example selection only')
            configs={a:dict(common,name='p6v2_'+a,mode=common['mode']+('_examples_v2' if a=='treatment' else '_examples'))
                     for a in ['control','treatment']}
        prompts=json.loads(files['cpu_prompts.json'].read_text())
        initial={a:{q['question_id']:dict(sha256=q[a+'_sha256'],tokens=q[a+'_tokens'],
            token_sha256=q[a+'_token_sha256'] if a=='treatment' or variant=='v2' else old['initial_prompts'][q['question_id']]['token_sha256'])
            for q in prompts} for a in configs}
        gates=json.loads(files['protocol.json'].read_text())['gpu']
        study=dict(schema='p6_pair_v1',configs=configs,initial_prompts=initial,gates=gates,
            **{k:old[k] for k in ['questions','pins','python','model_asset_sha256','model_weight_sha256']},
            revision=common['revision'],inference_source_sha256=inference_source_fingerprint())
        path=output/'study.json';atomic_json(path,study);files['study.json']=path
        if any('answers' in name or name.endswith('.safetensors') for name in files):
            raise ValueError('Labels/weights must not enter P6 transport')
        if sum(p.stat().st_size for p in files.values())>96*1024*1024:
            raise ValueError('P6 input size exceeds the transport bound')
        archive=output/'payload.tar.gz';pack_owned(files,archive)
        return dict(bundle=str(archive),sha256=sha(archive),bytes=archive.stat().st_size,
            study_sha256=sha(path),gpu_approved=approved,files=len(files),labels_included=False)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action',choices=['stage','check','run','admit','analyze'])
    parser.add_argument('--root',type=Path)
    parser.add_argument('--approve',action='store_true')
    parser.add_argument('--variant',choices=['v1','v2'],default='v1')
    parser.add_argument('--out',type=Path)
    parser.add_argument('--result',type=Path)
    parser.add_argument('--collected',type=Path)
    parser.add_argument('--gold',type=Path,default=Path('dataset/train/answers.jsonl'))
    args=parser.parse_args()
    if args.action=='stage':
        print(json.dumps(stage(args.out,approved=args.approve,variant=args.variant),indent=2));raise SystemExit(0)
    root=args.root.resolve()
    if args.action=='check':
        validate(root);print('P6_PAYLOAD_VERIFIED')
    elif args.action=='run':run_pair(root,args.out.resolve(),args.result.resolve())
    else:print(json.dumps(analyze(root,args.collected.resolve(),args.out.resolve(),args.gold.resolve(),args.action=='admit'),indent=2))

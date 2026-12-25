"""Freeze and admit the grain-input pair, reusing the reviewed P6 transport/runner."""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[1]
if __package__ in (None, ''):
    sys.path[:0] = [str(ROOT/'src'), str(ROOT)]

from datamate.deployment import RUNTIME_PACKAGES
from datamate.provenance import inference_source_fingerprint
from datamate.splits import get_experiment_split
from scripts.p5_native_pilot import ENV
from scripts.p5_option_b import pack_owned
from scripts.research_benchmark import atomic_json, sha256 as sha, validate_grain_pair


def validate_study(root, study):
    if (study['inference_source_sha256'] != inference_source_fingerprint()
            or list(study['configs']) != ['control','treatment']
            or study['python'] != '3.13.11' or study['pins'] != RUNTIME_PACKAGES
            or study['revision'] != '40c069824f4251a91eefaf281ebe4c544efd3e18'):
        raise ValueError('Grain study source/profile/order differs')
    actual = [json.loads(line) for line in (root/'dataset/train/questions.jsonl').read_text().splitlines()]
    if (actual != study['questions'] or len(actual) != 610 or len({q['id'] for q in actual}) != 610
            or {q['business_id'] for q in actual} != set(get_experiment_split().development_businesses)
            or any((root/'dataset/train').rglob('*answers*'))):
        raise ValueError('Grain study requires the frozen development-only unlabeled cohort')
    validate_grain_pair(study['configs']['control'],study['configs']['treatment'])
    ids = [q['id'] for q in actual]
    if any(c['question_ids']!=ids for c in study['configs'].values()):
        raise ValueError('Grain study question order differs')
    cpu = json.loads((root/'cpu_qualification.json').read_text())
    if (sha(root/'cpu_qualification.json') != study['cpu_qualification_sha256']
            or cpu['inference_source_sha256'] != study['inference_source_sha256']
            or cpu['decision'] != 'CPU_FEASIBLE_FOR_SEPARATE_AB_REVIEW'
            or cpu['control_prompt_token_retrieval_matches'] != 610
            or cpu['changed_questions'] != 47 or cpu['changed_businesses'] != 6
            or [c['question_id'] for c in cpu['cases']] != ids):
        raise ValueError('Grain study CPU qualification differs')
    for arm in ('control','treatment'):
        expected={c['question_id']:dict(sha256=c[arm+'_prompt_sha256'],tokens=c[arm+'_tokens'],
                    token_sha256=c[arm+'_token_sha256']) for c in cpu['cases']}
        if study['initial_prompts'][arm] != expected:
            raise ValueError('Grain study prompt/token hashes differ')
    if study['gates'] != json.loads((root/'protocol.json').read_text())['gpu']:
        raise ValueError('Grain study gates differ from preregistration')
    return study


def admit_feature(root, study, cells):
    cpu = json.loads((root/'cpu_qualification.json').read_text())
    for case in cpu['cases']:
        qid = case['question_id']
        control, treatment = (cells[a]['traces'][qid] for a in ('control','treatment'))
        if ('grain_evidence_v1' in (control.get('task_contract') or {})
                or (treatment.get('task_contract') or {}).get('grain_evidence_v1') != case['grain_metadata']
                or control['retrieval_evidence'] != treatment['retrieval_evidence']
                or control['retrieval_evidence']['graph_sha256'] != cpu['businesses'][case['business_id']]['graph_sha256']):
            raise ValueError('Native grain evidence differs from qualified CPU selection')


def stage(cpu_dir, output, protocol, *, approved=False):
    cpu_dir, output, protocol = Path(cpu_dir), Path(output), Path(protocol)
    cpu = json.loads((cpu_dir/'qualification.json').read_text())
    if cpu['inference_source_sha256'] != inference_source_fingerprint() or not all(c['runtime_hook_matches'] for c in cpu['cases']):
        raise ValueError('Fresh runtime-hook CPU qualification is required')
    for path,digest in cpu['code_sha256'].items():
        if sha(Path(path)) != digest:
            raise ValueError('Qualified code changed')
    for path,digest in cpu['input_sha256'].items():
        if sha(Path(path)) != digest:
            raise ValueError('Qualified input changed')
    output.mkdir(parents=True,exist_ok=False)
    previous = ROOT/'outputs/p6_20261115/frozen_payload'
    old = json.loads((previous/'study.json').read_text())
    files = {p.relative_to(previous).as_posix():p for p in (previous/'dataset/train').rglob('*') if p.is_file()}
    from scripts.p5_controller_study import SCRIPT_FILES
    files.update({p.relative_to(ROOT).as_posix():p for p in (ROOT/'src/datamate').rglob('*.py')})
    for name in [*SCRIPT_FILES,'p6_experiment.py','p5_grain_experiment.py']:
        files['scripts/'+name] = ROOT/'scripts'/name
    files['cpu_qualification.json'] = cpu_dir/'qualification.json'
    prompts = output/'cpu_prompts.json'
    atomic_json(prompts,cpu['cases']);files['cpu_prompts.json']=prompts
    files['protocol.json']=protocol
    files['execution_amendment.json']=ROOT/'outputs/p6_20261115/execution_amendment.json'
    common = dict(experiment='p5_grain_evidence',mode='semantic_sql_repair_guarded_values_v2_time_of_day',
        model='Qwen/Qwen3-14B',revision=old['revision'],backend='vllm',max_tokens=640,context_tokens=32768,
        thinking=False,repair=True,temperature=0.,seed=0,semantic_views_enabled=False,semantic_views_scope='order_lines',
        question_ids=[q['id'] for q in old['questions']],selection='Frozen exposed screen610; only bounded grain-input feature changes',
        inference_source_sha256=inference_source_fingerprint(),grain_gate_status='qualified' if approved else 'awaiting_review',
        gpu_launch_approved=approved)
    configs = {a:dict(common,name='p5_grain_'+a,grain_evidence_enabled=(a=='treatment')) for a in ('control','treatment')}
    study=dict(schema='p5_grain_pair_v1',configs=configs,
        initial_prompts={a:{c['question_id']:dict(sha256=c[a+'_prompt_sha256'],tokens=c[a+'_tokens'],token_sha256=c[a+'_token_sha256'])
                           for c in cpu['cases']} for a in configs},gates=json.loads(protocol.read_text())['gpu'],
        **{k:old[k] for k in ('questions','model_asset_sha256','model_weight_sha256')},pins=dict(RUNTIME_PACKAGES),
        python='3.13.11',revision=old['revision'],inference_source_sha256=inference_source_fingerprint(),
        cpu_qualification_sha256=sha(cpu_dir/'qualification.json'))
    path=output/'study.json';atomic_json(path,study);files['study.json']=path
    if any('answers' in name or name.endswith('.safetensors') or p.is_symlink() for name,p in files.items()):
        raise ValueError('Labels/weights/symlinks must not enter grain transport')
    bundle=output/'payload.tar.gz';pack_owned(files,bundle)
    from scripts.collect_research_evidence import verify_and_extract
    from scripts.p6_experiment import validate
    with tempfile.TemporaryDirectory() as temporary:
        extracted=Path(temporary)/'input'
        verify_and_extract(bundle.read_bytes(),sha(bundle),extracted,max_uncompressed_bytes=96*1024*1024)
        # validate does no inference; uses exactly the staged scripts/data inventory.
        before={k:os.environ.get(k) for k in ENV}
        try:
            os.environ.update(ENV)
            if approved:validate(extracted)
        finally:
            for k,v in before.items():
                if v is None:os.environ.pop(k,None)
                else:os.environ[k]=v
    return dict(bundle=str(bundle),sha256=sha(bundle),bytes=bundle.stat().st_size,files=len(files),gpu_approved=approved)


if __name__ == '__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--cpu',type=Path,required=True)
    parser.add_argument('--out',type=Path,required=True)
    parser.add_argument('--protocol',type=Path,required=True)
    parser.add_argument('--approve',action='store_true')
    args=parser.parse_args()
    print(json.dumps(stage(args.cpu,args.out,args.protocol,approved=args.approve),indent=2))

"""Freeze deployment, stage label-free inputs, and fit only after checking fresh traces."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import shutil
import sys

ROOT = Path(__file__).resolve().parents[1]
if __package__ in (None, ''):
    sys.path[:0] = [str(ROOT), str(ROOT/'src')]

from datamate.deployment import CONTROLLER, LINE_GRAIN_CONTROLLER, RUNTIME_CUDA, RUNTIME_PACKAGES, SCHEMA, inference_hash, load_manifest, sha
from datamate.provenance import inference_source_fingerprint
from datamate.splits import BUSINESS_TO_INDUSTRY, get_experiment_split
from scripts.stage_docker_models import _parameter_count


def freeze(model_directory, manifest_path, *, tensor_parallel_size=2, controller=CONTROLLER):
    """The draft deliberately has no calibrator and cannot run normal submission prediction."""
    model_directory, manifest_path = Path(model_directory).resolve(), Path(manifest_path).resolve()
    if controller not in (CONTROLLER, LINE_GRAIN_CONTROLLER):
        raise ValueError('Unsupported final controller')
    if manifest_path.exists():
        raise FileExistsError('Preserve the frozen manifest; use a fresh path')
    if not model_directory.is_relative_to(manifest_path.parent):
        raise ValueError('The model must be inside the manifest directory')
    files = sorted(p for p in model_directory.iterdir() if p.is_file() and p.name != '.gitattributes')
    parameters = _parameter_count(model_directory)
    m = dict(schema=SCHEMA, inference=dict(controller=controller, backend='vllm', max_tokens=640,
        context_tokens=32768, thinking=False, seed=0, temperature=0., repair=True,
        semantic_views_enabled=False, semantic_views_scope='order_lines', sandbox_workers=4,
        tensor_parallel_size=tensor_parallel_size, gpu_memory_utilization=.88,
        dtype='bfloat16', enable_prefix_caching=True),
        model=dict(path=model_directory.relative_to(manifest_path.parent).as_posix(),
            id='Qwen/Qwen3-14B', revision='40c069824f4251a91eefaf281ebe4c544efd3e18',
            parameters=parameters, files={p.name:sha(p) for p in files}), example_bank=None,
        runtime=dict(python='3.13.11', cuda=RUNTIME_CUDA, packages=dict(RUNTIME_PACKAGES), env={
            'VLLM_BATCH_INVARIANT':'1', 'VLLM_USE_FLASHINFER_SAMPLER':'0', 'PYTHONHASHSEED':'0',
            'HF_HUB_OFFLINE':'1', 'TRANSFORMERS_OFFLINE':'1'}),
        inference_source_sha256=inference_source_fingerprint(), calibration=None)
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    with manifest_path.open('x') as stream:
        json.dump(m, stream, indent=2); stream.write('\n')
    load_manifest(manifest_path, calibrated=False, verify_assets=True)
    return dict(manifest=str(manifest_path), inference_manifest_sha256=inference_hash(m),
                status='DRAFT_REQUIRES_PROFILE_PARITY_AND_FRESH_CALIBRATION', parameters=parameters)


def reserved_questions(train):
    businesses = set(get_experiment_split().calibration_businesses)
    questions = [json.loads(line) for line in (train/'questions.jsonl').read_text().splitlines() if line.strip()]
    selected = [q for q in questions if q['business_id'] in businesses]
    if ({q['business_id'] for q in selected} != businesses or
            len({q['id'] for q in questions}) != len(questions)):
        raise ValueError('Incomplete reserved businesses or duplicate question IDs')
    return selected


def stage_calibration(train, destination, manifest_path, protocol_path=None):
    """Copy only registered raw inputs, without compiling them or reading any answers."""
    train, destination = Path(train), Path(destination)
    m = load_manifest(manifest_path, calibrated=False, verify_assets=True)
    selected = reserved_questions(train)
    businesses = {q['business_id'] for q in selected}
    if protocol_path is not None:
        registered = json.loads(Path(protocol_path).read_text())['calibration']
        if (set(registered['business_ids']) != businesses or len(selected) != len(registered['question_ids'])
                or {q['id'] for q in selected} != set(registered['question_ids'])):
            raise ValueError('Calibration registration differs')
    destination.mkdir(parents=True, exist_ok=False)
    for name in ('rulebook.md', 'calendar.csv'):
        shutil.copy2(train/name, destination/name)
    (destination/'questions.jsonl').write_text(''.join(json.dumps(q,ensure_ascii=False)+'\n' for q in selected))
    for business in sorted(businesses):
        source = train/'data'/business
        if any(p.is_symlink() for p in source.rglob('*')):
            raise ValueError('Raw cohort must not contain symlinks')
        shutil.copytree(source, destination/'data'/business)
    files = {p.relative_to(destination).as_posix():sha(p) for p in sorted(destination.rglob('*')) if p.is_file()}
    receipt = dict(schema='p8_calibration_inputs_v1', inference_manifest_sha256=inference_hash(m),
        inference_source_sha256=m['inference_source_sha256'], protocol_sha256=sha(protocol_path) if protocol_path else None,
        questions=selected, business_ids=sorted(businesses), input_sha256=files, labels_read=0,
        status='STAGED_NOT_AUTHORIZED_UNTIL_FINAL_PROFILE_PARITY')
    with (destination.parent/(destination.name+'_receipt.json')).open('x') as stream:
        json.dump(receipt, stream, indent=2)
    return {k:v for k,v in receipt.items() if k not in ('questions','input_sha256')}


def fit_calibration(train, manifest_path, receipt_path, run):
    """Check identity and completeness before decoding any reserved answers."""
    from datamate.calibration.single_path import fit_reserved
    from scripts.analyze_p4_screen610 import selected_gold

    manifest = load_manifest(manifest_path, calibrated=False, verify_assets=True)
    target = manifest_path.with_name('calibrated.json')
    weights = manifest_path.with_name('calibrator.json')
    if target.exists() or weights.exists() or manifest['calibration'] is not None:
        raise FileExistsError('Use a fresh draft without previous calibration assets')
    receipt = json.loads(receipt_path.read_text())
    runtime = json.loads((run/'inference_runtime.json').read_text())
    digest = inference_hash(manifest)
    questions = reserved_questions(train)
    ids = {q['id'] for q in questions}
    if (receipt['schema'] != 'p8_calibration_inputs_v1' or receipt['questions'] != questions
            or receipt['labels_read'] != 0 or runtime['labels_read'] != 0
            or runtime['completed'] is not True or runtime['collect_traces'] is not True
            or runtime['questions'] != len(ids) or set(runtime['trace_sha256']) != ids
            or runtime['input_sha256'] != receipt['input_sha256']
            or runtime['settings'] != manifest['inference']
            or runtime['python'] != manifest['runtime']['python']
            or {k:v.split('+')[0] for k,v in runtime['packages'].items()} != manifest['runtime']['packages']
            or runtime['submission_sha256'] != sha(run/'submission.jsonl')
            or any(r['inference_manifest_sha256'] != digest or
                   r['inference_source_sha256'] != manifest['inference_source_sha256']
                   for r in (receipt, runtime))):
        raise ValueError('Reserved cohort, runtime or deployment mismatch')
    records = [json.loads(line) for line in (run/'submission.jsonl').read_text().splitlines()]
    if len(records) != len(ids):
        raise ValueError('Incomplete calibration predictions')
    traces = []
    for q, record in zip(questions, records):
        qid = q['id']
        log = run/'logs'/(qid+'.json')
        if log.parent != run/'logs' or log.is_symlink() or sha(log) != runtime['trace_sha256'][qid]:
            raise ValueError('Invalid calibration log')
        trace = json.loads(log.read_text())
        if (trace['question_id'] != qid or record['id'] != qid or trace['final_record'] != record
                or any(trace[k] != q[k] for k in ('business_id', 'as_of_date', 'question'))
                or 'calibration_v1' in (trace.get('task_contract') or {})):
            raise ValueError('Mismatched or already calibrated trace')
        traces.append(trace)
    gold = selected_gold(train/'answers.jsonl', ids)
    calibrator, report = fit_reserved(traces, gold, BUSINESS_TO_INDUSTRY,
        get_experiment_split().calibration_businesses, dict(inference_manifest_sha256=digest,
        inference_source_sha256=manifest['inference_source_sha256'], receipt_sha256=sha(receipt_path),
        runtime_sha256=sha(run/'inference_runtime.json')))
    calibrator.save(weights)
    manifest['calibration'] = dict(path=weights.name, sha256=sha(weights))
    with target.open('x') as stream:
        json.dump(manifest, stream, indent=2)
    load_manifest(target)
    return dict(manifest=str(target), **report)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    subs = parser.add_subparsers(dest='command', required=True)
    freeze_parser = subs.add_parser('freeze')
    freeze_parser.add_argument('--model-directory',type=Path,required=True)
    freeze_parser.add_argument('--manifest',type=Path,required=True)
    freeze_parser.add_argument('--tensor-parallel-size',type=int,choices=(1,2),default=2)
    freeze_parser.add_argument('--controller',choices=(CONTROLLER,LINE_GRAIN_CONTROLLER),default=CONTROLLER)
    stage_parser = subs.add_parser('stage-calibration')
    stage_parser.add_argument('--train',type=Path,required=True)
    stage_parser.add_argument('--destination',type=Path,required=True)
    stage_parser.add_argument('--manifest',type=Path,required=True)
    stage_parser.add_argument('--protocol',type=Path)
    fit_parser = subs.add_parser('fit-calibration')
    for name in ('train', 'manifest', 'receipt', 'run'):
        fit_parser.add_argument('--'+name, type=Path, required=True)
    args=parser.parse_args()
    if args.command=='freeze':
        result=freeze(args.model_directory,args.manifest,tensor_parallel_size=args.tensor_parallel_size,
                      controller=args.controller)
    elif args.command == "fit-calibration":
        result=fit_calibration(args.train, args.manifest, args.receipt, args.run)
    else:
        result=stage_calibration(args.train,args.destination,args.manifest,args.protocol)
    print(json.dumps(result,indent=2))


if __name__=='__main__':
    main()

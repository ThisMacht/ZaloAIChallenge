"""Frozen six-arm process runner for the twelve-cell P5 study; never reads labels."""

from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import platform
import re
import shutil
import subprocess
import sys
import tempfile
import time

if __package__ in (None, ''):
    sys.path[:0] = [str(Path(__file__).resolve().parents[1]), str(Path(__file__).resolve().parents[1]/'src')]

from datamate.provenance import inference_source_fingerprint
from datamate.splits import get_experiment_split
from scripts.collect_research_evidence import verify_and_extract
from scripts.p5_native_pilot import CACHE_KEYS, ENV, PINS, TELEMETRY_ENV, gpu_snapshot, inspect_weights, token_sha
from scripts.research_benchmark import atomic_json, run, validate_config

ROOT = Path(__file__).resolve().parents[1]
MODE = 'semantic_sql_repair_guarded_values_v2_time_of_day'
MODEL = 'Qwen/Qwen3-14B'
REVISION = '40c069824f4251a91eefaf281ebe4c544efd3e18'
PILOT_RESULT_SHA256 = 'aa6bf50f442ad5c24a8f1ca802b7e2906a141d80795d217d169f68989130c13a'
SCHEDULE = [('g', 0, 0.0, False), ('s1_0', 0, .3, False), ('s3_0', 0, .3, True),
            ('s1_1009', 1009, .3, False), ('s3_1009', 1009, .3, True), ('g_repeat', 0, 0.0, False)]
SCRIPT_FILES = ['p5_controller_study.py', 'analyze_p5_controller.py', 'research_benchmark.py',
                'p5_native_pilot.py', 'collect_research_evidence.py', 'analyze_p4_screen610.py',
                'compare_research_runs.py', 'eval_report.py', 'audit_p5_prompts.py',
                'audit_p5_execution.py', 'p5_option_b.py']


def require(condition, message):
    if not condition:
        raise ValueError(message)


def sha(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def encoded(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(',', ':'))


def source_hashes(repo=ROOT):
    paths = list((repo/'src/datamate').rglob('*.py')) + [repo/'scripts'/name for name in SCRIPT_FILES]
    return {p.relative_to(repo).as_posix(): sha(p) for p in sorted(paths)}


def registered_questions():
    membership = json.loads((ROOT/'docs/research/screen_600.json').read_text())
    receipt = json.loads((ROOT/'outputs/p5_sampling_handoff/handoff.json').read_text())
    by_id = {q['id']: q for q in membership['questions']}
    require(set(receipt['question_ids']) == set(by_id), 'Historical screen membership differs')
    return [by_id[i] for i in receipt['question_ids']]


def configs(study):
    return {name: dict(experiment='p5_controller', name='p5_' + name, mode=MODE + ('_k3' if triple else ''),
        seed=seed, temperature=temperature, model=MODEL, revision=REVISION, backend='vllm',
        max_tokens=640, context_tokens=32768, thinking=False, repair=True, semantic_views_enabled=False,
        semantic_views_scope='order_lines', question_ids=[q['id'] for q in study['questions']],
        selection='Frozen exposed screen610; twelve-cell staged P5 study; no inference labels',
        inference_source_sha256=study['inference_source_sha256'],
        p5_gate_status='qualified' if study['gpu_launch_approved'] else 'awaiting_independent_review',
        gpu_launch_approved=study['gpu_launch_approved']) for name, seed, temperature, triple in SCHEDULE}


def validate_study(study, *, gpu=False):
    require(study['schema'] in ('p5_controller_study_v1', 'p5_controller_study_b_v1') and study['schedule'] == [s[0] for s in SCHEDULE],
            'Study schema/schedule differs')
    if study['schema'] == 'p5_controller_study_b_v1':
        from scripts.p5_option_b import validate_policy
        validate_policy(study)
    else:
        require('option_b_policy' not in study, 'Option B requires its own explicit study schema')
    questions = study['questions']
    ids = [q['id'] for q in questions]
    require(len(ids) == len(set(ids)) == 610 and all(re.fullmatch(r'q_[a-f0-9]+', i) for i in ids),
            'Study must contain exactly the frozen 610 unique development IDs')
    require({q['business_id'] for q in questions} == set(get_experiment_split().development_businesses),
            'Study contains an unauthorized business cohort')
    registered = registered_questions()
    require(ids == [q['id'] for q in registered]
            and [q['business_id'] for q in questions] == [q['business_id'] for q in registered],
            'Only the registered exposed screen610 in its original order is authorized')
    require(study['inference_source_sha256'] == inference_source_fingerprint()
            and study['source_sha256'] == source_hashes(), 'Frozen study source changed')
    require(study['gates'] == dict(noise_floor=.023, ci_lower=-.01, category_min_n=10,
        category_max_drop=.05, minimum_touched_questions=10, minimum_touched_businesses=3,
        runtime_review_slowdown=.20, bootstrap_draws=5000, bootstrap_seed=20261103),
        'Preregistered gates differ')
    require(type(study['gpu_launch_approved']) is bool, 'GPU approval must be an explicit boolean')
    require(study['pins'] == PINS and study['python'] == '3.13.11'
            and study['bounds'] == dict(processes=2, cells=12, sequences=29200, native_calls=832, decode_tokens=18688000),
            'Pinned runtime or twelve-cell budget changed')
    require(set(study['initial_prompts']) == set(ids), 'Incomplete initial prompt qualification')
    if gpu:
        require(study['gpu_launch_approved'], 'GPU launch remains blocked pending independent study review')


def verify_inputs(study, split):
    allowed = {q['business_id'] for q in study['questions']}
    actual = {}
    for business in sorted(allowed):
        directory = split/'data'/business
        require(directory.is_dir() and not directory.is_symlink(), 'Missing/unsafe business input')
        for path in directory.rglob('*'):
            require(not path.is_symlink(), 'Input symlinks are unsupported')
            if path.is_file(): actual[path.relative_to(split).as_posix()] = sha(path)
    for name in ('calendar.csv', 'rulebook.md'):
        require(not (split/name).is_symlink(), 'Input symlinks are unsupported')
        actual[name] = sha(split/name)
    require(actual == study['input_sha256'], 'Business data/rulebook/calendar inventory or bytes changed')
    wanted = {q['id'] for q in study['questions']}
    questions = [q for q in map(json.loads, (split/'questions.jsonl').read_text().splitlines()) if q['id'] in wanted]
    require(questions == study['questions'], 'Question membership/order/content changed')


def prepare(output, repo=ROOT):
    """Freeze inputs from the verified historical raw bundle, not a new cohort selection."""
    receipt_path = repo/'outputs/p5_sampling_handoff/handoff.json'
    receipt = json.loads(receipt_path.read_text())
    audit_path = repo/'outputs/p5_controller_cpu/prompts_final/audit.json'
    audit = json.loads(audit_path.read_text())
    require(audit['verdict'] == 'PASS' and audit['inference_source_sha256'] == inference_source_fingerprint(),
            'A matching real-tokenizer CPU prompt audit is required')
    require(all(sha(repo/p) == h for p, h in audit['sha256_by_path'].items()), 'Prompt audit evidence changed')
    require(all(importlib.metadata.version(k) == PINS[k] for k in ('transformers', 'tokenizers', 'Jinja2')),
            'Prepare with the pinned CPU tokenizer environment')
    from transformers import AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained(repo/'outputs/p5_cpu_audit/tokenizer', local_files_only=True)
    prompts_path = repo/'outputs/p5_controller_cpu/prompts_final/rendered_prompts.jsonl'
    prompts = [json.loads(line) for line in prompts_path.read_text().splitlines()]
    qualified = {r['question_id']: dict(sha256=r['prompt_sha256'], tokens=r['tokens'],
                 token_sha256=token_sha(tokenizer.encode(r['prompt'], add_special_tokens=False))) for r in prompts}
    with tempfile.TemporaryDirectory() as temporary:
        source = Path(temporary)/'frozen'
        manifest = verify_and_extract((repo/receipt['bundle']).read_bytes(), receipt['sha256'], source,
                                      max_uncompressed_bytes=96*1024*1024)
        split = source/'dataset/train'
        require(not (split/'answers.jsonl').exists(), 'Inference inputs must not contain labels')
        questions = [json.loads(line) for line in (split/'questions.jsonl').read_text().splitlines()]
        require([q['id'] for q in questions] == receipt['question_ids'], 'Frozen input order differs')
        inputs = {name.removeprefix('dataset/train/'): info['sha256'] for name, info in manifest['files'].items()
                  if name.startswith('dataset/train/') and name != 'dataset/train/questions.jsonl'}
    membership = json.loads((repo/'docs/research/screen_600.json').read_text())
    require({q['id'] for q in questions} == {q['id'] for q in membership['questions']}, 'Not the frozen screen610')
    pilot_path = repo/'outputs/p5_weight_checksum_fix_20261113/collected/input_config.json'
    pilot = json.loads(pilot_path.read_text())
    runtime_path = repo/'outputs/p5_weight_checksum_fix_20261113/collected/p1/runtime.json'
    runtime = json.loads(runtime_path.read_text())
    pilot_archive = repo/'outputs/p5_weight_checksum_fix_20261113/received_result.tar.gz'
    with tempfile.TemporaryDirectory() as temporary:
        pilot_root = Path(temporary)/'pilot'
        verify_and_extract(pilot_archive.read_bytes(), PILOT_RESULT_SHA256, pilot_root,
                           max_uncompressed_bytes=96*1024*1024)
        require((pilot_root/'input_config.json').read_bytes() == pilot_path.read_bytes()
                and (pilot_root/'p1/runtime.json').read_bytes() == runtime_path.read_bytes(),
                'Pinned weight/asset provenance differs from the admitted pilot archive')
    study = dict(schema='p5_controller_study_v1', gpu_launch_approved=False,
        schedule=[s[0] for s in SCHEDULE], questions=questions, input_sha256=inputs,
        inference_source_sha256=inference_source_fingerprint(), source_sha256=source_hashes(repo),
        initial_prompts=qualified, model_weight_sha256=pilot['model_weight_sha256'],
        model_asset_sha256=runtime['model_other_assets'], pins=PINS, python='3.13.11',
        gates=dict(noise_floor=.023, ci_lower=-.01, category_min_n=10, category_max_drop=.05,
                   minimum_touched_questions=10, minimum_touched_businesses=3,
                   runtime_review_slowdown=.20, bootstrap_draws=5000, bootstrap_seed=20261103),
        bounds=dict(processes=2, cells=12, sequences=29200, native_calls=832, decode_tokens=18688000),
        exposure='All 610 questions are inspected development data; no independent validation claim.',
        prerequisites={str(p.relative_to(repo)): sha(p) for p in (receipt_path, audit_path, pilot_path, runtime_path,
                     pilot_archive, repo/'docs/research/screen_600.json')},
        frozen_bundle_sha256=receipt['sha256'], cpu_protocol_commit='cd8ddc6',
        coupling_policy='Raw token/text/prompt identity for every stage; typed presented-record equality, '
                        'ordered lists and columns, table rows as a multiset; errors/codes must also match.',
        p2_policy='Separate process; P1 pass plus an explicit independently reviewed continuation receipt. '
                  'No automatic P2 launch, no repeated attempts to find matching outputs.')
    validate_study(study)
    output.mkdir(parents=True, exist_ok=False)
    atomic_json(output/'study.json', study)
    for name, config in configs(study).items(): atomic_json(output/(name+'.json'), config)
    return study


def coupling_for_study(study, left, right, ids):
    from scripts.analyze_p5_controller import compare_coupling
    strict = compare_coupling(left, right, ids)
    if study['schema'] == 'p5_controller_study_b_v1':
        from scripts.audit_p5_execution import generation_coupling
        diagnostic = generation_coupling(left, right, ids)
        return dict(pass_=diagnostic['generation_identity_pass'], original_strict=strict, diagnostic=diagnostic)
    return strict


def run_arms(study, split, output, backend, process):
    from scripts.analyze_p5_controller import admit_cell, compare_coupling
    summaries = {}
    admitted = {}; checks = {}
    n = len(study['questions'])
    businesses = Counter(q['business_id'] for q in study['questions'])
    cap = sum(min(16, count) for count in businesses.values())
    for name, config in configs(study).items():
        summaries[name] = run(config, split, output/'cells'/name, backend=backend, emit_artifacts=False)
        factor = 3 if name.startswith('s3') else 1
        require(summaries[name]['generated_sequences'] <= factor*(2*n+cap)
                and summaries[name]['backend_generation_calls'] <= (7 if factor == 3 else 3)*len(businesses),
                'Arm cost exceeded the preregistered bound; stop before another arm')
        admitted[name] = admit_cell(output/'cells'/name, config, study)
        left = 'g' if name == 'g_repeat' else name.replace('s3_', 's1_') if name.startswith('s3_') else None
        if left:
            check = coupling_for_study(study, admitted[left]['signatures'], admitted[name]['signatures'], admitted[left]['records'])
            checks[name.removeprefix('s3_')] = check
            if study['schema'] == 'p5_controller_study_b_v1': atomic_json(output/'generation_checks.json', checks)
            require(check['pass_'], 'Coupling failed; stop before another GPU arm')
        atomic_json(output/'progress.json', dict(process=process, state='running', completed=list(summaries)))
    return summaries


def check_continuation(study_path, p1, analysis, approval):
    require(p1 is not None and analysis is not None and approval is not None,
            'P2 requires P1 results, its analysis and an explicit review receipt')
    report, receipt = (json.loads(p.read_text()) for p in (analysis, approval))
    require(report['decision'] == 'P1_PASS_REVIEW_REQUIRED' and report['study_sha256'] == sha(study_path)
            and report['process_manifest_sha256'] == {'1': sha(p1/'manifest.json')}, 'P1 did not qualify continuation')
    require(receipt.get('approved') is True and isinstance(receipt.get('reviewer'), str) and receipt['reviewer'].strip()
            and receipt['study_sha256'] == sha(study_path) and receipt['p1_analysis_sha256'] == sha(analysis)
            and receipt['p1_manifest_sha256'] == sha(p1/'manifest.json'), 'Continuation receipt differs/not approved')
    from scripts.analyze_p5_controller import admit_process
    result = admit_process(p1, json.loads(study_path.read_text()), sha(study_path))
    require(result['runtime']['process'] == 1, 'Continuation requires admitted P1 evidence')


def run_process(study_path, split, output, process, *, p1=None, analysis=None, approval=None):
    process_started = time.perf_counter()
    study = json.loads(study_path.read_text())
    validate_study(study, gpu=True)
    verify_inputs(study, split)
    if process == 2: check_continuation(study_path, p1, analysis, approval)
    require(process in (1, 2), 'Only processes 1 and 2 are registered')
    require(all(os.environ.get(k) == v for k, v in ENV.items())
            and os.environ.get('PYTHONHASHSEED') == '0' and not os.environ.get('PYTHONPATH')
            and not os.environ.get('PYTHONHOME'), 'Use the isolated offline pinned environment')
    caches = {k: Path(os.environ[k]).resolve() for k in CACHE_KEYS}
    require(len(set(caches.values())) == 3 and all(not p.exists() for p in caches.values()),
            'Three distinct fresh compile-cache roots are required')
    actual = {k: importlib.metadata.version(k) for k in study['pins']}
    require(platform.python_version() == study['python'] and
            all(actual[k].split('+')[0] == v for k, v in study['pins'].items()), 'Pinned Python/packages changed')
    for config in configs(study).values(): validate_config(config, split=split)
    from huggingface_hub import snapshot_download
    import torch
    require(torch.version.cuda == '13.0', 'CUDA wheel changed')
    snapshot = Path(snapshot_download(MODEL, revision=REVISION, local_files_only=True))
    require(snapshot.name == REVISION, 'Model snapshot revision differs')
    require({n: sha(snapshot/n) for n in study['model_asset_sha256']} == study['model_asset_sha256'],
            'Pinned tokenizer/model assets changed')
    weights = inspect_weights(snapshot, study['model_weight_sha256'])
    require(weights['parameters'] == 14768307200 <= 15_000_000_000, 'Model parameter count changed')
    active = subprocess.check_output(['nvidia-smi', '--query-compute-apps=pid', '--format=csv,noheader'], text=True).strip()
    require(not active, 'Another GPU process is active; do not duplicate jobs')
    output.mkdir(parents=True, exist_ok=False)
    for p in caches.values(): p.mkdir(parents=True, exist_ok=False)
    shutil.copyfile(study_path, output/'study.json')
    if process == 2:
        (output/'continuation').mkdir()
        shutil.copyfile(analysis, output/'continuation/analysis.json')
        shutil.copyfile(approval, output/'continuation/approval.json')
    started = time.perf_counter()
    runtime = dict(process=process, pid=os.getpid(), python=platform.python_version(), gpu=gpu_snapshot(),
        cuda=torch.version.cuda, packages={d.metadata['Name']: d.version for d in importlib.metadata.distributions()},
        parameters=weights['parameters'], weights=weights, model_assets=study['model_asset_sha256'],
        fresh_cache_roots={k: str(v) for k, v in caches.items()},
        env={k: os.environ.get(k) for k in (*ENV, *CACHE_KEYS, *TELEMETRY_ENV)},
        study_sha256=sha(study_path), labels_read=0,
        preflight_seconds=started-process_started,
        continuation=None if process == 1 else dict(analysis_sha256=sha(analysis), approval_sha256=sha(approval),
                                                   p1_manifest_sha256=sha(p1/'manifest.json')))
    atomic_json(output/'runtime.json', runtime)
    atomic_json(output/'progress.json', dict(state='loading_engine', process=process, labels_read=0))
    from datamate.agent.vllm_backend import VLLMChatBackend
    backend = VLLMChatBackend(str(snapshot), revision=REVISION, seed=0, enable_thinking=False,
                             max_model_len=32768, gpu_memory_utilization=.88)
    try:
        engine = backend.llm.llm_engine.vllm_config
        require(engine.model_config.seed == 0, 'Engine seed changed')
        runtime.update(engine_config_repr=repr(engine), load_seconds=time.perf_counter()-started)
        atomic_json(output/'runtime.json', runtime)
        backend.verified_parameter_count = weights['parameters']
        summaries = run_arms(study, split, output, backend, process)
    except BaseException as exc:
        atomic_json(output/'progress.json', dict(state='failed', error=repr(exc), process=process))
        raise
    finally:
        backend.close()
    if study['schema'] == 'p5_controller_study_b_v1':
        from scripts.p5_option_b import qualify_execution
        atomic_json(output/'progress.json', dict(state='cpu_execution_audit', process=process, labels_read=0))
        qualify_execution(output, study)
    atomic_json(output/'cache_inventory.json', {k: sorted(str(p.relative_to(root)) for p in root.rglob('*') if p.is_file())
                                              for k, root in caches.items()})
    atomic_json(output/'summary.json', dict(process=process, study_sha256=sha(study_path), labels_read=0,
        elapsed_seconds=time.perf_counter()-process_started, states='six_arms_complete_pending_seal',
        arm_names=list(summaries), native_calls=sum(s['backend_generation_calls'] for s in summaries.values()),
        sequences=sum(s['generated_sequences'] for s in summaries.values())))
    atomic_json(output/'progress.json', dict(state='complete_pending_seal', process=process, labels_read=0))


def seal_process(root, log):
    """Call after the worker exits so the captured compile log is complete."""
    require(json.loads((root/'progress.json').read_text())['state'] == 'complete_pending_seal',
            'Cannot seal an incomplete process')
    require(not (root/'manifest.json').exists(), 'Process evidence is immutable once sealed')
    require(log.is_file() and log.stat().st_size > 0, 'Capture the full worker stdout/stderr log before sealing')
    if log.resolve() != (root/'process.log').resolve(): shutil.copyfile(log, root/'process.log')
    names = ['study.json', 'runtime.json', 'summary.json', 'progress.json', 'cache_inventory.json', 'process.log']
    names += [f'cells/{name}/evidence.tar.gz' for name, *_ in SCHEDULE]
    if json.loads((root/'study.json').read_text())['schema'] == 'p5_controller_study_b_v1':
        from scripts.p5_option_b import EXTRA_FILES
        names += list(EXTRA_FILES)
    if json.loads((root/'runtime.json').read_text())['process'] == 2:
        names += ['continuation/analysis.json', 'continuation/approval.json']
    atomic_json(root/'manifest.json', dict(files={name: dict(bytes=(root/name).stat().st_size, sha256=sha(root/name))
                                                for name in names}))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest='action', required=True)
    prepare_parser = sub.add_parser('prepare'); prepare_parser.add_argument('--out', type=Path, required=True)
    worker = sub.add_parser('run')
    for name in ('study', 'split', 'out'): worker.add_argument('--'+name, type=Path, required=True)
    worker.add_argument('--process', type=int, choices=(1, 2), required=True)
    for name in ('p1', 'analysis', 'approval'): worker.add_argument('--'+name, type=Path)
    seal = sub.add_parser('seal')
    seal.add_argument('--root', type=Path, required=True); seal.add_argument('--log', type=Path, required=True)
    args = parser.parse_args()
    if args.action == 'prepare': prepare(args.out)
    elif args.action == 'seal': seal_process(args.root, args.log)
    else: run_process(args.study, args.split, args.out, args.process,
                      p1=args.p1, analysis=args.analysis, approval=args.approval)


if __name__ == '__main__':
    main()

"""Stage only the approved label-free native pilot, never a full610 controller run."""

from __future__ import annotations

import argparse
import gzip
import hashlib
import inspect
import importlib.metadata
import io
import json
from pathlib import Path
import subprocess
import tarfile

from datamate.provenance import inference_source_fingerprint
from scripts.collect_research_evidence import verify_and_extract
from scripts.p5_native_pilot import PINS, WAVES, token_sha

LAUNCH = r'''
import argparse, os, subprocess, sys, tempfile, time

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--check-only', action='store_true')
    parser.add_argument('--destination', type=Path)
    args = parser.parse_args()
    bundle = Path(__file__).resolve().with_name(BUNDLE_NAME)
    with tempfile.TemporaryDirectory() as temp:
        root = Path(temp) / 'input'
        manifest = verify_and_extract(bundle.read_bytes(), EXPECTED_SHA, root)
        sys.path[:0] = [str(root / 'src'), str(root)]
        from scripts.p5_native_pilot import ENV, CACHE_KEYS, read_inputs
        config, rows = read_inputs(root)
        print('VERIFIED', len(manifest['files']) + 1, 'files;', len(rows), 'prompts; no labels', flush=True)
        if args.check_only:
            return
        if args.destination is None:
            parser.error('--destination is required for a real run')
        gpu = subprocess.check_output(['nvidia-smi', '--query-compute-apps=pid,process_name', '--format=csv,noheader'], text=True).strip()
        if gpu:
            raise RuntimeError('Existing GPU process; do not duplicate jobs: ' + gpu)
        destination = args.destination.resolve()
        destination.mkdir(parents=True, exist_ok=False)
        result_root = destination / 'evidence'
        result_root.mkdir()
        for name in ('config.json', 'protocol.json', 'protocol_r1.json', 'handoff.json', 'manifest.json', 'probe_inputs.jsonl'):
            (result_root / ('input_' + name)).write_bytes((root / name).read_bytes())
        env = os.environ.copy()
        env.pop('PYTHONPATH', None)
        env.pop('PYTHONHOME', None)
        env.update(ENV)
        # Explicit path insertion avoids Molab's kernel PYTHONPATH injection.
        entry = 'import sys; sys.path[:0]=sys.argv[1:3]; from scripts.p5_native_pilot import run; from pathlib import Path; run(Path(sys.argv[2]), Path(sys.argv[3]))'
        for number in (1, 2):
            process_root = destination / ('cache_p' + str(number))
            for key in CACHE_KEYS:
                env[key] = str(process_root / key.lower())
            output = result_root / ('p' + str(number))
            with (result_root / ('process_' + str(number) + '.log')).open('w') as log:
                start = time.monotonic()
                process = subprocess.Popen([sys.executable, '-u', '-c', entry, str(root / 'src'), str(root), str(output)],
                                           env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1)
                try:
                    for line in process.stdout:
                        log.write(line); log.flush(); print(line, end='', flush=True)
                    code = process.wait()
                except BaseException:
                    process.terminate()
                    process.wait(timeout=30)
                    raise
                if code:
                    raise RuntimeError(f'Pilot P{number} exited {code}; partial evidence retained at {destination}')
            (result_root / ('process_' + str(number) + '_wall.json')).write_text(json.dumps({'seconds': time.monotonic() - start}))
            # Process exit includes engine teardown. No second live engine may overlap.
            active = subprocess.check_output(['nvidia-smi', '--query-compute-apps=pid,process_name', '--format=csv,noheader'], text=True).strip()
            if active:
                raise RuntimeError('GPU worker remains after process exit; preserve evidence and investigate: ' + active)
        a, b = [json.loads((result_root / name / 'summary.json').read_text()) for name in ('p1', 'p2')]
        ra, rb = [json.loads((result_root / name / 'runtime.json').read_text()) for name in ('p1', 'p2')]
        hardware = lambda r: [','.join(line.split(',')[:4]) for line in r['gpu'].splitlines()]
        same_runtime = (hardware(ra) == hardware(rb) and ra['packages'] == rb['packages']
                        and ra['weights'] == rb['weights'] and ra['model_other_assets'] == rb['model_other_assets']
                        and ra['tokenizer_sha256'] == rb['tokenizer_sha256'])
        wa, wb = [json.loads((result_root / name / 'wave_0.json').read_text()) for name in ('p1', 'p2')]
        null = [x['question_id'] for x, y in zip(wa, wb) if x['candidates'][0]['token_ids'] != y['candidates'][0]['token_ids']]
        diverse = any(s['distinct_triples'][seed] for s in (a, b) for seed in ('0', '1009'))
        state = 'BLOCKED' if not same_runtime or not all(s['coupling_pass'] for s in (a, b)) else ('PASS_PENDING_LOG_REVIEW' if diverse else 'NO_GO_NO_DIVERSITY')
        report = dict(status=state, same_hardware_packages_weights=same_runtime,
                      cross_process_greedy_token_changes=null, processes=[a, b],
                      native_calls=sum(s['native_calls'] for s in (a, b)),
                      generated_sequences=sum(s['generated_sequences'] for s in (a, b)),
                      generated_tokens=sum(s['generated_tokens'] for s in (a, b)),
                      labels_read=0, programs_executed=0, full610_approved=False,
                      log_review='Inspect actual compilation/cache reuse before final qualification; no PA measured')
        (result_root / 'pilot_result.json').write_text(json.dumps(report, indent=2))
        files = {p.relative_to(result_root).as_posix(): {'bytes': p.stat().st_size, 'sha256': hashlib.sha256(p.read_bytes()).hexdigest()}
                 for p in sorted(result_root.rglob('*')) if p.is_file()}
        (result_root / 'manifest.json').write_text(json.dumps({'files': files}, indent=2))
        temporary = destination / 'result.partial'
        with tarfile.open(temporary, 'w:gz') as archive:
            for name in [*files, 'manifest.json']:
                archive.add(result_root / name, arcname=name, recursive=False)
        target = destination / 'p5_native_pilot_results.tar.gz'
        temporary.replace(target)
        digest = hashlib.sha256(target.read_bytes()).hexdigest()
        print('PILOT_STATUS', state, flush=True)
        print('RESULT_FILE', target, flush=True)
        print('RESULT_SHA256', digest, flush=True)

if __name__ == '__main__':
    main()
'''


def release_weight_checksums(model, revision):
    from huggingface_hub import HfApi
    info = HfApi().model_info(model, revision=revision, files_metadata=True)
    if info.sha != revision:
        raise ValueError('Model metadata revision differs')
    weights = {}
    for file in info.siblings:
        if file.rfilename.endswith('.safetensors'):
            digest = getattr(file.lfs, 'sha256', None)
            if not isinstance(digest, str) or len(digest) != 64 or any(c not in '0123456789abcdef' for c in digest):
                raise ValueError('Missing release LFS content checksum: ' + file.rfilename)
            weights[file.rfilename] = digest
    if not weights:
        raise ValueError('No model weight checksums in pinned release metadata')
    return weights


def stage(repo, output, tokenizer):
    from transformers import AutoTokenizer
    from scripts.audit_p5_prompts import verify_tokenizer
    if any(importlib.metadata.version(name) != PINS[name] for name in ('transformers', 'tokenizers', 'Jinja2')):
        raise ValueError('Use the audited CPU tokenizer versions')
    source = inference_source_fingerprint(repo / 'src/datamate')
    protocol_path = repo / 'outputs/p5_k3_pilot/protocol.json'
    protocol = json.loads(protocol_path.read_text())
    if source != protocol['inference_source_sha256']:
        raise ValueError('Use the frozen P3 inference source')
    hashes = verify_tokenizer(tokenizer, protocol['revision'])
    actual_tokenizer = AutoTokenizer.from_pretrained(tokenizer, local_files_only=True)
    inputs = (repo / protocol['pilot']['inputs']).read_bytes()
    if hashlib.sha256(inputs).hexdigest() != protocol['pilot']['inputs_sha256']:
        raise ValueError('Frozen probe inputs changed')
    rows = [json.loads(line) for line in inputs.splitlines()]
    config = dict(model=protocol['model'], revision=protocol['revision'], backend='vllm',
        context_tokens=32768, max_tokens=640, thinking=False, semantic_views_enabled=False,
        temperature=0.0, inference_source_sha256=source, pins=PINS, waves=WAVES,
        tokenizer_sha256=hashes, model_weight_sha256=release_weight_checksums(protocol['model'], protocol['revision']),
        prompt_token_sha256={r['question_id']:
            token_sha(actual_tokenizer.encode(r['prompt'], add_special_tokens=False)) for r in rows})
    if any(len(actual_tokenizer.encode(r['prompt'], add_special_tokens=False)) != r['tokens'] for r in rows):
        raise ValueError('Audited prompt token counts changed')
    execution_protocol = dict(protocol, status='NATIVE_PILOT_STAGED', runnable=True)
    protocol_bytes = (json.dumps(execution_protocol, ensure_ascii=False, indent=2) + '\n').encode()
    files = {'probe_inputs.jsonl': inputs, 'protocol_r1.json': protocol_path.read_bytes(), 'protocol.json': protocol_bytes,
             'config.json': (json.dumps(config, indent=2) + '\n').encode()}
    for path in sorted((repo / 'src/datamate').rglob('*.py')):
        files[path.relative_to(repo).as_posix()] = path.read_bytes()
    for name in ('research_benchmark.py', 'p5_native_pilot.py'):
        files['scripts/' + name] = (repo / 'scripts' / name).read_bytes()
    handoff = dict(purpose='p5_native_generation_only_pilot32', labels_included=False,
        full610_approved=False, source_commit=subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=repo, text=True).strip(),
        inference_source_sha256=source, protocol_r1_sha256=hashlib.sha256(protocol_path.read_bytes()).hexdigest(),
        protocol_sha256=hashlib.sha256(protocol_bytes).hexdigest(),
        generator_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        probe_sha256=hashlib.sha256(files['scripts/p5_native_pilot.py']).hexdigest(),
        cpu_tokenizer_versions={'transformers': '5.14.1', 'tokenizers': '0.22.2', 'Jinja2': '3.1.6'},
        model_staging='Pinned snapshot must already exist in the HF cache; inference is offline')
    files['handoff.json'] = json.dumps(handoff, indent=2).encode()
    files['manifest.json'] = json.dumps({'files': {name: dict(bytes=len(raw), sha256=hashlib.sha256(raw).hexdigest())
                                                 for name, raw in sorted(files.items())}}, indent=2).encode()
    buffer = io.BytesIO()
    with tarfile.open(fileobj=buffer, mode='w') as archive:
        for name, raw in sorted(files.items()):
            member = tarfile.TarInfo(name); member.size = len(raw)
            archive.addfile(member, io.BytesIO(raw))
    raw = gzip.compress(buffer.getvalue(), mtime=0)
    digest = hashlib.sha256(raw).hexdigest()
    output.mkdir(parents=True, exist_ok=False)
    bundle = output / ('p5_native_pilot32_' + digest[:12] + '.tar.gz')
    bundle.write_bytes(raw)
    launcher = output / (bundle.name.removesuffix('.tar.gz') + '_launch.py')
    launcher.write_text('from pathlib import Path, PurePosixPath\nimport hashlib, io, json, tarfile\n'
        + f'EXPECTED_SHA = {digest!r}\nBUNDLE_NAME = {bundle.name!r}\n'
        + inspect.getsource(verify_and_extract) + LAUNCH)
    receipt = dict(**handoff, bundle=str(bundle), sha256=digest, bytes=len(raw),
                   launcher=str(launcher), launcher_sha256=hashlib.sha256(launcher.read_bytes()).hexdigest())
    (output / 'handoff.json').write_text(json.dumps(receipt, indent=2) + '\n')
    return receipt


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--tokenizer-dir', type=Path, default=Path('outputs/p5_cpu_audit/tokenizer'))
    args = parser.parse_args()
    print(json.dumps(stage(Path.cwd(), args.out, args.tokenizer_dir), indent=2))

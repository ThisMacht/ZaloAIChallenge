"""Package the frozen P5 process runner; staging never grants GPU approval."""

from __future__ import annotations

import argparse
import gzip
import hashlib
import inspect
import io
import json
from pathlib import Path
import tarfile

from scripts.collect_research_evidence import verify_and_extract
from scripts.p5_controller_study import ROOT, configs, sha, validate_study, verify_inputs


LAUNCH = r'''
import argparse, os, shutil, signal, subprocess, sys, tempfile

def stop(signum, frame):
    raise KeyboardInterrupt('Controller launcher interrupted')

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--check-only', action='store_true')
    parser.add_argument('--destination', type=Path)
    parser.add_argument('--result', type=Path)
    parser.add_argument('--process', type=int, choices=(1, 2), default=1)
    for name in ('p1', 'analysis', 'approval'):
        parser.add_argument('--' + name, type=Path)
    args = parser.parse_args()
    bundle = Path(__file__).resolve().with_name(BUNDLE_NAME)
    with tempfile.TemporaryDirectory(prefix='p5_controller_input_') as temporary:
        root = Path(temporary) / 'input'
        manifest = verify_and_extract(bundle.read_bytes(), EXPECTED_SHA, root,
                                      max_uncompressed_bytes=96*1024*1024)
        sys.path[:0] = [str(root/'src'), str(root)]
        from scripts.p5_controller_study import validate_study, verify_inputs, ENV, CACHE_KEYS, sha, seal_process
        study = json.loads((root/'study.json').read_text())
        validate_study(study)
        verify_inputs(study, root/'dataset/train')
        print('VERIFIED', len(manifest['files'])+1, 'files;', len(study['questions']), 'questions; GPU_APPROVED', study['gpu_launch_approved'], flush=True)
        if args.check_only:
            return
        validate_study(study, gpu=True)
        if args.destination is None or args.result is None:
            parser.error('--destination and --result are required')
        if args.result.exists():
            raise FileExistsError('Preserve the earlier result; choose a new path')
        args.destination.mkdir(parents=True, exist_ok=False)
        result_root = args.destination/'evidence'
        log_path = args.destination/'worker.log'
        env = os.environ.copy()
        env.pop('PYTHONPATH', None); env.pop('PYTHONHOME', None)
        env.update(ENV); env['PYTHONHASHSEED']='0'
        for key in CACHE_KEYS:
            env[key]=str(args.destination/'cache'/key.lower())
        command = [sys.executable, '-I', '-u', str(root/'scripts/p5_controller_study.py'), 'run',
                   '--study', str(root/'study.json'), '--split', str(root/'dataset/train'),
                   '--process', str(args.process), '--out', str(result_root)]
        for name in ('p1','analysis','approval'):
            value = getattr(args, name)
            if value is not None: command.extend(['--'+name, str(value.resolve())])
        signal.signal(signal.SIGTERM, stop)
        # Inherit the launcher's process group so the notebook can kill all descendants.
        with log_path.open('w') as log:
            process = subprocess.Popen(command, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1)
            try:
                for line in process.stdout:
                    log.write(line); log.flush(); print(line, end='', flush=True)
                status = process.wait()
            except BaseException:
                process.terminate()
                try: process.wait(timeout=15)
                except subprocess.TimeoutExpired:
                    process.kill(); process.wait()
                raise
        if status:
            print('UNQUALIFIED_FAILURE_EVIDENCE', result_root, log_path, flush=True)
            raise RuntimeError('Worker failed; preserve its directory and log, do not rerun blindly')
        seal_process(result_root, log_path)
        from scripts.analyze_p5_controller import admit_process
        admit_process(result_root, study, sha(root/'study.json'))
        owned = json.loads((result_root/'manifest.json').read_text())['files']
        args.result.parent.mkdir(parents=True, exist_ok=True)
        partial = args.result.with_suffix('.partial')
        with tarfile.open(partial, 'w:gz') as archive:
            for name in [*owned, 'manifest.json']:
                archive.add(result_root/name, arcname=name, recursive=False)
        partial.replace(args.result)
        digest = sha(args.result)
        args.result.with_name(args.result.name+'.sha256').write_text(digest+'  '+args.result.name+'\n')
        print('RESULT_FILE', args.result, flush=True)
        print('RESULT_SHA256', digest, flush=True)

if __name__ == '__main__':
    main()
'''


def stage(study_path, output, repo=ROOT):
    study = json.loads(study_path.read_text())
    validate_study(study)
    verify_inputs(study, repo/'dataset/train')
    files = {name: (repo/name).read_bytes() for name in study['source_sha256']}
    files.update({'dataset/train/'+name: (repo/'dataset/train'/name).read_bytes() for name in study['input_sha256']})
    files['dataset/train/questions.jsonl'] = ''.join(json.dumps(q, ensure_ascii=False)+'\n' for q in study['questions']).encode()
    for name in ('docs/research/screen_600.json', 'outputs/p5_sampling_handoff/handoff.json'):
        files[name] = (repo/name).read_bytes()
    files['study.json'] = study_path.read_bytes()
    for name, config in configs(study).items(): files['configs/'+name+'.json'] = json.dumps(config, indent=2).encode()
    if any('answers' in name or name.endswith('.safetensors') for name in files):
        raise ValueError('Labels/weights must not enter the study transport')
    files['manifest.json'] = json.dumps(dict(files={name: dict(bytes=len(raw), sha256=hashlib.sha256(raw).hexdigest())
                                                   for name, raw in sorted(files.items())}), indent=2).encode()
    if sum(map(len, files.values())) > 96*1024*1024: raise ValueError('Study transport exceeds its verified bound')
    buffer = io.BytesIO()
    with tarfile.open(fileobj=buffer, mode='w') as archive:
        for name, raw in sorted(files.items()):
            member = tarfile.TarInfo(name); member.size=len(raw); archive.addfile(member, io.BytesIO(raw))
    packed = gzip.compress(buffer.getvalue(), mtime=0)
    digest = hashlib.sha256(packed).hexdigest()
    output.mkdir(parents=True, exist_ok=False)
    bundle = output/f'p5_controller_{digest[:12]}.tar.gz'; bundle.write_bytes(packed)
    launcher = output/f'p5_controller_{digest[:12]}_launch.py'
    prefix = ('from pathlib import Path, PurePosixPath\nimport hashlib, io, json, tarfile\n'
              + f'BUNDLE_NAME={bundle.name!r}\nEXPECTED_SHA={digest!r}\n'
              + inspect.getsource(verify_and_extract)+'\n')
    body = LAUNCH
    if study.get('schema') == 'p5_controller_study_b_v1':
        body = body.replace('from scripts.analyze_p5_controller import admit_process',
                            'from scripts.p5_option_b import admit_process')
    launcher.write_text(prefix+body)
    handoff = dict(bundle=str(bundle), sha256=digest, bytes=bundle.stat().st_size, launcher=str(launcher),
        launcher_sha256=sha(launcher), study_sha256=sha(study_path), gpu_launch_approved=study['gpu_launch_approved'],
        generator_sha256=sha(Path(__file__)), files=len(files), labels_included=False, weights_included=False,
        purpose='Reviewable transport; check-only does not install packages, load a model or run inference')
    (output/'handoff.json').write_text(json.dumps(handoff, indent=2)+'\n')
    return handoff


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--study', type=Path, required=True); parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(stage(args.study, args.out), indent=2))

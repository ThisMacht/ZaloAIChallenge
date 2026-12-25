"""Freeze P5 greedy repeat or the k1 sampling A/B on raw, exposed screen610."""

from __future__ import annotations

import argparse
import gzip
import hashlib
import inspect
import io
import json
from pathlib import Path
import subprocess
import tarfile

from datamate.provenance import inference_source_fingerprint
from datamate.splits import get_experiment_split
from scripts.collect_research_evidence import verify_and_extract
from scripts.research_benchmark import validate_config
from scripts.stage_p4_smoke import _LAUNCH


def stage(repo: Path, output: Path, *, sampled: bool = False) -> dict:
    membership = repo / 'docs/research/screen_600.json'
    ids = [q['id'] for q in json.loads(membership.read_text())['questions']]
    if len(ids) != 610 or len(set(ids)) != 610:
        raise ValueError('P5 repeat requires the frozen exposed screen610 membership')
    wanted = set(ids)
    questions = [q for q in map(json.loads, (repo / 'dataset/train/questions.jsonl').read_text().splitlines()) if q['id'] in wanted]
    businesses = sorted({q['business_id'] for q in questions})
    if (len(questions) != 610 or {q['id'] for q in questions} != wanted
            or set(businesses) != set(get_experiment_split().development_businesses)):
        raise ValueError('P5 repeat is restricted to the 16 development businesses')
    ids = [q['id'] for q in questions]
    experiment = 'p5_sampling' if sampled else 'p5_greedy_repeat'
    stem = 'p5_sampling610' if sampled else 'p5_repeat610'
    common = dict(experiment=experiment, mode='semantic_sql_repair_guarded_values_v2_time_of_day',
        model='Qwen/Qwen3-14B', revision='40c069824f4251a91eefaf281ebe4c544efd3e18', backend='vllm',
        max_tokens=640, context_tokens=32768, thinking=False, repair=True, batch_size=4,
        semantic_views_enabled=False, semantic_views_scope='order_lines', question_ids=ids,
        selection=('P5 k1 temperature 0 vs 0.3, all model calls; exposed screen610, raw only; no new labels'
                   if sampled else 'P5 first step: repeat greedy k1 on exposed screen610; raw inputs only; no new labels'))
    configs = ['experiments/' + experiment + '_' + arm + '.json' for arm in ('control', 'treatment')]
    files = {}
    arms = []
    for name, arm in zip(configs, ('control', 'treatment')):
        config = dict(common, name=experiment + '_' + arm)
        if sampled:
            config['temperature'] = 0.3 if arm == 'treatment' else 0.0
        validate_config(config)
        arms.append(config)
        files[name] = json.dumps(config, ensure_ascii=False, indent=2).encode()
    files['dataset/train/questions.jsonl'] = ('\n'.join(json.dumps(q, ensure_ascii=False) for q in questions) + '\n').encode()
    files['docs/research/screen_600.json'] = membership.read_bytes()
    for name in ('rulebook.md', 'calendar.csv'):
        files['dataset/train/' + name] = (repo / 'dataset/train' / name).read_bytes()
    for business in businesses:
        directory = repo / 'dataset/train/data' / business
        if directory.is_symlink() or not directory.is_dir():
            raise ValueError('Missing raw business directory or unsupported symlink')
        for path in sorted(directory.rglob('*')):
            if path.is_symlink():
                raise ValueError('Raw data symlinks are unsupported')
            if path.is_file():
                if path.suffix.lower() not in {'.xlsx', '.csv', '.sqlite', '.sqlite3', '.db', '.md'}:
                    raise ValueError('Unexpected raw input: ' + path.name)
                files[path.relative_to(repo).as_posix()] = path.read_bytes()
    for path in sorted((repo / 'src/datamate').rglob('*.py')):
        if path.is_symlink():
            raise ValueError('Source symlinks are unsupported')
        files[path.relative_to(repo).as_posix()] = path.read_bytes()
    files['scripts/research_benchmark.py'] = (repo / 'scripts/research_benchmark.py').read_bytes()
    handoff = dict(purpose='p5_k1_sampling_effect' if sampled else 'p5_greedy_reproducibility_only', cohort=stem, configs=configs,
        businesses=businesses, question_ids=ids, inference_source_sha256=inference_source_fingerprint(repo / 'src/datamate'),
        reference_runtime_packages=dict(torch='2.11.0', transformers='5.14.1', vllm='0.26.0', duckdb='1.5.4'),
        source_commit=subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=repo, text=True).strip(),
        input_kind='raw', sampling=dict(n=1, temperature=0.0, seed=0, top_p=1.0),
        generator_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
    if sampled:
        handoff['sampling'] = {arm: dict(n=1, temperature=c['temperature'], seed=0, top_p=1.0,
                                        stages='all_model_calls') for arm, c in zip(('control', 'treatment'), arms)}
        handoff['reference_runtime_packages'].update(pandas='3.1.1', pyarrow='26.0.1',
                                                    openpyxl='3.1.5', **{'python-calamine': '0.9.1'})
    files['handoff.json'] = json.dumps(handoff, indent=2).encode()
    files['manifest.json'] = json.dumps({'files': {name: dict(bytes=len(raw), sha256=hashlib.sha256(raw).hexdigest())
        for name, raw in sorted(files.items())}}, indent=2).encode()
    limit = 96 * 1024 * 1024
    if sum(map(len, files.values())) > limit:
        raise ValueError('Raw P5 package exceeds the verified input limit')
    buffer = io.BytesIO()
    with tarfile.open(fileobj=buffer, mode='w') as archive:
        for name, raw in sorted(files.items()):
            member = tarfile.TarInfo(name); member.size = len(raw)
            archive.addfile(member, io.BytesIO(raw))
    raw = gzip.compress(buffer.getvalue(), mtime=0)
    digest = hashlib.sha256(raw).hexdigest()
    output.mkdir(parents=True, exist_ok=True)
    bundle = output / (stem + '_' + digest[:12] + '.tar.gz')
    launcher = bundle.with_name(bundle.name.removesuffix('.tar.gz') + '_launch.py')
    if bundle.exists() or launcher.exists() or (output / 'handoff.json').exists():
        raise FileExistsError('Immutable P5 handoff already exists; reuse it')
    bundle.write_bytes(raw)
    launcher.write_text('from pathlib import Path, PurePosixPath\nimport hashlib, io, json, tarfile\n' +
        f'EXPECTED_SHA = {digest!r}\nBUNDLE_NAME = {bundle.name!r}\nINPUT_MAX_BYTES = {limit}\nRUN_STEM = {stem!r}\n' +
        inspect.getsource(verify_and_extract) + _LAUNCH)
    result = dict(bundle=str(bundle), bytes=len(raw), sha256=digest, launcher=str(launcher),
                  launcher_sha256=hashlib.sha256(launcher.read_bytes()).hexdigest(), **handoff)
    (output / 'handoff.json').write_text(json.dumps(result, indent=2) + '\n')
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--sampled', action='store_true', help='Stage temperature 0 vs 0.3, all generation stages')
    parser.add_argument('--out', type=Path)
    args = parser.parse_args()
    output = args.out or Path('outputs/p5_sampling_handoff' if args.sampled else 'outputs/p5_repeat_handoff')
    print(json.dumps(stage(Path.cwd(), output, sampled=args.sampled), indent=2))

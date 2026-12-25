"""Label-free CPU replay of the opt-in guard on an admitted frozen dev cohort."""
from __future__ import annotations

import argparse
from collections import Counter
from copy import deepcopy
import hashlib
import json
from pathlib import Path
import platform
import tarfile
import tempfile
import time

import duckdb

from datamate.agent.line_grain import verify_line_grain
from datamate.compiler.duckdb_compiler import compile_business
from datamate.provenance import inference_source_fingerprint
from datamate.splits import get_experiment_split
from scripts.research_benchmark import atomic_json, validate_config


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_traces(archive, questions):
    """Bind each selected trace to both the archive manifest and frozen question."""
    with tarfile.open(archive) as tar:
        manifest = json.load(tar.extractfile('manifest.json'))['files']
        traces = {}
        for question in questions:
            qid = question['id']
            name = f'traces/{qid}.json'
            raw = tar.extractfile(name).read()
            if hashlib.sha256(raw).hexdigest() != manifest[name]['sha256']:
                raise ValueError(f'Trace checksum mismatch: {qid}')
            trace = json.loads(raw)
            expected = {k: question[k] for k in ('business_id', 'as_of_date', 'question')}
            if trace['question_id'] != qid or any(trace[k] != v for k, v in expected.items()):
                raise ValueError(f'Trace/question mismatch: {qid}')
            traces[qid] = trace
    return traces


def qualify(args):
    audit = getattr(args, 'audit', 'direct')
    if audit not in ('direct', 'ratio'):
        raise ValueError('Unsupported qualification audit')
    verifier = verify_line_grain
    if audit == 'ratio':
        from scripts.order_ratio_audit import verify_order_ratio
        verifier = verify_order_ratio
    source_hash = inference_source_fingerprint()
    code_inputs = [Path(__file__), Path('src/datamate/agent/line_grain.py'),
                   Path('tests/test_line_grain.py'), Path('scripts/research_benchmark.py')]
    if audit == 'ratio':
        code_inputs += [Path('scripts/order_ratio_audit.py'), Path('tests/test_order_ratio_audit.py')]
    code_hashes = {p.as_posix(): sha(p) for p in code_inputs}
    study = json.loads(args.study.read_text())
    questions = study['questions']
    ids = [q['id'] for q in questions]
    businesses = {q['business_id'] for q in questions}
    if (len(ids) != len(set(ids)) or not ids
            or businesses - set(get_experiment_split().development_businesses)):
        raise ValueError('Require a unique, nonempty development-only cohort')
    if ids != study['configs']['control']['question_ids']:
        raise ValueError('Question order differs from frozen control')
    # No answers file is opened, parsed or copied by this script.
    traces = load_traces(args.archive, questions)
    args.output.mkdir(parents=True, exist_ok=False)
    rulebook = (args.split / 'rulebook.md').read_text()
    paths = [args.study, args.archive, args.split / 'rulebook.md', args.split / 'calendar.csv']
    paths += [p for biz in sorted(businesses) for p in sorted((args.split / 'data' / biz).rglob('*')) if p.is_file()]
    paths += [args.databases / f'{biz}.duckdb' for biz in sorted(businesses)]
    before = {str(p): sha(p) for p in paths}
    cases, schemas, compilation = [], {}, {}
    started = time.perf_counter()
    with tempfile.TemporaryDirectory(prefix='line-grain-') as temporary:
        for biz in sorted(businesses):
            compiled, _ = compile_business(args.split / 'data' / biz,
                db_path=Path(temporary) / f'{biz}.duckdb',
                calendar_csv_path=args.split / 'calendar.csv', rulebook_text=rulebook,
                semantic_views_enabled=False)
            compilation[biz] = compiled.compile_seconds
            with duckdb.connect(str(compiled.db_path), read_only=True) as fresh, \
                    duckdb.connect(str(args.databases / f'{biz}.duckdb'), read_only=True) as frozen:
                schemas[biz] = {}
                for table in compiled.tables:
                    quoted = '"' + table.table_name.replace('"', '""') + '"'
                    sql = f'DESCRIBE SELECT * FROM {quoted}'
                    if fresh.execute(sql).fetchall() != frozen.execute(sql).fetchall():
                        raise ValueError(f'Compiler schema drift: {biz}/{table.table_name}')
                    sql = f'SELECT COUNT(*) FROM {quoted}'
                    n = fresh.execute(sql).fetchone()[0]
                    if frozen.execute(sql).fetchone()[0] != n:
                        raise ValueError(f'Compiler row-count drift: {biz}/{table.table_name}')
                    schemas[biz][table.table_name] = n
                for question in (q for q in questions if q['business_id'] == biz):
                    trace = traces[question['id']]
                    original = deepcopy(trace['final_record'])
                    begin = time.perf_counter()
                    proof = verifier(compiled, question, original, trace['sql_code'], rulebook, frozen)
                    duration = (time.perf_counter() - begin) * 1000
                    reproduced = verifier(compiled, question, original, trace['sql_code'], rulebook, fresh)
                    if proof != reproduced or original != trace['final_record']:
                        raise ValueError('Non-reproducible proof or mutated original record')
                    candidate = {'id': question['id'], 'type': 'abstain'} if audit == 'direct' and proof['flagged'] else original
                    if audit == 'ratio' and proof['auto_abstain_eligible']:
                        raise ValueError('Ratio experiment must remain shadow-only')
                    cases.append(dict(question_id=question['id'], business_id=biz, proof=proof,
                        baseline_record=original, guarded_record=candidate, probe_ms=duration,
                        program_sha256=hashlib.sha256(trace['sql_code'].encode()).hexdigest()))
            print(json.dumps({'business': biz, 'completed': len(cases),
                              'flagged': sum(c['proof']['flagged'] for c in cases)}), flush=True)
    if any(sha(Path(p)) != digest for p, digest in before.items()):
        raise ValueError('Frozen input/database mutation')
    if (inference_source_fingerprint() != source_hash
            or any(sha(Path(p)) != digest for p, digest in code_hashes.items())):
        raise ValueError('Qualification code changed during replay; rerun from a frozen source')
    order = {qid: index for index, qid in enumerate(ids)}
    cases.sort(key=lambda c: order[c['question_id']])
    elapsed = sorted(c['probe_ms'] for c in cases)
    result = dict(schema='line_grain_qualification_v1', audit=audit, scoring_status='not_scored_no_labels',
        labels_read=0, model_calls=0, inference_source_sha256=source_hash,
        runtime=dict(python=platform.python_version(), duckdb=duckdb.__version__),
        question_count=len(cases), reasons=dict(Counter(c['proof']['reason'] for c in cases)),
        flagged=sum(c['proof']['flagged'] for c in cases),
        flagged_by_business=dict(Counter(c['business_id'] for c in cases if c['proof']['flagged'])),
        shadow_records_preserved=len(cases), compiled_vs_frozen_proofs_equal=len(cases),
        input_sha256=before, schema_row_counts=schemas, compile_seconds=compilation,
        elapsed_seconds=time.perf_counter() - started,
        probe_p50_ms=elapsed[len(elapsed)//2], probe_p95_ms=elapsed[int((len(elapsed)-1)*.95)],
        cases=cases)
    atomic_json(args.output / 'qualification.json', result)
    # Ready for an explicitly invoked future run; this CPU replay launches nothing.
    for arm, suffix in ([('control', ''), ('shadow', '_line_grain_shadow'), ('guarded', '_line_grain_guarded')]
                        if audit == 'direct' else []):
        config = {k: v for k, v in study['configs']['control'].items()
                  if not k.startswith(('p6_', 'example_')) and k != 'gpu_launch_approved'}
        config.update(experiment='p5_line_grain', name='p5_line_grain_' + arm,
            selection='Frozen exposed development cohort; no independent generalization claim',
            mode='semantic_sql_repair_guarded_values_v2_time_of_day' + suffix,
            semantic_views_enabled=False, inference_source_sha256=result['inference_source_sha256'])
        validate_config(config)
        atomic_json(args.output / f'{arm}.json', config)
    atomic_json(args.output / 'provenance.json', dict(
        source_sha256=result['inference_source_sha256'],
        files={p.name: sha(p) for p in args.output.glob('*.json') if p.name != 'provenance.json'},
        code_sha256=code_hashes))
    print(json.dumps({k: result[k] for k in ('question_count', 'flagged', 'reasons', 'probe_p50_ms', 'probe_p95_ms')}, ensure_ascii=False))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--study', type=Path, required=True)
    parser.add_argument('--split', type=Path, required=True)
    parser.add_argument('--archive', type=Path, required=True)
    parser.add_argument('--databases', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--audit', choices=('direct', 'ratio'), default='direct')
    qualify(parser.parse_args())


if __name__ == '__main__':
    main()

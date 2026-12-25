"""Verify/score the frozen greedy repeat; never infer an accuracy improvement."""

from __future__ import annotations

from collections import Counter
import argparse
import csv
import hashlib
import json
from pathlib import Path
import re
import sys
import tarfile
import tempfile

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / 'src')]

from scripts.analyze_p4_screen610 import bucket, execution_stats, install_evidence, selected_gold, sha
from scripts.collect_research_evidence import verify_and_extract
from scripts.compare_research_runs import paired_cluster_delta
from scripts.eval_report import load_run, score_run
from datamate.eval_pa import score_single_prediction
from datamate.provenance import inference_source_fingerprint
from datamate.splits import get_experiment_split


def encoded(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(',', ':'), allow_nan=False)


def record_difference(left, right):
    """Respect ordered lists; only table row permutations are order-insensitive."""
    if encoded(left) == encoded(right):
        return 'identical'
    if left.get('type') == right.get('type') == 'table':
        a, b = left['answer'], right['answer']
        if a['columns'] == b['columns'] and Counter(map(encoded, a['rows'])) == Counter(map(encoded, b['rows'])):
            return 'table_row_permutation'
    if left.get('type') == right.get('type') == 'list':
        if Counter(map(encoded, left['answer'])) == Counter(map(encoded, right['answer'])):
            return 'ordered_list_permutation'
    return 'value_or_type_difference'


def analyze(archive_path):
    archive_path = Path(archive_path).resolve()
    sidecar = archive_path.with_name(archive_path.name + '.sha256')
    digest = sha(archive_path)
    if sidecar.read_text().split() != [digest, archive_path.name]:
        raise ValueError('Downloaded checksum sidecar differs')
    receipt_path = ROOT / 'outputs/p5_repeat_handoff/handoff.json'
    receipt = json.loads(receipt_path.read_text())
    bundle = ROOT / receipt['bundle']
    if sha(bundle) != receipt['sha256'] or sha(ROOT / receipt['launcher']) != receipt['launcher_sha256']:
        raise ValueError('Frozen handoff changed')
    expected = {'handoff.json', 'manifest.json', 'preflight.json', 'pair.log',
                'outputs/control/evidence.tar.gz', 'outputs/treatment/evidence.tar.gz'}
    with tarfile.open(archive_path, 'r:gz') as source:
        members = source.getmembers()
        if (len(members) != len(expected) or {m.name for m in members} != expected
                or not all(m.isfile() for m in members) or sum(m.size for m in members) > 64 * 1024 * 1024):
            raise ValueError('Invalid outer evidence inventory')
        payloads = {m.name: source.extractfile(m).read() for m in members}
    with tempfile.TemporaryDirectory(prefix='p5_frozen_input_') as temporary:
        original = Path(temporary) / 'input'
        verify_and_extract(bundle.read_bytes(), receipt['sha256'], original,
                           max_uncompressed_bytes=96 * 1024 * 1024)
        for name in ('handoff.json', 'manifest.json'):
            if payloads[name] != (original / name).read_bytes():
                raise ValueError('Returned input provenance differs')
        handoff = json.loads(payloads['handoff.json'])
        source_sha = inference_source_fingerprint(original / 'src/datamate')
        if source_sha != handoff['inference_source_sha256']:
            raise ValueError('Frozen source fingerprint differs')
        configs = [json.loads((original / name).read_text()) for name in handoff['configs']]
        questions = {q['id']: q for q in map(json.loads, (original / 'dataset/train/questions.jsonl').read_text().splitlines())}
    ids = handoff['question_ids']
    wanted = set(ids)
    if len(ids) != 610 or len(wanted) != 610 or list(questions) != ids:
        raise ValueError('Frozen question membership/order differs')
    if {q['business_id'] for q in questions.values()} != set(get_experiment_split().development_businesses):
        raise ValueError('Only the registered development cohort may be scored')
    if ({k for k in configs[0] if configs[0][k] != configs[1][k]} != {'name'}
            or any(c.get('semantic_views_enabled') is not False or c.get('max_tokens') != 640
                   or c.get('experiment') != 'p5_greedy_repeat' or c['question_ids'] != ids for c in configs)):
        raise ValueError('This analyzer only admits the frozen identical greedy repeat')

    received = ROOT / 'outputs/p5_repeat_received' / digest[:12]
    for name, raw in payloads.items():
        path = received / name
        if path.exists() and path.read_bytes() != raw:
            raise ValueError('Existing evidence differs: ' + name)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(raw)
    predictions, traces, summaries, runtimes, inner = {}, {}, {}, {}, {}
    for index, arm in enumerate(('control', 'treatment')):
        raw = payloads[f'outputs/{arm}/evidence.tar.gz']
        manifest = install_evidence(raw, received / arm)
        inner[arm] = dict(bytes=len(raw), sha256=hashlib.sha256(raw).hexdigest(), covered_files=len(manifest['files']))
        if json.loads((received / arm / 'config.json').read_text()) != configs[index]:
            raise ValueError('Config differs from the frozen input')
        predictions[arm], traces[arm] = load_run(received / arm)
        lines = (received / arm / 'submission.jsonl').read_text().splitlines()
        if len(lines) != 610 or list(predictions[arm]) != ids or set(traces[arm]) != wanted:
            raise ValueError('Incomplete, duplicated or reordered records/traces')
        for qid, trace in traces[arm].items():
            if trace['question_id'] != qid or trace['final_record'] != predictions[arm][qid]:
                raise ValueError('Trace and submitted record differ')
            if any(trace[k] != questions[qid][k] for k in ('question', 'business_id', 'as_of_date')):
                raise ValueError('Question metadata differs')
        if json.loads((received / arm / 'progress.json').read_text()) != dict(state='complete', completed=610, questions=610):
            raise ValueError('Incomplete progress')
        summaries[arm] = json.loads((received / arm / 'summary.json').read_text())
        runtimes[arm] = json.loads((received / arm / 'runtime.json').read_text())
        if summaries[arm]['runtime'] != runtimes[arm] or summaries[arm]['question_ids'] != ids:
            raise ValueError('Summary identity differs')
    runtime = runtimes['control']
    if (runtime != runtimes['treatment'] or runtime['inference_source_sha256'] != source_sha
            or not runtime['shared_engine'] or runtime['vllm_batch_invariant'] != '1'
            or runtime['parameters'] > 15_000_000_000):
        raise ValueError('Runtime/source/shared-engine constraints differ')
    if any(runtime[k] != configs[0][k] for k in ('model', 'revision', 'backend')):
        raise ValueError('Runtime model differs')
    if any(runtime['packages'][k].split('+')[0] != v for k, v in handoff['reference_runtime_packages'].items()):
        raise ValueError('Pinned packages differ')
    engines = re.findall(r'\(EngineCore pid=(\d+)\).*Initializing a V1 LLM engine', payloads['pair.log'].decode())
    if len(engines) != 1:
        raise ValueError('Expected one loaded engine')

    # The cohort is admitted before any reference payload is decoded.
    gold = selected_gold(ROOT / 'dataset/train/answers.jsonl', wanted)
    rows = {a: score_run(predictions[a], traces[a], questions, gold) for a in predictions}
    scores = {a: {r['id']: r['score'] for r in rr} for a, rr in rows.items()}
    paired = paired_cluster_delta(scores['control'], scores['treatment'], {i: q['business_id'] for i, q in questions.items()})
    changes = {}
    for field in ('raw_output', 'code', 'error', 'generation', 'stdout', 'phase', 'record'):
        changes[field] = [i for i in ids if
            [[a.get(field) for a in traces['control'][i].get(role + '_attempts', [])] for role in ('sql', 'pandas', 'auditor', 'planning')] !=
            [[a.get(field) for a in traces['treatment'][i].get(role + '_attempts', [])] for role in ('sql', 'pandas', 'auditor', 'planning')]]
    execution = {a: execution_stats(ts, gold) for a, ts in traces.items()}
    for arm in traces:
        if summaries[arm]['generation_attempts'] != execution[arm]['execution_attempts'] or summaries[arm]['generated_sequences'] != execution[arm]['generated_sequences']:
            raise ValueError('Summary counters differ from traces')
        calls = summaries[arm]['backend_generation_calls']
        if not isinstance(calls, int) or not 0 < calls <= execution[arm]['generated_sequences']:
            raise ValueError('Missing or invalid instrumented backend calls')
        execution[arm]['batch_backend_call_count'] = calls
        execution[arm]['timing_limit'] = 'Trace elapsed_ms is business-batch amortized; request latency and remote compiler-only time are unavailable. Backend API calls are instrumented separately.'
    grouped = {}
    for key in ('business', 'category', 'industry', 'gold_type'):
        grouped[key] = {name: {a: bucket([r for r in rr if r[key] == name]) for a, rr in rows.items()}
                        for name in sorted({r[key] for r in rows['control']})}
    differences = []
    ledger_rows = []
    for i in ids:
        a, b = predictions['control'][i], predictions['treatment'][i]
        kind = record_difference(a, b)
        item = dict(question_id=i, business_id=questions[i]['business_id'], question=questions[i]['question'],
                    reference_type=gold[i]['type'], control_score=scores['control'][i], treatment_score=scores['treatment'][i],
                    delta_score=scores['treatment'][i] - scores['control'][i],
                    transition=f"{scores['control'][i]}->{scores['treatment'][i]}", record_difference=kind,
                    control_prediction=encoded(a), treatment_prediction=encoded(b))
        ledger_rows.append(item)
        if kind != 'identical':
            differences.append(dict(question_id=i, business_id=questions[i]['business_id'], kind=kind,
                question=questions[i]['question'], reference_type=gold[i]['type'], control=a, treatment=b,
                control_score=scores['control'][i], treatment_score=scores['treatment'][i],
                pair_matches_official_value_rules_without_aliases=score_single_prediction(a, b)[0] == 1,
                generated_code=traces['control'][i]['sql_code']))
    output = received / 'analysis'; output.mkdir(exist_ok=True)
    ledger = output / 'transitions.csv'
    with ledger.open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(ledger_rows[0]), lineterminator='\n')
        writer.writeheader(); writer.writerows(ledger_rows)
    generation_stable = not any(changes[k] for k in ('raw_output', 'code', 'generation', 'phase'))
    score_stable = all(scores['control'][i] == scores['treatment'][i] for i in ids)
    verdict = ('PASS_WITH_EXECUTION_WARNING' if differences else 'PASS') if generation_stable and score_stable else 'INVESTIGATE'
    result = dict(verdict=verdict, purpose='Greedy reproducibility negative control, not an accuracy treatment',
        outer_archive=dict(path=str(archive_path.relative_to(ROOT)), bytes=archive_path.stat().st_size, sha256=digest),
        frozen_input=dict(path=str(bundle.relative_to(ROOT)), sha256=receipt['sha256'], source_commit=handoff['source_commit']),
        inner_evidence=inner, runtime=runtime, preflight=json.loads(payloads['preflight.json']), engine_pids=engines,
        overall={a: bucket(rr) for a, rr in rows.items()}, paired=paired, by=grouped,
        generation_stable=generation_stable, score_stable=score_stable, changed_attempt_fields=changes,
        record_difference_counts=dict(Counter(r['record_difference'] for r in ledger_rows)), differing_records=differences,
        retrieval_evidence_changed_ids=[i for i in ids if traces['control'][i]['retrieval_evidence'] != traces['treatment'][i]['retrieval_evidence']],
        execution=execution, arm_elapsed_seconds={a: s['elapsed_seconds'] for a, s in summaries.items()},
        backend_generation_calls={a: s['backend_generation_calls'] for a, s in summaries.items()},
        label_scope=dict(decoded_reference_records=len(gold), outside_cohort_reference_payloads_decoded=0,
            question_ids=ids, subset_sha256=hashlib.sha256(encoded([gold[i] for i in ids]).encode()).hexdigest()),
        limitations=['One shared-engine repeat on exposed development data; not independent generalization.',
                     'Identical score vectors yield a degenerate [0,0] bootstrap CI; this does not certify cross-run determinism.',
                     'Ordered list permutations remain different answers even if both score wrong on this cohort.',
                     'Full prompt byte hashes, per-request p50/p95, worker VRAM and remote compiler-only timing are unavailable.'])
    provenance = [archive_path, sidecar, receipt_path, bundle, ROOT / receipt['launcher'], ledger, Path(__file__),
        ROOT / 'scripts/analyze_p4_screen610.py', ROOT / 'scripts/eval_report.py', ROOT / 'scripts/compare_research_runs.py',
        ROOT / 'scripts/collect_research_evidence.py', ROOT / 'src/datamate/eval_pa.py']
    provenance += [received / name for name in expected]
    provenance += [p for arm in traces for p in (received / arm).rglob('*') if p.is_file()]
    result['sha256_by_path'] = {str(p.relative_to(ROOT)): sha(p) for p in sorted(set(provenance))}
    (output / 'results.json').write_text(json.dumps(result, ensure_ascii=False, indent=2, sort_keys=True) + '\n')
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('archive', type=Path)
    r = analyze(parser.parse_args().archive)
    print(json.dumps({k: r[k] for k in ('verdict', 'overall', 'paired', 'record_difference_counts', 'backend_generation_calls')}, indent=2))

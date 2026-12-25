"""Admit sampling evidence and enforce the preregistered control checkpoint before treatment scoring."""

from __future__ import annotations

import argparse
from collections import Counter
import csv
import hashlib
import json
from pathlib import Path
import re
import subprocess
import tarfile
import tempfile

from datamate.provenance import inference_source_fingerprint
from datamate.splits import get_experiment_split
from scripts.analyze_p4_screen610 import bucket, execution_stats, install_evidence, selected_gold, sha
from scripts.analyze_p5_repeat import encoded, record_difference
from scripts.collect_research_evidence import verify_and_extract
from scripts.eval_report import compare, load_run, score_run
from scripts.research_benchmark import validate_config

ROOT = Path(__file__).resolve().parents[1]
ROLES = ('sql', 'pandas', 'auditor', 'planning')
OUTER = {'handoff.json', 'manifest.json', 'preflight.json', 'pair.log',
         'outputs/control/evidence.tar.gz', 'outputs/treatment/evidence.tar.gz'}
APPROVED_ARCHIVE = '19626f0556d1050ad29b82bd1bfb18421fd7a607b141d8434736be3f3938b451'
AMENDMENT = 'a27c0858ea4869ec311d7e2b12d7539efdb907ef'


def require(condition, message):
    if not condition:
        raise ValueError(message)


def attempts(trace):
    return [a for role in ROLES for a in trace.get(role + '_attempts', [])]


def read_outer(path):
    digest = sha(path)
    require(path.with_name(path.name + '.sha256').read_text().split() == [digest, path.name],
            'Downloaded checksum sidecar differs')
    with tarfile.open(path) as archive:
        members = archive.getmembers()
        require(len(members) == len(OUTER) and {m.name for m in members} == OUTER
                and all(m.isfile() and m.size > 0 for m in members)
                and sum(m.size for m in members) <= 64 * 1024 * 1024, 'Invalid outer inventory')
        return digest, {m.name: archive.extractfile(m).read() for m in members}


def checkpoint(current, historical, current_rows, historical_rows):
    require(current.keys() == historical.keys(), 'Historical control membership differs')
    changed = {k: [] for k in ('raw_output', 'code', 'error', 'record', 'generation_count',
                               'initial_raw_output', 'initial_code', 'initial_prompt_tokens',
                               'initial_generated_tokens', 'retrieval_evidence')}
    records = Counter()
    for qid, new in current.items():
        old = historical[qid]
        a, b = attempts(old), attempts(new)
        for field in ('raw_output', 'code', 'error', 'record'):
            if [x.get(field) for x in a] != [x.get(field) for x in b]:
                changed[field].append(qid)
        if sum('tokens_generated' in (x.get('generation') or {}) for x in a) != sum(
                'tokens_generated' in (x.get('generation') or {}) for x in b):
            changed['generation_count'].append(qid)
        x, y = old['sql_attempts'][0], new['sql_attempts'][0]
        for field in ('raw_output', 'code'):
            if x.get(field) != y.get(field):
                changed['initial_' + field].append(qid)
        for name, field in [('initial_prompt_tokens', 'prompt_tokens'), ('initial_generated_tokens', 'tokens_generated')]:
            if x['generation'][field] != y['generation'][field]:
                changed[name].append(qid)
        if old['retrieval_evidence'] != new['retrieval_evidence']:
            changed['retrieval_evidence'].append(qid)
        records[record_difference(old['final_record'], new['final_record'])] += 1
    sequences = sum('tokens_generated' in (a.get('generation') or {}) for t in current.values() for a in attempts(t))
    score = bucket(current_rows)
    passed = (sequences == 931 and (score['correct'], score['wrong'], score['abstain']) == (259, 225, 126)
              and not changed['raw_output'] and not changed['code'])
    return dict(passed=passed, expected=dict(correct=259, wrong=225, abstain=126, generated_sequences=931),
                observed=score, generated_sequences=sequences, historical_score=bucket(historical_rows),
                changed_counts={k: len(v) for k, v in changed.items()}, changed_ids=changed,
                final_record_difference_counts=dict(records))


def noise_aware_verdict(delta, legacy_verdict, *, informative=True, slowdown=0.0):
    if not informative or abs(delta) <= 0.023:
        return 'INCONCLUSIVE'
    if legacy_verdict != 'keep':
        return 'REJECT'
    return 'INCONCLUSIVE_RUNTIME_REVIEW' if slowdown > 0.20 else 'KEEP_CANDIDATE'


def paired_report(left_rows, right_rows, businesses):
    result = compare(right_rows, left_rows, businesses)
    result['transitions'] = {f'{a}->{b}': result['transitions'].get(f'{a}->{b}', 0)
                             for a in (1, -1, 0) for b in (1, -1, 0)}
    left, right = ({r['id']: r['score'] for r in rows} for rows in (left_rows, right_rows))
    changed = [i for i in sorted(left) if left[i] != right[i]]
    result['score_changed_questions'] = len(changed)
    result['score_changed_businesses'] = len({businesses[i] for i in changed})
    return result


def diversity(left, right):
    initial_raw = [i for i in sorted(left) if left[i]['sql_attempts'][0]['raw_output'] != right[i]['sql_attempts'][0]['raw_output']]
    initial_code = [i for i in sorted(left) if left[i]['sql_attempts'][0]['code'] != right[i]['sql_attempts'][0]['code']]
    kinds = {i: record_difference(left[i]['final_record'], right[i]['final_record']) for i in sorted(left)}
    return dict(initial_raw_changes=len(initial_raw), initial_code_changes=len(initial_code),
                final_record_changes=sum(k != 'identical' for k in kinds.values()),
                final_record_difference_counts=dict(Counter(kinds.values())),
                initial_code_changed_businesses=len({left[i]['business_id'] for i in initial_code}),
                initial_raw_changed_ids=initial_raw, initial_code_changed_ids=initial_code)


def evaluate_approved_pair(result, predictions, traces, questions, gold, control_rows, old_rows, old_traces, output):
    protocol = subprocess.check_output(['git', 'show', AMENDMENT + ':docs/research/P5.md'], cwd=ROOT)
    protocol_commit = subprocess.check_output(['git', 'rev-parse', AMENDMENT], cwd=ROOT, text=True).strip()
    (output / 'protocol_before_treatment.md').write_bytes(protocol)
    # The amendment is committed and snapshotted before the first treatment reference comparison.
    treatment_rows = score_run(predictions['treatment'], traces['treatment'], questions, gold)
    businesses = {i:q['business_id'] for i,q in questions.items()}
    null = paired_report(old_rows, control_rows, businesses)
    paired = paired_report(control_rows, treatment_rows, businesses)
    null_diversity = diversity(old_traces, traces['control'])
    treatment_diversity = diversity(traces['control'], traces['treatment'])
    grouped = {key: {name: {arm: bucket([r for r in rows if r[key] == name])
                           for arm,rows in [('historical_control', old_rows), ('control', control_rows), ('treatment', treatment_rows)]}
                    for name in sorted({r[key] for r in control_rows})}
               for key in ('business', 'category', 'industry', 'gold_type')}
    for values in grouped.values():
        for arms in values.values():
            arms['null_delta_pa'] = arms['control']['pa'] - arms['historical_control']['pa']
            arms['sampling_delta_pa'] = arms['treatment']['pa'] - arms['control']['pa']
    elapsed = {a:s['elapsed_seconds'] for a,s in result['summaries'].items()}
    slowdown = elapsed['treatment'] / elapsed['control'] - 1
    informative = (treatment_diversity['initial_code_changes'] >= 10
                   and treatment_diversity['initial_code_changed_businesses'] >= 3)
    result.update(verdict=noise_aware_verdict(paired['right_minus_left_pa'], paired['verdict'], informative=informative, slowdown=slowdown),
        treatment_scored=True, paired_delta_pa=paired['right_minus_left_pa'], paired=paired, null_comparison=null,
        overall=dict(control=bucket(control_rows), treatment=bucket(treatment_rows), historical_control=bucket(old_rows)),
        by=grouped, diversity=dict(null=null_diversity, treatment=treatment_diversity),
        runtime_comparison=dict(arm_elapsed_seconds=elapsed, treatment_relative_slowdown=slowdown,
            fixed_arm_order=True, speedup_validated=False),
        execution={a:execution_stats(t, gold) for a,t in traces.items()},
        protocol_amendment=dict(commit=protocol_commit, protocol_sha256=hashlib.sha256(protocol).hexdigest(),
            approved_after_control_before_treatment=True, checkpoint_overridden_as_pass=False,
            inconclusive_absolute_delta_band=0.023, old_quality_gate=paired['verdict'],
            band_is_not_a_noise_distribution_estimate=True),
        limitations=['Exposed screen610; one seed-0 shared-engine pair, not independent generalization.',
                     'Null is one between-process observation; within-engine sampling and cross-process null have different uncertainty sources.',
                     'Business CIs are conditional on generation seed 0 and do not include seed/process variance.',
                     'Noise hurdle was amended after control outcomes but before treatment scoring; it is not a preregistered pass.',
                     'Historical real-tokenizer prompt hashes, full dependency/driver/GPU UUID and cache reuse evidence are incomplete.',
                     'Warm second arm, absent request p50/p95/worker VRAM/compiler-only timing prevent deployment/runtime certification.'])
    result['label_scope'].pop('treatment_reference_comparisons')
    result['label_scope']['treatment_final_records_scored'] = len(treatment_rows)
    result['label_scope']['candidate_and_promotion_diagnostics_scope'] = 'Only the same 610 registered reference records'
    for arm in traces:
        result['execution'][arm]['batch_backend_call_count'] = result['summaries'][arm]['backend_generation_calls']
        result['execution'][arm]['timing_limit'] = 'Actual backend calls instrumented; request p50/p95, worker VRAM and compiler-only timing unavailable.'
    scores = {a:{r['id']:r['score'] for r in rows} for a,rows in [('control',control_rows),('treatment',treatment_rows)]}
    categories = {r['id']:r['category'] for r in control_rows}
    ledger = output / 'transitions.csv'
    with ledger.open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=['question_id','business_id','category','reference_type','control_score','treatment_score',
            'delta_score','transition','record_difference','initial_code_changed','control_prediction','treatment_prediction'], lineterminator='\n')
        writer.writeheader()
        for i in questions:
            a,b = scores['control'][i],scores['treatment'][i]
            writer.writerow(dict(question_id=i,business_id=businesses[i],category=categories[i],reference_type=gold[i]['type'],
                control_score=a,treatment_score=b,delta_score=b-a,transition=f'{a}->{b}',
                record_difference=record_difference(predictions['control'][i],predictions['treatment'][i]),
                initial_code_changed=i in treatment_diversity['initial_code_changed_ids'],
                control_prediction=encoded(predictions['control'][i]),treatment_prediction=encoded(predictions['treatment'][i])))
    return [ledger, output / 'protocol_before_treatment.md', ROOT / 'scripts/compare_research_runs.py']


def analyze(path, *, score_approved_pair=False):
    path = Path(path).resolve()
    digest, payload = read_outer(path)
    if score_approved_pair:
        require(digest == APPROVED_ARCHIVE, 'Scoring approval applies only to the reviewed archive')
    receipt_path = ROOT / 'outputs/p5_sampling_handoff/handoff.json'
    receipt = json.loads(receipt_path.read_text())
    bundle, launcher = ROOT / receipt['bundle'], ROOT / receipt['launcher']
    require(sha(bundle) == receipt['sha256'] and sha(launcher) == receipt['launcher_sha256'], 'Frozen handoff changed')
    with tempfile.TemporaryDirectory(prefix='p5_sampling_input_') as temporary:
        original = Path(temporary) / 'input'
        verify_and_extract(bundle.read_bytes(), receipt['sha256'], original, max_uncompressed_bytes=96 * 1024 * 1024)
        for name in ('handoff.json', 'manifest.json'):
            require(payload[name] == (original / name).read_bytes(), 'Returned input provenance differs')
        handoff = json.loads(payload['handoff.json'])
        require(inference_source_fingerprint(original / 'src/datamate') == handoff['inference_source_sha256'], 'Source differs')
        configs = [json.loads((original / name).read_text()) for name in handoff['configs']]
        question_rows = [json.loads(s) for s in (original / 'dataset/train/questions.jsonl').read_text().splitlines()]
    ids = handoff['question_ids']
    questions = {q['id']: q for q in question_rows}
    require(len(ids) == len(set(ids)) == len(question_rows) == 610 and list(questions) == ids, 'Question order/identity differs')
    require({q['business_id'] for q in questions.values()} == set(get_experiment_split().development_businesses), 'Unauthorized cohort')
    require({k for k in set(configs[0]) | set(configs[1]) if configs[0].get(k) != configs[1].get(k)} == {'name', 'temperature'}, 'Pair differs beyond temperature')
    for index, c in enumerate(configs):
        validate_config(c)
        require(c['experiment'] == 'p5_sampling' and c['temperature'] == index * 0.3 and c['question_ids'] == ids,
                'Not the registered sampling pair')
    received = ROOT / 'outputs/p5_sampling_received' / digest[:12]
    prior_checkpoint = received / 'analysis/checkpoint.json'
    if score_approved_pair:
        require(sha(prior_checkpoint) == 'c381fc6349b7ae810e80f912d846c75cb5162abf3882e9d68728e927b1a0aeb8'
                and sha(received / 'analysis/control_checkpoint.csv') == '84fcc00bef5e3a0abd6474cd05685c511a2c991d8b2bb1b28d5f672e090f3bf7',
                'Reviewed checkpoint evidence changed')
    if not score_approved_pair and prior_checkpoint.exists():
        prior = json.loads(prior_checkpoint.read_text())
        require(prior['sha256_by_path']['scripts/analyze_p5_sampling.py'] == sha(Path(__file__)),
                'Historical checkpoint is frozen; replay with its source revision e5251a1')
    for name, raw in payload.items():
        target = received / name
        require(not target.exists() or target.read_bytes() == raw, 'Existing evidence differs: ' + name)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(raw)
    predictions, traces, summaries, runtimes = {}, {}, {}, {}
    for index, arm in enumerate(('control', 'treatment')):
        install_evidence(payload[f'outputs/{arm}/evidence.tar.gz'], received / arm)
        require(json.loads((received / arm / 'config.json').read_text()) == configs[index], 'Config differs')
        predictions[arm], traces[arm] = load_run(received / arm)
        lines = (received / arm / 'submission.jsonl').read_text().splitlines()
        require(len(lines) == 610 and list(predictions[arm]) == ids and set(traces[arm]) == set(ids), 'Incomplete/duplicate traces or submissions')
        for qid, trace in traces[arm].items():
            require(trace['question_id'] == qid and trace['final_record'] == predictions[arm][qid]
                    and all(trace[k] == questions[qid][k] for k in ('question', 'business_id', 'as_of_date')), 'Trace identity differs')
        require(json.loads((received / arm / 'progress.json').read_text()) == dict(state='complete', completed=610, questions=610), 'Incomplete progress')
        runtime = runtimes[arm] = json.loads((received / arm / 'runtime.json').read_text())
        summary = summaries[arm] = json.loads((received / arm / 'summary.json').read_text())
        require(summary['runtime'] == runtime and summary['question_ids'] == ids and summary['score'] is None, 'Summary differs')
        policy = dict(n=1, temperature=index * 0.3, top_p=1.0, seed=0)
        require(runtime['sampling'] == dict(**policy, stages='all_model_calls')
                and runtime['inference_source_sha256'] == handoff['inference_source_sha256']
                and runtime['shared_engine'] is True and runtime['vllm_batch_invariant'] == '1'
                and 0 < runtime['parameters'] <= 15_000_000_000, 'Runtime constraints differ')
        require(all(runtime[k] == configs[index][k] for k in ('model', 'revision', 'backend')), 'Model identity differs')
        for name in ('torch', 'transformers', 'duckdb', 'vllm'):
            require(runtime['packages'][name].split('+')[0] == handoff['reference_runtime_packages'][name], 'Runtime pin differs')
        aa = [a for t in traces[arm].values() for a in attempts(t)]
        gg = [a['generation'] for a in aa if 'tokens_generated' in (a.get('generation') or {})]
        require(len(gg) == summary['generated_sequences'] and len(aa) == summary['generation_attempts'], 'Counter differs')
        require(type(summary['backend_generation_calls']) is int and 0 < summary['backend_generation_calls'] <= len(gg), 'Invalid call count')
        require(all(g['sampling'] == policy and g['max_new_tokens'] == 640 and re.fullmatch('[a-f0-9]{64}', g['prompt_sha256']) for g in gg), 'Attempt sampling/prompt metadata differs')
    require({k:v for k,v in runtimes['control'].items() if k != 'sampling'}
            == {k:v for k,v in runtimes['treatment'].items() if k != 'sampling'}, 'Pair runtime differs')
    preflight = json.loads(payload['preflight.json'])
    require(all(preflight['packages'][k].split('+')[0] == v for k,v in handoff['reference_runtime_packages'].items()), 'Preflight pins differ')
    engine_pids = re.findall(r'\(EngineCore pid=(\d+)\).*Initializing a V1 LLM engine', payload['pair.log'].decode())
    require(len(engine_pids) == 1, 'Expected one engine')
    prompt_changes = [i for i in ids if traces['control'][i]['sql_attempts'][0]['generation']['prompt_sha256']
                      != traces['treatment'][i]['sql_attempts'][0]['generation']['prompt_sha256']]
    retrieval_changes = [i for i in ids if traces['control'][i]['retrieval_evidence'] != traces['treatment'][i]['retrieval_evidence']]
    require(not prompt_changes and not retrieval_changes, 'Initial prompt/evidence isolation differs')

    historical_root = ROOT / 'outputs/p5_repeat_received/85bd8487d88b'
    historical_result_path = historical_root / 'analysis/results.json'
    historical_result = json.loads(historical_result_path.read_text())
    historical_manifest_path = historical_root / 'manifest.json'
    require(sha(historical_manifest_path) == historical_result['sha256_by_path'][str(historical_manifest_path.relative_to(ROOT))],
            'Historical input manifest differs')
    old_files = json.loads(historical_manifest_path.read_text())['files']
    new_files = json.loads(payload['manifest.json'])['files']
    dataset_names = [n for n in new_files if n.startswith('dataset/')]
    require(all(new_files[n] == old_files.get(n) for n in dataset_names), 'Raw inputs differ from repeat')
    changed_source = [n for n in new_files if n.startswith('src/') and new_files[n] != old_files.get(n)]
    require(changed_source == ['src/datamate/agent/vllm_backend.py'], 'Unexpected source change from repeat')
    historical_archive = historical_root / 'outputs/control/evidence.tar.gz'
    require(sha(historical_archive) == historical_result['inner_evidence']['control']['sha256'], 'Historical archive differs')
    install_evidence(historical_archive.read_bytes(), historical_root / 'control')
    require(json.loads((historical_root / 'handoff.json').read_text())['question_ids'] == ids, 'Historical membership differs')
    old_predictions, old_traces = load_run(historical_root / 'control')
    historical_runtime = json.loads((historical_root / 'control/runtime.json').read_text())
    historical_log = (historical_root / 'pair.log').read_text()
    engine_configs = [next(line[line.index('Initializing'):] for line in log.splitlines()
                           if 'Initializing a V1 LLM engine' in line)
                      for log in (historical_log, payload['pair.log'].decode())]
    # Admission is complete. Decode only the registered references and score ONLY controls.
    gold = selected_gold(ROOT / 'dataset/train/answers.jsonl', set(ids))
    require(hashlib.sha256(encoded([gold[i] for i in ids]).encode()).hexdigest()
            == historical_result['label_scope']['subset_sha256'], 'Selected references changed')
    control_rows = score_run(predictions['control'], traces['control'], questions, gold)
    old_rows = score_run(old_predictions, old_traces, questions, gold)
    old_bucket = bucket(old_rows)
    require((old_bucket['correct'], old_bucket['wrong'], old_bucket['abstain']) == (259, 225, 126),
            'Historical control no longer matches registered scores')
    check = checkpoint(traces['control'], old_traces, control_rows, old_rows)
    scores = {r['id']: r['score'] for r in control_rows}
    old_scores = {r['id']: r['score'] for r in old_rows}
    output = received / ('sampling_analysis' if score_approved_pair else 'analysis'); output.mkdir(exist_ok=True)
    ledger = output / 'control_checkpoint.csv'
    with ledger.open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=['question_id', 'business_id', 'question', 'historical_score', 'control_score',
            'initial_code_changed', 'any_program_changed', 'record_difference', 'historical_prediction', 'control_prediction'], lineterminator='\n')
        writer.writeheader()
        for i in ids:
            writer.writerow(dict(question_id=i, business_id=questions[i]['business_id'], question=questions[i]['question'], historical_score=old_scores[i],
                control_score=scores[i], initial_code_changed=i in check['changed_ids']['initial_code'],
                any_program_changed=i in check['changed_ids']['code'],
                record_difference=record_difference(old_predictions[i], predictions['control'][i]),
                historical_prediction=encoded(old_predictions[i]), control_prediction=encoded(predictions['control'][i])))
    result = dict(verdict='CONTROL_CHECKPOINT_PASS' if check['passed'] else 'BLOCKED_CONTROL_CHECKPOINT',
        treatment_scored=False, paired_delta_pa=None, control_checkpoint=check,
        outer_archive=dict(path=str(path.relative_to(ROOT)), bytes=path.stat().st_size, sha256=digest),
        frozen_input=receipt, runtime=runtimes, preflight=preflight, engine_pids=engine_pids,
        pair_initial_prompt_hash_changes=prompt_changes, pair_retrieval_changes=retrieval_changes,
        summaries={a:{k:s[k] for k in ('elapsed_seconds', 'generated_sequences', 'generation_attempts', 'backend_generation_calls')} for a,s in summaries.items()},
        generation_phases={a: dict(Counter('semantic_repair' if x.get('phase') == 'semantic_repair_v1' else 'initial_or_execution_repair'
            for t in tt.values() for x in attempts(t) if 'tokens_generated' in (x.get('generation') or {}))) for a,tt in traces.items()},
        historical_runtime=historical_runtime,
        historical_input_comparison=dict(byte_identical_dataset_files=len(dataset_names), changed_source_files=changed_source),
        logged_engine_configs_equal=engine_configs[0] == engine_configs[1],
        historical_runtime_changes_outside_source_and_sampling=[k for k in set(historical_runtime) | set(runtimes['control'])
            if k not in ('sampling', 'inference_source_sha256') and historical_runtime.get(k) != runtimes['control'].get(k)],
        historical_control_transitions=dict(Counter(f'{old_scores[i]}->{scores[i]}' for i in ids)),
        by_business={b: dict(n=sum(q['business_id'] == b for q in questions.values()),
            initial_code_changes=sum(questions[i]['business_id'] == b for i in check['changed_ids']['initial_code']))
            for b in sorted({q['business_id'] for q in questions.values()})},
        label_scope=dict(decoded_reference_records=610, outside_cohort_reference_payloads_decoded=0, treatment_reference_comparisons=0),
        limitations=['No treatment scoring, paired PA, CI or KEEP/REJECT while the control checkpoint is unresolved.',
                    'Historical control difference is diagnostic, not a treatment effect.',
                    'Identical prompt token counts do not prove identical historical prompt bytes; historical prompt hashes were not recorded.',
                    'Cross-process nondeterminism is consistent with prior probes; its numerical/environmental cause is not established here.'])
    extra_paths = (evaluate_approved_pair(result, predictions, traces, questions, gold, control_rows, old_rows, old_traces, output)
                   if score_approved_pair else [])
    if score_approved_pair:
        frozen_sources = ['analyze_p5_sampling_e5251a1.py', 'test_p5_sampling_analysis_e5251a1.py']
        checkpoint_hashes = json.loads(prior_checkpoint.read_text())['sha256_by_path']
        for frozen, original in zip(frozen_sources, ['scripts/analyze_p5_sampling.py', 'tests/test_p5_sampling_analysis.py']):
            require(sha(received / 'analysis' / frozen) == checkpoint_hashes[original], 'Frozen checkpoint source copy differs')
        result['historical_checkpoint_provenance'] = dict(source_revision='e5251a1',
            checkpoint_sha256=sha(prior_checkpoint), ledger_sha256=sha(received / 'analysis/control_checkpoint.csv'),
            frozen_source_copies=[str((received / 'analysis' / n).relative_to(ROOT)) for n in frozen_sources],
            note='Two current collector/test paths changed; resolve their old hashes at e5251a1 or through the frozen copies. The old JSON was not rewritten.')
    paths = [*extra_paths, path, path.with_name(path.name + '.sha256'), receipt_path, bundle, launcher, ledger, Path(__file__),
             historical_result_path, historical_archive, ROOT / 'scripts/analyze_p5_repeat.py',
             ROOT / 'scripts/analyze_p4_screen610.py', ROOT / 'scripts/collect_research_evidence.py',
             ROOT / 'scripts/eval_report.py', ROOT / 'src/datamate/eval_pa.py', ROOT / 'src/datamate/splits.py',
             ROOT / 'src/datamate/provenance.py', ROOT / 'scripts/research_benchmark.py',
             ROOT / 'tests/test_p5_sampling_analysis.py',
             historical_manifest_path, historical_root / 'handoff.json', historical_root / 'pair.log']
    paths += [p for p in received.rglob('*') if p.is_file() and output not in p.parents]
    paths += list((historical_root / 'control').rglob('*.json')) + [historical_root / 'control/submission.jsonl']
    result['sha256_by_path'] = {str(p.relative_to(ROOT)): sha(p) for p in sorted(set(paths))}
    filename = 'results.json' if score_approved_pair else 'checkpoint.json'
    (output / filename).write_text(json.dumps(result, ensure_ascii=False, indent=2, sort_keys=True) + '\n')
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('archive', type=Path)
    parser.add_argument('--score-approved-pair', action='store_true', help='Apply the committed post-control amendment to the reviewed archive only')
    args = parser.parse_args()
    report = analyze(args.archive, score_approved_pair=args.score_approved_pair)
    print(json.dumps({k:report[k] for k in ('verdict', 'treatment_scored', 'paired_delta_pa')}, indent=2))

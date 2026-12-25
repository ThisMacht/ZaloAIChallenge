"""Admit all raw P5 evidence before selected-label scoring; no GPU or inference."""

from __future__ import annotations

import argparse
from collections import Counter
import csv
import hashlib
import json
from pathlib import Path
import sys
import tempfile

if __package__ in (None, ''):
    sys.path[:0] = [str(Path(__file__).resolve().parents[1]), str(Path(__file__).resolve().parents[1]/'src')]

from datamate.agent.self_consistency import typed_vote_key, vote_three
from datamate.eval_pa import score_single_prediction
from datamate.splits import BUSINESS_TO_INDUSTRY
from scripts.analyze_p4_screen610 import selected_gold
from scripts.collect_research_evidence import verify_and_extract
from scripts.eval_report import categorize, compare
from scripts.p5_controller_study import ROOT, SCHEDULE, configs, coupling_for_study, encoded, require, sha, validate_study
from scripts.research_benchmark import atomic_json


def record_equal(left, right, qid):
    a, b = typed_vote_key(left, qid), typed_vote_key(right, qid)
    return a == b if a is not None and b is not None else encoded(left) == encoded(right)


def paths(trace, triple):
    if not triple: return [trace]
    candidates = trace['task_contract']['self_consistency_v1']['candidates']
    require(len(candidates) == 3, 'Three complete P3 path traces are required')
    vote_inputs = [dict(candidate_index=i, execution_ok=t['sql_error'] is None, record=t['final_record'])
                   for i, t in enumerate(candidates)]
    record, vote = vote_three(vote_inputs, trace['question_id'])
    require(encoded(record) == encoded(trace['final_record']), 'Final record violates registered typed vote')
    info = trace['task_contract']['self_consistency_v1']
    require(all(info[k] == v for k, v in vote.items()), 'Stored vote metadata differs')
    index = vote['selected_index'] if vote['selected_index'] is not None else 0
    require(all(trace[k] == candidates[index][k] for k in ('sql_attempts', 'sql_code', 'sql_record', 'sql_error')),
            'Top-level representative differs from the selected path')
    fallback = record if vote['winning_indices'] else candidates[0]['final_record']
    require(info['diagnostic_path0_fallback'] == fallback, 'Diagnostic fallback differs')
    return candidates


def admit_cell(root, config, study):
    """Bind every trace generation to exactly one raw native completion."""
    require(json.loads((root/'config.json').read_text()) == config, 'Arm config changed')
    summary = json.loads((root/'summary.json').read_text())
    runtime = json.loads((root/'runtime.json').read_text())
    require(runtime == summary['runtime'] and runtime['inference_source_sha256'] == study['inference_source_sha256']
            and runtime['shared_engine'] is True and runtime['parameters'] == 14768307200
            and runtime['model'] == config['model'] and runtime['revision'] == config['revision']
            and runtime['backend'] == 'vllm' and runtime['vllm_batch_invariant'] == '1', 'Arm runtime differs')
    for name in ('torch', 'transformers', 'duckdb', 'vllm'):
        require(runtime['packages'][name].split('+')[0] == study['pins'][name], 'Arm package pin changed')
    ids = config['question_ids']
    records = [json.loads(line) for line in (root/'submission.jsonl').read_text().splitlines()]
    require([r['id'] for r in records] == ids and summary['question_ids'] == ids, 'Submission IDs/order differ')
    require({p.name for p in (root/'traces').glob('*.json')} == {i+'.json' for i in ids}, 'Trace inventory differs')
    traces = {i: json.loads((root/'traces'/(i+'.json')).read_text()) for i in ids}
    native, counts = {}, Counter()
    for path in (root/'native_calls').glob('*.json'):
        require(path.stem.startswith('call_') and path.stem[5:].isdigit(), 'Unexpected native journal name')
        call = int(path.stem[5:]); journal = json.loads(path.read_text())
        sp = journal['sampling']
        require(journal['status'] == 'returned' and sp['n'] in (1, 3) and sp['max_tokens'] == 640
                and sp['top_p'] == 1 and sp['temperature'] == config['temperature']
                and journal['requested_sequences'] == len(journal['prompts'])*sp['n']
                and len(journal['outputs']) == len(journal['prompts']), 'Native request shape/budget changed')
        for prompt, out in zip(journal['prompts'], journal['outputs']):
            require(out['prompt'] == prompt and sorted(c['index'] for c in out['candidates']) == list(range(sp['n'])),
                    'Raw native order/indices changed')
            digest = hashlib.sha256(prompt.encode()).hexdigest()
            for child in out['candidates']:
                key = (call, digest, child['index'])
                require(key not in native and len(child['token_ids']) <= 640, 'Duplicate prompt or decode overflow')
                native[key] = (sp, out, child)
                counts['sequences'] += 1; counts['tokens'] += len(child['token_ids'])
        counts['calls'] += 1
        counts['native_wall_seconds'] += journal['elapsed_seconds']
    used, signatures, semantic_counts = set(), {}, Counter()
    triple = config['mode'].endswith('_k3')
    for question in study['questions']:
        qid = question['id']; trace = traces[qid]
        require(trace['final_record'] == records[ids.index(qid)], 'Submission and trace differ')
        candidates = paths(trace, triple)
        signatures[qid] = []
        for index, candidate in enumerate(candidates):
            require(all(candidate[k] == question[v] for k, v in [('question_id', 'id'), ('business_id', 'business_id'),
                       ('as_of_date', 'as_of_date'), ('question', 'question')]), 'Question/trace binding differs')
            stages, generated = [], 0
            for position, attempt in enumerate(candidate['sql_attempts']):
                meta = attempt.get('generation')
                stage = dict(phase=attempt.get('phase'), raw_output=attempt['raw_output'], code=attempt['code'],
                             record=attempt['record'], error=attempt['error'])
                if meta and 'tokens_generated' in meta:
                    n = 3 if triple and position == 0 else 1
                    seed = config['seed'] if position == 0 else config['seed'] + index
                    child_index = index if n == 3 else 0
                    key = (meta['native_call'], meta['prompt_sha256'], child_index)
                    require(key in native and key not in used, 'Missing or reused raw completion')
                    sp, out, child = native[key]; used.add(key)
                    expected = dict(n=n, temperature=config['temperature'], top_p=1.0, seed=seed)
                    require(meta['sampling'] == expected and all(sp[k] == v for k, v in expected.items())
                            and meta['tokens_generated'] == len(child['token_ids'])
                            and meta['prompt_tokens'] == len(out['prompt_token_ids'])
                            and attempt['raw_output'] == child['text']
                            and f'- **`question_id`**: `{qid}`' in out['prompt'], 'Native trace/seed binding differs')
                    tokens_hash = hashlib.sha256(json.dumps(out['prompt_token_ids'], separators=(',', ':')).encode()).hexdigest()
                    if position == 0:
                        qualified = study['initial_prompts'][qid]
                        require(meta['prompt_sha256'] == qualified['sha256'] and meta['prompt_tokens'] == qualified['tokens']
                                and tokens_hash == qualified['token_sha256'], 'Initial prompt/token IDs differ from CPU audit')
                    stage.update(prompt_sha256=meta['prompt_sha256'], input_tokens_sha256=tokens_hash,
                                 output_tokens_sha256=hashlib.sha256(encoded(child['token_ids']).encode()).hexdigest(),
                                 finish_reason=child['finish_reason'], stop_reason=child['stop_reason'], seed=config['seed'] + index)
                    generated += 1
                elif meta:
                    require(meta.get('skipped') is True and meta.get('reason') == 'context_budget', 'Unknown skipped generation')
                    stage['skipped'] = 'context_budget'
                    require(position != 0, 'Frozen initial prompts must fit their qualified context')
                else:
                    require(attempt.get('phase') == 'closed_day_v1', 'Unaccounted non-model execution')
                if attempt.get('phase') == 'semantic_repair_v1':
                    semantic_counts[(question['business_id'], index)] += 1
                stages.append(stage)
            require(generated <= 3 and stages, 'Per-path generation budget exceeded or missing initial stage')
            phases = Counter(s['phase'] for s in stages)
            require(stages[0]['phase'] is None and set(phases) <= {None, 'semantic_repair_v1', 'closed_day_v1'}
                    and phases[None] <= 2 and phases['semantic_repair_v1'] <= 1 and phases['closed_day_v1'] <= 1,
                    'Per-question execution/semantic repair count exceeded')
            signatures[qid].append(dict(stages=stages, record=candidate['final_record']))
    require(used == set(native) and max(semantic_counts.values(), default=0) <= 16,
            'Orphan native completions or semantic cap overflow')
    require(summary['generated_sequences'] == counts['sequences']
            and summary['generated_tokens'] == counts['tokens']
            and summary['backend_generation_calls'] == counts['calls'], 'Reported generation cost differs from raw evidence')
    n = len(ids); cap = sum(min(16, count) for count in Counter(q['business_id'] for q in study['questions']).values())
    factor = 3 if triple else 1
    require(counts['sequences'] <= factor*(2*n+cap), 'Arm sequence bound exceeded')
    return dict(traces=traces, records={r['id']: r for r in records}, signatures=signatures,
                summary=summary, counts=dict(counts))


def compare_coupling(left, right, ids):
    mismatches, record_only = [], []
    for qid in ids:
        a, b = left[qid][0], right[qid][0]
        stages_equal = len(a['stages']) == len(b['stages'])
        for x, y in zip(a['stages'], b['stages']):
            stages_equal &= ({k: v for k, v in x.items() if k != 'record'}
                             == {k: v for k, v in y.items() if k != 'record'}
                             and record_equal(x['record'], y['record'], qid))
        if not stages_equal or not record_equal(a['record'], b['record'], qid): mismatches.append(qid)
        elif encoded(a) != encoded(b): record_only.append(qid)
    return dict(pass_=not mismatches, mismatches=mismatches, typed_equal_record_variations=record_only)


def admit_process(root, study, study_sha256):
    manifest = json.loads((root/'manifest.json').read_text())['files']
    runtime = json.loads((root/'runtime.json').read_text())
    require(runtime['process'] in (1, 2), 'Unknown process index')
    expected = {'study.json', 'runtime.json', 'summary.json', 'progress.json', 'cache_inventory.json', 'process.log'}
    expected |= {f'cells/{name}/evidence.tar.gz' for name, *_ in SCHEDULE}
    if study['schema'] == 'p5_controller_study_b_v1':
        from scripts.p5_option_b import EXTRA_FILES
        expected |= set(EXTRA_FILES)
    if runtime['process'] == 2: expected |= {'continuation/analysis.json', 'continuation/approval.json'}
    require(set(manifest) == expected, 'Process manifest inventory differs')
    for name, info in manifest.items():
        path = root/name
        require(not path.is_symlink() and path.is_file() and path.stat().st_size == info['bytes'] and sha(path) == info['sha256'],
                'Sealed process evidence changed: ' + name)
    require(sha(root/'study.json') == study_sha256, 'Sealed study differs')
    runtime, summary = (json.loads((root/(name+'.json')).read_text()) for name in ('runtime', 'summary'))
    require(runtime['study_sha256'] == summary['study_sha256'] == study_sha256
            and runtime['process'] == summary['process'] and runtime['labels_read'] == summary['labels_read'] == 0
            and runtime['parameters'] == 14768307200 and runtime['env']['VLLM_BATCH_INVARIANT'] == '1'
            and runtime['env']['VLLM_USE_FLASHINFER_SAMPLER'] == '0', 'Process runtime/provenance differs')
    require(all(runtime['packages'][k].split('+')[0] == v for k, v in study['pins'].items()), 'Process pins differ')
    require(runtime['model_assets'] == study['model_asset_sha256'] and runtime['cuda'] == '13.0', 'Model assets/CUDA differ')
    require(runtime['python'] == study['python'] and summary['arm_names'] == [s[0] for s in SCHEDULE]
            and json.loads((root/'progress.json').read_text())['state'] == 'complete_pending_seal', 'Process incomplete/Python changed')
    require({k: v['sha256'] for k, v in runtime['weights']['files'].items() if k.endswith('.safetensors')}
            == study['model_weight_sha256'], 'Model weights differ')
    if runtime['process'] == 2:
        cont = runtime['continuation']; analysis_path, approval_path = (root/'continuation'/n for n in ('analysis.json', 'approval.json'))
        report, receipt = (json.loads(p.read_text()) for p in (analysis_path, approval_path))
        require(sha(analysis_path) == cont['analysis_sha256'] == receipt['p1_analysis_sha256']
                and sha(approval_path) == cont['approval_sha256'] and receipt['approved'] is True and receipt['reviewer']
                and receipt['study_sha256'] == report['study_sha256'] == study_sha256
                and report['decision'] == 'P1_PASS_REVIEW_REQUIRED'
                and report['process_manifest_sha256'] == {'1': cont['p1_manifest_sha256']}
                and receipt['p1_manifest_sha256'] == cont['p1_manifest_sha256'], 'P2 continuation provenance differs')
    cells = {}
    with tempfile.TemporaryDirectory() as temporary:
        for name, config in configs(study).items():
            dest = Path(temporary)/name; archive = root/f'cells/{name}/evidence.tar.gz'
            verify_and_extract(archive.read_bytes(), manifest[archive.relative_to(root).as_posix()]['sha256'],
                               dest, max_uncompressed_bytes=1024*1024*1024)
            cells[name] = admit_cell(dest, config, study)
    coupling = {'g_repeat': coupling_for_study(study, cells['g']['signatures'], cells['g_repeat']['signatures'], cells['g']['records'])}
    for seed in (0, 1009):
        coupling[str(seed)] = coupling_for_study(study, cells[f's1_{seed}']['signatures'], cells[f's3_{seed}']['signatures'], cells['g']['records'])
    require(all(r['pass_'] for r in coupling.values()), 'Full-controller coupling failed; scoring remains blocked')
    require(summary['native_calls'] == sum(c['counts']['calls'] for c in cells.values()) <= 416
            and summary['sequences'] == sum(c['counts']['sequences'] for c in cells.values()) <= 14600,
            'Process total cost differs/exceeds bound')
    result = dict(runtime=runtime, summary=summary, cells=cells, coupling=coupling, manifest_sha256=sha(root/'manifest.json'))
    if study['schema'] == 'p5_controller_study_b_v1':
        from scripts.p5_option_b import admit_execution
        result['execution_audit'] = admit_execution(root, study, cells, coupling)
    return result


def bucket(scores):
    counts = Counter(scores)
    return dict(n=len(scores), correct=counts[1], wrong=counts[-1], abstain=counts[0], pa=sum(scores)/len(scores))


def paired(left, right, questions):
    rows = lambda values: [dict(id=i, score=s, category=categorize(questions[i]['question'])) for i, s in values.items()]
    result = compare(rows(right), rows(left), {i: q['business_id'] for i, q in questions.items()})
    result['transitions'] = {f'{a}->{b}': result['transitions'].get(f'{a}->{b}', 0) for a in (1, -1, 0) for b in (1, -1, 0)}
    return result


def decomposition(left, right, a, b):
    parts = {name: dict(n=0, delta_score=0) for name in ('answered_to_answered', 'answered_to_abstain',
                                                      'abstain_to_answered', 'abstain_to_abstain')}
    for qid in left:
        x, y = ('abstain' if r[qid]['type'] == 'abstain' else 'answered' for r in (a, b))
        item = parts[x+'_to_'+y]; item['n'] += 1; item['delta_score'] += right[qid]-left[qid]
        if x == y == 'answered':
            key = 'unchanged_output_n' if record_equal(a[qid], b[qid], qid) else 'changed_output_n'
            item[key] = item.get(key, 0) + 1
    for item in parts.values(): item['delta_pa_contribution'] = item['delta_score']/len(left)
    return parts


def diversity(left, right, questions):
    changed = [i for i in left['records'] if encoded(left['records'][i]) != encoded(right['records'][i])]
    return dict(final_records_changed=len(changed), changed_businesses=len({questions[i]['business_id'] for i in changed}),
        typed_answers_changed=sum(not record_equal(left['records'][i], right['records'][i], i) for i in left['records']),
        initial_raw_changed=sum(left['signatures'][i][0]['stages'][0]['raw_output']
                               != right['signatures'][i][0]['stages'][0]['raw_output'] for i in left['records']))


def execution(cell):
    times = sorted(t['elapsed_ms']/1000 for t in cell['traces'].values())
    wall = cell['summary']['elapsed_seconds']
    return dict(**cell['counts'], total_arm_seconds=wall,
        amortized_question_latency_p50=times[int(.50*(len(times)-1))],
        amortized_question_latency_p95=times[int(.95*(len(times)-1))],
        non_native_wall_seconds=wall-cell['counts']['native_wall_seconds'],
        outside_solve_wall_seconds=wall-sum(times),
        timing_limit='Trace latencies are business-amortized, not request latency percentiles. Residuals include '
                     'compiler, tokenizer, execution and I/O; they do not isolate compiler time.')


def early_vote_diagnostic(cell):
    questions, sequences, tokens = 0, 0, 0
    for qid, trace in cell['traces'].items():
        candidates = paths(trace, True)
        _, vote = vote_three([dict(candidate_index=i, execution_ok=not t['sql_attempts'][0]['error'],
            record=t['sql_attempts'][0]['record']) for i, t in enumerate(candidates)], qid)
        if vote['selected_index'] is not None:
            questions += 1
            for t in candidates:
                for a in t['sql_attempts'][1:]:
                    meta = a.get('generation') or {}
                    if 'tokens_generated' in meta: sequences += 1; tokens += meta['tokens_generated']
    return dict(initial_quorum_questions=questions, gross_observed_repair_sequences=sequences,
        gross_observed_repair_tokens=tokens, diagnostic_only=True,
        limit='No runtime or PA counterfactual: business-cap reallocation, batch changes, deterministic presentation '
              'and unseen outcomes prevent exact savings claims.')


def cell_decision(quality, versus_s1, hurdle, coverage):
    delta = quality['right_minus_left_pa']
    gates = dict(exceeds_noise_hurdle=delta > hurdle,
                 cluster_ci_lower=quality['business_cluster_percentile_interval_95'][0] >= -.01,
                 no_category_regression=not quality['regressed_categories'],
                 positive_versus_s1=versus_s1['right_minus_left_pa'] > 0,
                 minimum_touched_questions_and_businesses=coverage['final_records_changed'] >= 10 and coverage['changed_businesses'] >= 3)
    decision = ('PASS' if all(gates.values()) else 'INCONCLUSIVE' if abs(delta) <= hurdle
                or not gates['minimum_touched_questions_and_businesses'] else 'REJECT')
    return decision, gates


def analyze(study_path, roots, output, *, admit_only=False, gold_path=ROOT/'dataset/train/answers.jsonl'):
    require(len(roots) in (1, 2), 'Supply P1, or ordered P1 and P2')
    require(not output.exists(), 'Analysis outputs are immutable; use a fresh directory')
    study = json.loads(study_path.read_text()); validate_study(study)
    require(study['schema'] == 'p5_controller_study_v1', 'Option B requires its sensitivity-aware analyzer; no labels opened')
    output.mkdir(parents=True)
    admitted = []
    try:
        for index, root in enumerate(roots, 1):
            result = admit_process(root, study, sha(study_path))
            require(result['runtime']['process'] == index, 'Processes must be P1 then P2')
            admitted.append(result)
        if len(admitted) == 2:
            a, b = (p['runtime'] for p in admitted)
            hardware = lambda r: [','.join(line.split(',')[:4]).strip() for line in r['gpu'].splitlines()]
            require(a['pid'] != b['pid'] and hardware(a) == hardware(b) and a['packages'] == b['packages'],
                    'Processes are not distinct or hardware/driver/packages changed')
            require({k: v for k, v in a['env'].items() if k not in a['fresh_cache_roots']}
                    == {k: v for k, v in b['env'].items() if k not in b['fresh_cache_roots']}, 'Process environment drifted')
            require(not set(a['fresh_cache_roots'].values()) & set(b['fresh_cache_roots'].values()), 'Processes reused cache roots')
            require(b['continuation']['p1_manifest_sha256'] == admitted[0]['manifest_sha256'], 'P2 continuation bound to another P1')
    except (ValueError, KeyError, TypeError, OSError) as exc:
        blocked = dict(decision='BLOCKED_ADMISSION', labels_read=0, error=str(exc), study_sha256=sha(study_path))
        atomic_json(output/'report.json', blocked)
        return blocked
    admission = dict(decision='ADMITTED', labels_read=0, study_sha256=sha(study_path),
                     process_manifest_sha256={str(i): p['manifest_sha256'] for i, p in enumerate(admitted, 1)},
                     coupling={str(i): p['coupling'] for i, p in enumerate(admitted, 1)})
    atomic_json(output/'admission.json', admission)
    if admit_only: return admission
    questions = {q['id']: q for q in study['questions']}
    gold = selected_gold(gold_path, set(questions))  # Only after every process/cell passes admission.
    scores = lambda records: {i: score_single_prediction(r, gold[i])[0] for i, r in records.items()}
    greedy = [scores(p['cells']['g']['records']) for p in admitted]
    null = paired(greedy[0], greedy[1], questions) if len(greedy) == 2 else None
    repeat = [scores(p['cells']['g_repeat']['records']) for p in admitted]
    require(all(a == b for a, b in zip(greedy, repeat)), 'Greedy repeat scores differ despite admitted coupling')
    hurdle = max(.023, abs(null['right_minus_left_pa'])) if null else .023
    cells_report, ledger, runtime_review = {}, [], False
    for process, p in enumerate(admitted, 1):
        for seed in (0, 1009):
            g, single, triple = (p['cells'][name] for name in ('g', f's1_{seed}', f's3_{seed}'))
            left, one, right = greedy[process-1], scores(single['records']), scores(triple['records'])
            quality, versus_s1 = paired(left, right, questions), paired(one, right, questions)
            coverage = diversity(g, triple, questions)
            decision, gates = cell_decision(quality, versus_s1, hurdle, coverage)
            slowdown = triple['summary']['elapsed_seconds']/g['summary']['elapsed_seconds']-1
            runtime_review |= slowdown > .20
            fallback = {i: t['task_contract']['self_consistency_v1']['diagnostic_path0_fallback'] for i, t in triple['traces'].items()}
            groups = {}
            for field, classify in [('business', lambda q: q['business_id']), ('category', lambda q: categorize(q['question'])),
                                    ('industry', lambda q: BUSINESS_TO_INDUSTRY.get(q['business_id'], 'unknown')),
                                    ('reference_type', lambda q: gold[q['id']]['type'])]:
                groups[field] = {name: {arm: bucket([values[i] for i, q in questions.items() if classify(q) == name])
                                       for arm, values in [('g', left), ('s1', one), ('s3', right)]}
                                 for name in sorted({classify(q) for q in questions.values()})}
            cells_report[f'p{process}_seed{seed}'] = dict(decision=decision, gates=gates, versus_greedy=quality,
                versus_s1=versus_s1, overall=dict(g=bucket(list(left.values())), s1=bucket(list(one.values())), s3=bucket(list(right.values()))),
                by=groups, slowdown=slowdown, runtime_review_required=slowdown > .20,
                decomposition_g=decomposition(left, right, g['records'], triple['records']),
                decomposition_s1=decomposition(one, right, single['records'], triple['records']),
                diversity_vs_g=diversity(g, triple, questions), diversity_vs_s1=diversity(single, triple, questions),
                diagnostic_path0_fallback=paired(left, scores(fallback), questions), diagnostic_is_gate=False)
            for i, q in questions.items():
                ledger.append(dict(process=process, seed=seed, question_id=i, business_id=q['business_id'],
                    category=categorize(q['question']), reference_type=gold[i]['type'],
                    g_score=left[i], s1_score=one[i], s3_score=right[i], delta_score=right[i]-left[i]))
    decisions = [c['decision'] for c in cells_report.values()]
    decision = ('P1_PASS_REVIEW_REQUIRED' if len(admitted) == 1 else
                'INCONCLUSIVE_RUNTIME_REVIEW' if runtime_review else 'KEEP_CANDIDATE_REVIEW_REQUIRED')
    if 'REJECT' in decisions: decision = 'REJECT'
    elif 'INCONCLUSIVE' in decisions: decision = 'INCONCLUSIVE'
    report = dict(**{k: v for k, v in admission.items() if k not in ('decision', 'labels_read')}, decision=decision, labels_read=len(gold),
        null_comparison=null, noise_hurdle=hurdle, cells=cells_report,
        greedy_repeat={str(i): dict(overall=bucket(list(r.values())), versus_g=paired(g, r, questions))
                       for i, (g, r) in enumerate(zip(greedy, repeat), 1)},
        null_diversity=diversity(admitted[0]['cells']['g'], admitted[1]['cells']['g'], questions) if len(admitted)==2 else None,
        execution={f'p{i}_{name}': execution(cell) for i, p in enumerate(admitted, 1) for name, cell in p['cells'].items()},
        process_cost={str(i): dict(total_wall_seconds=p['summary']['elapsed_seconds'],
            load_seconds=p['runtime']['load_seconds'], preflight_seconds=p['runtime']['preflight_seconds'],
            native_calls=p['summary']['native_calls'], sequences=p['summary']['sequences'])
            for i, p in enumerate(admitted, 1)},
        early_vote_diagnostic={f'p{i}_{seed}': early_vote_diagnostic(p['cells'][f's3_{seed}'])
                               for i, p in enumerate(admitted, 1) for seed in (0, 1009)},
        limitations=['All 610 are exposed development; no generalization claim.',
                     'Bootstrap conditional on fixed process/seed cells; do not pool repeated questions as independent samples.',
                     'Null is one process-pair observation, not a noise distribution.',
                     'Fixed arm order warms treatment; speed differences are descriptive.',
                     'Deployment six-hour budget and calibrator parity still require validation.'])
    atomic_json(output/'report.json', report)
    markdown = ['# P5 twelve-cell evaluation', '', f"Decision: **{decision}**; noise hurdle: {hurdle:.6f}.", '',
                'Exposed development only. CIs are conditional on the registered process/seed cells.', '',
                '| Cell | G PA | S1 PA | S3 PA | Delta vs G | Business CI 95% | Decision |',
                '|---|---:|---:|---:|---:|---|---|']
    for name, cell in cells_report.items():
        totals = cell['overall']; effect = cell['versus_greedy']
        markdown.append(f"| {name} | {totals['g']['pa']:.6f} | {totals['s1']['pa']:.6f} | "
                        f"{totals['s3']['pa']:.6f} | {effect['right_minus_left_pa']:+.6f} | "
                        f"{effect['business_cluster_percentile_interval_95']} | {cell['decision']} |")
    markdown += ['', 'See report.json for all nine transitions, null comparison, category/business/type/industry '
                 'breakdowns, abstention decomposition, diagnostics and costs. No automatic deployment approval.', '']
    (output/'report.md').write_text('\n'.join(markdown))
    with (output/'ledger.csv').open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(ledger[0])); writer.writeheader(); writer.writerows(ledger)
    if decision == 'P1_PASS_REVIEW_REQUIRED':
        atomic_json(output/'continuation_request.json', dict(approved=False, reviewer='', study_sha256=sha(study_path),
            p1_manifest_sha256=admitted[0]['manifest_sha256'], p1_analysis_sha256=sha(output/'report.json')))
    return report


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--study', type=Path, required=True)
    parser.add_argument('--process-results', type=Path, nargs='+', required=True)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--admit-only', action='store_true')
    args = parser.parse_args()
    result = analyze(args.study, args.process_results, args.out, admit_only=args.admit_only)
    print(json.dumps({k: result[k] for k in ('decision', 'labels_read')}, indent=2))

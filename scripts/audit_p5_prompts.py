"""Rebuild frozen P5 initial prompts on CPU with the real pinned tokenizer; never load a model or labels."""

from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import importlib.util
import json
import os
from pathlib import Path
import platform
import tempfile
import time
from types import SimpleNamespace

from datamate.agent.context import prepare_chat_prompts
from datamate.agent.graph_path import GuardedValuesTimeOfDayOrchestrator
from datamate.agent.knowledge_graph import BusinessGraph
from datamate.agent.prompts import build_question_prompt
from datamate.compiler import compile_business
from datamate.provenance import inference_source_fingerprint
from datamate.rt.calendar_tool import SolarLunarCalendar
from datamate.splits import get_experiment_split
from scripts.collect_research_evidence import verify_and_extract

ROOT = Path(__file__).resolve().parents[1]
TOKENIZER_FILES = ('config.json', 'merges.txt', 'tokenizer.json', 'tokenizer_config.json', 'vocab.json')


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def require(condition, message):
    if not condition:
        raise ValueError(message)


def verify_tokenizer(directory, revision):
    for name in TOKENIZER_FILES:
        require((directory / name).is_file(), 'Missing tokenizer file: ' + name)
        metadata = directory / '.cache/huggingface/download' / (name + '.metadata')
        require(metadata.is_file(), 'Missing tokenizer metadata: ' + name)
        fields = metadata.read_text().splitlines()
        require(len(fields) >= 2 and fields[0] == revision,
                'Tokenizer download revision differs: ' + name)
        raw = (directory / name).read_bytes()
        etag = fields[1]
        actual = (hashlib.sha256(raw).hexdigest() if len(etag) == 64 else
                  hashlib.sha1(b'blob ' + str(len(raw)).encode() + b'\0' + raw).hexdigest())
        require(actual == etag, 'Tokenizer content differs from downloaded etag: ' + name)
    return {name: sha(directory / name) for name in TOKENIZER_FILES}


def render_business(compiled, questions, rules, calendar, tokenizer, traces, *, context_tokens, max_tokens,
                    actor_class=GuardedValuesTimeOfDayOrchestrator):
    # Use the actual prompt hooks, without constructing an executor pool or a model backend.
    actor = object.__new__(actor_class)
    actor.backend = SimpleNamespace(tokenizer=tokenizer)
    actor.graph = BusinessGraph(compiled, rules)
    actor.retrieved = {}
    prefix = actor.build_prefix(compiled, rules)
    for q in questions:
        prompt = build_question_prompt(q, calendar=calendar, rulebook_text=rules, global_min_date=compiled.global_min_date,
                                       global_max_date=compiled.global_max_date)
        prompt = actor.augment_question_prompt(compiled, q, prompt)
        messages = [{'role': 'system', 'content': prefix}, {'role': 'user', 'content': prompt}]
        accepted, _ = prepare_chat_prompts(tokenizer, [messages], input_budget=context_tokens - max_tokens,
                                            enable_thinking=False)
        require(len(accepted) == 1, 'Unexpected context rejection in frozen cohort')
        text = accepted[0][1]
        digest = hashlib.sha256(text.encode()).hexdigest()
        tokens = len(tokenizer.encode(text, add_special_tokens=False))
        expected = traces[q['id']]['sql_attempts'][0]['generation']
        evidence = dict(value_matches=actor.retrieved[q['id']], graph_sha256=actor.graph.sha256)
        yield dict(question_id=q['id'], business_id=q['business_id'], prompt=text, prompt_sha256=digest,
                   expected_prompt_sha256=expected['prompt_sha256'], hash_matches=digest == expected['prompt_sha256'],
                   tokens=tokens, expected_tokens=expected['prompt_tokens'], tokens_match=tokens == expected['prompt_tokens'],
                   retrieval_matches=evidence == traces[q['id']]['retrieval_evidence'])


def admit_controller_source(frozen_source, current_source):
    """Only the reviewed backend/voter additions may differ from the frozen P3 bundle."""
    allowed = {'agent/vllm_backend.py', 'agent/generation_evidence.py', 'agent/self_consistency.py'}
    def inventory(root):
        return {p.relative_to(root).as_posix(): sha(p) for p in root.rglob('*.py')}
    before, after = inventory(frozen_source), inventory(current_source)
    changes = {name: dict(before=before.get(name), after=after.get(name))
               for name in before.keys() | after.keys() if before.get(name) != after.get(name)}
    require(bool(before) and set(changes) == allowed and set(before) <= set(after),
            'Unexpected controller source delta; prompts/compiler/P3 policy must remain frozen')
    return changes


def audit(tokenizer_dir, output, *, controller_revision=False):
    started = time.perf_counter()
    receipt_path = ROOT / 'outputs/p5_sampling_handoff/handoff.json'
    receipt = json.loads(receipt_path.read_text())
    if not controller_revision:
        require(inference_source_fingerprint() == receipt['inference_source_sha256'], 'Use the frozen inference source')
    tokenizer_dir = Path(tokenizer_dir).resolve()
    output = Path(output)
    tokenizer_hashes = verify_tokenizer(tokenizer_dir, '40c069824f4251a91eefaf281ebe4c544efd3e18')
    require(importlib.metadata.version('transformers') == '5.14.1', 'Use Transformers 5.14.1')
    from transformers import AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained(tokenizer_dir, local_files_only=True, trust_remote_code=True)
    require(type(tokenizer).__module__.startswith('transformers.'), 'A real Transformers tokenizer is required')
    output.mkdir(parents=True, exist_ok=False)
    records, business_reports, trace_paths = [], {}, []
    bundle = ROOT / receipt['bundle']
    with tempfile.TemporaryDirectory(prefix='frozen_input_', dir=output) as temporary:
        source = Path(temporary) / 'input'
        verify_and_extract(bundle.read_bytes(), receipt['sha256'], source, max_uncompressed_bytes=96 * 1024 * 1024)
        actor_class = GuardedValuesTimeOfDayOrchestrator
        source_changes = {}
        if controller_revision:
            from datamate.agent.self_consistency import SelfConsistencyOrchestrator
            source_changes = admit_controller_source(source / 'src/datamate', ROOT / 'src/datamate')
            actor_class = SelfConsistencyOrchestrator
            require(actor_class.build_prefix is GuardedValuesTimeOfDayOrchestrator.build_prefix
                    and actor_class.augment_question_prompt is GuardedValuesTimeOfDayOrchestrator.augment_question_prompt,
                    'k3 prompt hooks must be identical to P3')
        config = json.loads((source / receipt['configs'][0]).read_text())
        require(config['model'] == 'Qwen/Qwen3-14B' and config['revision'] == '40c069824f4251a91eefaf281ebe4c544efd3e18'
                and config['semantic_views_enabled'] is False and config['max_tokens'] == 640
                and config['thinking'] is False, 'Unsupported frozen configuration')
        questions = [json.loads(line) for line in (source / 'dataset/train/questions.jsonl').read_text().splitlines()]
        ids = [q['id'] for q in questions]
        require(len(ids) == len(set(ids)) == 610 and ids == receipt['question_ids'], 'Question membership/order differs')
        businesses = sorted({q['business_id'] for q in questions})
        require(set(businesses) == set(get_experiment_split().development_businesses), 'Unauthorized business cohort')
        require(not (source / 'dataset/train/answers.jsonl').exists(), 'Audit input must contain no labels')
        trace_root = ROOT / 'outputs/p5_sampling_received/19626f0556d1/control/traces'
        checkpoint_path = trace_root.parent.parent / 'analysis/checkpoint.json'
        require(sha(checkpoint_path) == 'c381fc6349b7ae810e80f912d846c75cb5162abf3882e9d68728e927b1a0aeb8',
                'Reviewed checkpoint differs')
        checkpoint = json.loads(checkpoint_path.read_text())
        trace_manifest_path = trace_root.parent / 'manifest.json'
        require(sha(trace_manifest_path) == checkpoint['sha256_by_path'][str(trace_manifest_path.relative_to(ROOT))],
                'Trace manifest differs')
        trace_manifest = json.loads(trace_manifest_path.read_text())['files']
        trace_paths = [trace_root / (qid + '.json') for qid in ids]
        for path in trace_paths:
            require(sha(path) == trace_manifest['traces/' + path.name]['sha256'], 'Trace differs: ' + path.name)
        traces = {qid: json.loads(path.read_text()) for qid, path in zip(ids, trace_paths)}
        require(all(traces[q['id']]['question_id'] == q['id']
                    and all(traces[q['id']][k] == q[k] for k in ('question','business_id','as_of_date')) for q in questions),
                'Question and trace metadata differ')
        rules = (source / 'dataset/train/rulebook.md').read_text()
        calendar_path = source / 'dataset/train/calendar.csv'
        calendar = SolarLunarCalendar.from_csv(calendar_path)
        for business in businesses:
            compiled, _ = compile_business(source / 'dataset/train/data' / business,
                db_path=Path(temporary) / (business + '.duckdb'), calendar_csv_path=calendar_path,
                keep_connection=False, semantic_views_enabled=False, semantic_views_scope='order_lines')
            require(not any('semantic_view' in t.tags for t in compiled.tables), 'Unexpected semantic views')
            selected = [q for q in questions if q['business_id'] == business]
            records.extend(render_business(compiled, selected, rules, calendar, tokenizer, traces,
                           context_tokens=config['context_tokens'], max_tokens=config['max_tokens'],
                           actor_class=actor_class))
            business_reports[business] = dict(questions=len(selected), dossier_sha256=hashlib.sha256(compiled.dossier_markdown.encode()).hexdigest())
            print('CPU_PROMPTS', business, len(records), '/610', flush=True)
    by_id = {r['question_id']:r for r in records}
    records = [by_id[i] for i in receipt['question_ids']]
    prompts = output / 'rendered_prompts.jsonl'
    prompts.write_text(''.join(json.dumps(r, ensure_ascii=False) + '\n' for r in records))
    failed = {k: [r['question_id'] for r in records if not r[k]] for k in ('hash_matches', 'tokens_match', 'retrieval_matches')}
    report = dict(verdict='PASS' if not any(failed.values()) else 'MISMATCH', questions=len(records), businesses=business_reports,
        failed=failed, real_tokenizer_class=type(tokenizer).__module__ + '.' + type(tokenizer).__name__,
        model=config['model'], revision=config['revision'], tokenizer_file_sha256=tokenizer_hashes,
        inference_source_sha256=inference_source_fingerprint(), python=platform.python_version(),
        pythonhashseed=os.environ.get('PYTHONHASHSEED'), model_loaded=False, torch_available=importlib.util.find_spec('torch') is not None,
        packages={d.metadata['Name']:d.version for d in sorted(importlib.metadata.distributions(), key=lambda x:x.metadata['Name'].lower())},
        elapsed_seconds=round(time.perf_counter() - started, 3), labels_read=0,
        controller_source_changes=source_changes,
        prompt_actor_class=actor_class.__name__,
        limitations=['Matches the current archive, not unrecorded historical prompt bytes.',
                     'CPU Python version can differ from Molab; real tokenization/rendering is compared directly.'])
    paths = [receipt_path, bundle, Path(__file__), prompts, checkpoint_path, trace_manifest_path,
             ROOT / 'tests/test_p5_prompt_audit.py', *trace_paths]
    paths += [tokenizer_dir / n for n in TOKENIZER_FILES]
    if controller_revision:
        paths += [ROOT / 'src/datamate' / name for name in source_changes]
    paths += [tokenizer_dir / '.cache/huggingface/download' / (n + '.metadata') for n in TOKENIZER_FILES]
    report['sha256_by_path'] = {str(p.resolve().relative_to(ROOT) if p.resolve().is_relative_to(ROOT) else p.resolve()):sha(p) for p in paths}
    (output / 'audit.json').write_text(json.dumps(report, ensure_ascii=False, indent=2, sort_keys=True) + '\n')
    return report


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--tokenizer-dir', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--controller-revision', action='store_true',
                        help='Audit k3 hooks with an explicit restricted delta from the frozen P3 source')
    args = parser.parse_args()
    result = audit(args.tokenizer_dir, args.out, controller_revision=args.controller_revision)
    print(json.dumps({k:result[k] for k in ('verdict','questions','failed','labels_read','elapsed_seconds')}, indent=2))

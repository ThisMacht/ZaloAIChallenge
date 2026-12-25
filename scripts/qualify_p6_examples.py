"""Build and inspect a development-only P6 bank from admitted, stable P5 G traces."""

from __future__ import annotations

import argparse
import ast
from collections import Counter
import csv
import hashlib
import json
from pathlib import Path
import sys
import tarfile
import tempfile
from types import SimpleNamespace

if __package__ in (None, ''):
    sys.path[:0] = [str(Path(__file__).resolve().parents[1] / 'src'), str(Path(__file__).resolve().parents[1])]

import duckdb
from datamate.agent.exemplars import load_bank, near_duplicate, retrieve_examples
from datamate.agent.question_categories import categorize
from datamate.agent.semantic_verifier import _literal_sql
from datamate.splits import get_experiment_split
from scripts.audit_p5_execution import final_source
from scripts.collect_research_evidence import verify_and_extract


def sha(path):
    with path.open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def build(p5: Path, output: Path, rulebook_path: Path) -> dict:
    report = json.loads((p5 / 'analysis/report.json').read_text())
    study = json.loads((p5 / 'p1/study.json').read_text())
    if (report['decision'] != 'REJECT' or report['process_manifest_sha256'] !=
            {'1': sha(p5 / 'p1/manifest.json')}):
        raise ValueError('Expected the reviewed, complete P5 process')
    questions = study['questions']
    if {q['business_id'] for q in questions} != set(get_experiment_split().development_businesses):
        raise ValueError('Examples must use the development partition only')
    output.mkdir(parents=True, exist_ok=False)
    scores = {r['question_id']: int(r['g_score']) for r in csv.DictReader((p5 / 'analysis/ledger.csv').open())}
    uncertain = set(report['uncertain_ids'])
    rejected = Counter()
    examples = []
    with tempfile.TemporaryDirectory() as temporary:
        snapshots = Path(temporary) / 'snapshots'
        archive = p5 / 'p1/execution_snapshots.tar.gz'
        verify_and_extract(archive.read_bytes(), sha(archive), snapshots, max_uncompressed_bytes=512*1024*1024)
        with tarfile.open(p5 / 'p1/cells/g/evidence.tar.gz') as tar:
            traces = {q['id']: json.load(tar.extractfile('traces/' + q['id'] + '.json')) for q in questions}
        for q in questions:
            t = traces[q['id']]
            code = t['sql_code'] or ''
            if scores[q['id']] != 1:
                rejected['not_correct_G'] += 1; continue
            if q['id'] in uncertain:
                rejected['observed_execution_uncertainty'] += 1; continue
            if t['final_record']['type'] in ('abstain', 'unanswerable'):
                rejected['no_answered_demonstration'] += 1; continue
            if not code or len(code) > 3000 or final_source(t, resolve_failed_repeat=True) is None:
                rejected['unsupported_code_or_lineage'] += 1; continue
            parsed = _literal_sql(code)
            if not parsed['queries'] or parsed['dynamic_calls'] or parsed['omitted_queries']:
                rejected['no_complete_static_sql_binding'] += 1; continue
            tree = ast.parse(code)
            literal_answer = any(isinstance(n, ast.Dict) and any(
                isinstance(k, ast.Constant) and k.value == 'answer' and isinstance(v, ast.Constant)
                for k, v in zip(n.keys, n.values)) for n in ast.walk(tree))
            if literal_answer or '<|' in code or '```' in code:
                rejected['literal_answer_or_control_marker'] += 1; continue
            con = duckdb.connect(str(snapshots / 's1_1009' / (q['business_id'] + '.duckdb')), read_only=True)
            try:
                tables = sorted(set().union(*(con.get_table_names(sql) for sql in parsed['queries'])))
                if not tables:
                    rejected['no_physical_table'] += 1; continue
                schema = {name: [(row[0], row[1]) for row in con.execute(
                    'DESCRIBE ' + '"' + name.replace('"', '""') + '"').fetchall()] for name in tables}
            except duckdb.Error:
                rejected['unresolved_schema_binding'] += 1; continue
            finally:
                con.close()
            examples.append(dict(example_id=hashlib.sha256((q['id'] + code).encode()).hexdigest(),
                source_question_id=q['id'], source_business_id=q['business_id'], question=q['question'],
                as_of_date=q['as_of_date'], category=categorize(q['question']), source_schema=schema, code=code))
    bank = dict(schema='p6_bounded_examples_v1', rulebook_sha256=sha(rulebook_path),
        provenance=dict(p5_manifest_sha256=report['process_manifest_sha256']['1'],
            p5_analysis_sha256=sha(p5/'analysis/report.json'), eligibility='G reference match, outside U, recorded replay/source evidence; semantic validity not proven'),
        examples=sorted(examples, key=lambda e: e['example_id']))
    path = output / 'bank.json'; path.write_text(json.dumps(bank, ensure_ascii=False, indent=2) + '\n')
    bank = load_bank(path, sha(path)); rulebook = rulebook_path.read_text()
    ledger = []
    for q in questions:
        selected = retrieve_examples(bank, q, rulebook)
        assert all(e['source_business_id'] != q['business_id'] and e['source_question_id'] != q['id']
                   and not near_duplicate(e['question'], q['question']) for e in selected)
        ledger.append(dict(question_id=q['id'], business_id=q['business_id'], category=categorize(q['question']),
            G_score=scores[q['id']], examples=len(selected), example_ids=[e['example_id'] for e in selected]))
    affected = [r for r in ledger if r['examples']]
    result = dict(state='CPU_COVERAGE_ONLY_TOKEN_QUALIFICATION_PENDING', bank_sha256=sha(path),
        questions=len(questions), library_size=len(examples), library_businesses=len({e['source_business_id'] for e in examples}),
        rejected=dict(rejected), affected_questions=len(affected), affected_businesses=len({r['business_id'] for r in affected}),
        affected_G_scores=dict(Counter(str(r['G_score']) for r in affected)),
        affected_categories=dict(Counter(r['category'] for r in affected)), labels_read=0, model_calls=0,
        limitation='Uses prior exposed G score ledger. Coverage/replay and reference match are not PA or semantic-equivalence proofs.')
    (output/'coverage.json').write_text(json.dumps(result, indent=2)+'\n')
    (output/'retrieval.json').write_text(json.dumps(ledger, indent=2)+'\n')
    return result


def qualify_prompts(p5: Path, bank_path: Path, tokenizer_dir: Path, output: Path) -> dict:
    """Rebuild all control prompts and use the real tokenizer to budget treatment."""
    from transformers import AutoTokenizer
    from datamate.agent.context import prepare_chat_prompts
    from datamate.agent.exemplars import GuardedExamplesOrchestrator
    from datamate.agent.knowledge_graph import BusinessGraph
    from datamate.agent.prompts import build_question_prompt
    from datamate.compiler import compile_business
    from datamate.provenance import inference_source_fingerprint
    from datamate.rt.calendar_tool import SolarLunarCalendar
    from scripts.audit_p5_prompts import render_business, verify_tokenizer

    study = json.loads((p5/'p1/study.json').read_text())
    questions = study['questions']
    split = Path('dataset/train')
    rules = (split/'rulebook.md').read_text()
    tokenizer_hashes = verify_tokenizer(tokenizer_dir, '40c069824f4251a91eefaf281ebe4c544efd3e18')
    tokenizer = AutoTokenizer.from_pretrained(tokenizer_dir, local_files_only=True)
    bank = load_bank(bank_path, sha(bank_path))
    calendar = SolarLunarCalendar.from_csv(split/'calendar.csv')
    output.mkdir(parents=True, exist_ok=False)
    with tarfile.open(p5/'p1/cells/g/evidence.tar.gz') as tar:
        traces = {q['id']:json.load(tar.extractfile('traces/'+q['id']+'.json')) for q in questions}
    rows = []
    with tempfile.TemporaryDirectory() as temp:
        for business in sorted({q['business_id'] for q in questions}):
            cb, _ = compile_business(split/'data'/business, db_path=Path(temp)/(business+'.duckdb'),
                calendar_csv_path=split/'calendar.csv', keep_connection=False,
                semantic_views_enabled=False, semantic_views_scope='order_lines')
            selected = [q for q in questions if q['business_id'] == business]
            controls = {r['question_id']:r for r in render_business(cb, selected, rules, calendar, tokenizer,
                        traces, context_tokens=32768, max_tokens=640)}
            actor = object.__new__(GuardedExamplesOrchestrator)
            actor.backend = SimpleNamespace(tokenizer=tokenizer,
                cfg=SimpleNamespace(max_model_len=32768, enable_thinking=False))
            actor.max_gen_tokens = 640
            actor.example_bank = bank; actor.example_bank_sha256 = sha(bank_path)
            actor._example_rulebook = rules; actor._example_evidence = {}
            actor.graph = BusinessGraph(cb, rules); actor.retrieved = {}
            prefix = actor.build_prefix(cb, rules)
            for q in selected:
                control = controls[q['id']]
                prompt = build_question_prompt(q, calendar=calendar, rulebook_text=rules, global_min_date=cb.global_min_date,
                                               global_max_date=cb.global_max_date)
                prompt = actor.augment_question_prompt(cb, q, prompt)
                accepted, _ = prepare_chat_prompts(tokenizer, [[{'role':'system','content':prefix},
                    {'role':'user','content':prompt}]], input_budget=32768-640, enable_thinking=False)
                assert len(accepted) == 1
                rendered = accepted[0][1]; tokens = tokenizer.encode(rendered, add_special_tokens=False)
                meta = actor._example_evidence[q['id']]
                expected = study['initial_prompts'][q['id']]
                control_tokens = tokenizer.encode(control['prompt'], add_special_tokens=False)
                control_ok = (all(control[k] for k in ('hash_matches','tokens_match','retrieval_matches'))
                    and control['prompt_sha256'] == expected['sha256']
                    and hashlib.sha256(json.dumps(control_tokens,separators=(',',':')).encode()).hexdigest() == expected['token_sha256'])
                digest = hashlib.sha256(rendered.encode()).hexdigest()
                assert meta['example_ids'] or digest == control['prompt_sha256']
                rows.append(dict(question_id=q['id'],business_id=business,control_ok=control_ok,
                    control_sha256=control['prompt_sha256'],control_tokens=control['tokens'],
                    treatment_sha256=digest,treatment_tokens=len(tokens),
                    treatment_token_sha256=hashlib.sha256(json.dumps(tokens,separators=(',',':')).encode()).hexdigest(),
                    **meta))
            print('P6_CPU',business,len(rows),'/610',flush=True)
    affected = [r for r in rows if r['example_ids']]
    gate = all(r['control_ok'] for r in rows) and len(affected) >= 60 and len({r['business_id'] for r in affected}) >= 8
    result = dict(decision='CPU_QUALIFIED' if gate else 'NO_GO_CPU',
        questions=len(rows),control_hash_matches=sum(r['control_ok'] for r in rows),
        affected_questions=len(affected),affected_businesses=len({r['business_id'] for r in affected}),
        max_treatment_tokens=max(r['treatment_tokens'] for r in rows),
        dropped_examples=sum(r['dropped_for_context'] for r in rows),
        bank_sha256=sha(bank_path),tokenizer_sha256=tokenizer_hashes,
        inference_source_sha256=inference_source_fingerprint(),labels_read=0,model_calls=0,
        limitation='CPU qualification only; 610 questions already exposed; no PA or semantic-validity claim.')
    (output/'prompts.json').write_text(json.dumps(rows,indent=2)+'\n')
    (output/'report.json').write_text(json.dumps(result,indent=2)+'\n')
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--p5', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--rulebook', type=Path, default=Path('dataset/train/rulebook.md'))
    parser.add_argument('--tokenizer-dir', type=Path)
    parser.add_argument('--bank', type=Path)
    args = parser.parse_args()
    result = (qualify_prompts(args.p5, args.bank, args.tokenizer_dir, args.out)
              if args.tokenizer_dir and args.bank else build(args.p5, args.out, args.rulebook))
    print(json.dumps(result, indent=2))

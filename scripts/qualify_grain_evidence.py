"""CPU-only qualification of bounded grain facts over the unchanged P3 prompts."""
from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import importlib.metadata
import json
from pathlib import Path
import sys
import tempfile
import time
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[1]
if __package__ in (None, ''):
    sys.path[:0] = [str(ROOT), str(ROOT / 'src')]

import duckdb

from datamate.agent.context import prepare_chat_prompts
from datamate.agent.graph_path import GuardedValuesTimeOfDayOrchestrator
from datamate.agent.grain_evidence import business_facts, grain_block, wants_grain_fact, MAX_TOKENS
from datamate.agent.knowledge_graph import BusinessGraph
from datamate.agent.prompts import build_question_prompt
from datamate.agent.question_categories import categorize
from datamate.compiler import compile_business
from datamate.provenance import inference_source_fingerprint
from datamate.rt.calendar_tool import SolarLunarCalendar
from datamate.splits import get_experiment_split
from scripts.audit_p5_prompts import verify_tokenizer
from scripts.qualify_line_grain import load_traces
from scripts.research_benchmark import atomic_json

def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()




def qualify(args):
    started = time.perf_counter()
    source = inference_source_fingerprint()
    code_paths = [Path(__file__), ROOT/'tests/test_grain_evidence.py',
                  ROOT/'src/datamate/agent/grain_evidence.py',ROOT/'src/datamate/agent/graph_path.py']
    code_hashes = {str(p): sha(p) for p in code_paths}
    study = json.loads(args.study.read_text())
    config, questions = study['configs']['control'], study['questions']
    ids = [q['id'] for q in questions]
    businesses = {q['business_id'] for q in questions}
    if (not ids or len(ids) != len(set(ids)) or ids != config['question_ids']
            or businesses - set(get_experiment_split().development_businesses)
            or config['mode'] != 'semantic_sql_repair_guarded_values_v2_time_of_day'
            or config['semantic_views_enabled'] is not False or config['max_tokens'] != 640
            or config['model'] != 'Qwen/Qwen3-14B' or config['thinking'] is not False
            or config['revision'] != '40c069824f4251a91eefaf281ebe4c544efd3e18'):
        raise ValueError('Require the frozen, development-only P3 cohort/config')
    tokenizer_hashes = verify_tokenizer(args.tokenizer, config['revision'])
    if importlib.metadata.version('transformers') != '5.14.1' or duckdb.__version__ != '1.5.4':
        raise ValueError('Use the pinned CPU tokenizer/DuckDB environment')
    from transformers import AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained(args.tokenizer, local_files_only=True)
    count_tokens = lambda text: len(tokenizer.encode(text, add_special_tokens=False))
    traces = load_traces(args.archive, questions)  # Prompt/retrieval provenance only, never evidence selection.
    args.output.mkdir(parents=True, exist_ok=False)
    paths = [args.study, args.archive, args.split/'rulebook.md', args.split/'calendar.csv']
    paths += [p for biz in sorted(businesses) for p in sorted((args.split/'data'/biz).rglob('*')) if p.is_file()]
    paths += [args.databases/(biz+'.duckdb') for biz in sorted(businesses)]
    before = {str(p): sha(p) for p in paths}
    rulebook = (args.split/'rulebook.md').read_text()
    calendar = SolarLunarCalendar.from_csv(args.split/'calendar.csv')
    cases, business_reports, prefixes = [], {}, {}
    with tempfile.TemporaryDirectory(prefix='grain-evidence-') as temporary:
        for biz in sorted(businesses):
            compiled, _ = compile_business(args.split/'data'/biz, db_path=Path(temporary)/(biz+'.duckdb'),
                calendar_csv_path=args.split/'calendar.csv', rulebook_text=rulebook, semantic_views_enabled=False)
            build_started = time.perf_counter()
            graph = BusinessGraph(compiled, rulebook)
            graph_seconds = time.perf_counter() - build_started
            with duckdb.connect(str(compiled.db_path), read_only=True) as con, \
                    duckdb.connect(str(args.databases/(biz+'.duckdb')), read_only=True) as frozen:
                probe_started = time.perf_counter()
                facts, decisions = business_facts(compiled, graph, con)
                probe_seconds = time.perf_counter() - probe_started
                if (facts, decisions) != business_facts(compiled, graph, frozen):
                    raise ValueError('Fresh/frozen grain facts disagree')
            actor = object.__new__(GuardedValuesTimeOfDayOrchestrator)
            actor.backend, actor.graph, actor.retrieved = SimpleNamespace(tokenizer=tokenizer), graph, {}
            treatment = object.__new__(GuardedValuesTimeOfDayOrchestrator)
            treatment.backend, treatment.graph, treatment.retrieved = actor.backend, graph, {}
            treatment.grain_evidence_enabled = True
            treatment.prepare_business_evidence(compiled)
            if treatment.grain_facts != facts:
                raise ValueError('Runtime facts differ from qualified facts')
            prefix = actor.build_prefix(compiled, rulebook)
            prefixes[biz] = prefix
            for question in (q for q in questions if q['business_id'] == biz):
                prompt = build_question_prompt(question, calendar=calendar, rulebook_text=rulebook, global_min_date=compiled.global_min_date,
                                              global_max_date=compiled.global_max_date)
                control = actor.augment_question_prompt(compiled, question, prompt)
                block, reason = grain_block(question['question'], facts, count_tokens)
                actual_treatment = treatment.augment_question_prompt(compiled, question, prompt)
                if actual_treatment != control+block or treatment.grain_metadata[question['id']] != dict(block=block,reason=reason):
                    raise ValueError('Runtime prompt hook differs from frozen CPU candidate')
                if (block, reason) != grain_block(question['question'], list(reversed(facts)), count_tokens):
                    raise ValueError('Evidence selection is nondeterministic')
                rendered = []
                token_hashes = []
                for user_prompt in (control, control + block):
                    accepted, _ = prepare_chat_prompts(tokenizer, [[dict(role='system',content=prefix), dict(role='user',content=user_prompt)]],
                        input_budget=config['context_tokens']-config['max_tokens'], enable_thinking=False)
                    if len(accepted) != 1:
                        raise ValueError('Complete prompt exceeds original context budget')
                    rendered.append(accepted[0][1])
                    token_hashes.append(hashlib.sha256(json.dumps(tokenizer.encode(accepted[0][1],add_special_tokens=False),separators=(',',':')).encode()).hexdigest())
                expected = traces[question['id']]['sql_attempts'][0]['generation']
                evidence = dict(value_matches=actor.retrieved[question['id']],graph_sha256=graph.sha256)
                if (hashlib.sha256(rendered[0].encode()).hexdigest() != expected['prompt_sha256']
                        or count_tokens(rendered[0]) != expected['prompt_tokens']
                        or evidence != traces[question['id']]['retrieval_evidence']):
                    raise ValueError('Frozen P3 control prompt/token/retrieval mismatch: ' + question['id'])
                cases.append(dict(question_id=question['id'],business_id=biz,category=categorize(question['question']),
                    changed=bool(block),reason=reason,evidence_block=block,evidence_tokens=count_tokens(block),
                    control_question_prompt=control,treatment_question_prompt=control+block,
                    control_prompt_sha256=hashlib.sha256(rendered[0].encode()).hexdigest(),
                    treatment_prompt_sha256=hashlib.sha256(rendered[1].encode()).hexdigest(),
                    control_tokens=count_tokens(rendered[0]),treatment_tokens=count_tokens(rendered[1]),
                    control_token_sha256=token_hashes[0],treatment_token_sha256=token_hashes[1],
                    grain_metadata=treatment.grain_metadata[question['id']],runtime_hook_matches=True,
                    schema_roles_already_in_control=bool(facts and all(h['quote'] in prefix
                        for h in facts[0]['proof']['key_documentation'])),
                    graph_measurements_serialized_in_control='identifier_observation' in control or 'identifier_observation' in prefix))
            business_reports[biz] = dict(facts=facts,decisions=decisions,graph_sha256=graph.sha256,
                compile_seconds=compiled.compile_seconds,graph_seconds=graph_seconds,qualification_probe_seconds=probe_seconds)
            print(json.dumps(dict(business=biz,completed=len(cases),supported_tables=len(facts),changed=sum(c['changed'] for c in cases))),flush=True)
    order = {qid:index for index,qid in enumerate(ids)}
    cases.sort(key=lambda c:order[c['question_id']])
    if (inference_source_fingerprint()!=source or any(sha(Path(p))!=digest for p,digest in before.items())
            or any(sha(Path(p))!=digest for p,digest in code_hashes.items())):
        raise ValueError('Source/code/frozen data changed during qualification')
    changed = [c for c in cases if c['changed']]
    reached = {c['business_id'] for c in changed}
    decision = 'CPU_FEASIBLE_FOR_SEPARATE_AB_REVIEW' if len(changed)>=10 and len(reached)>=3 else 'NO_GO_INSUFFICIENT_COVERAGE'
    atomic_json(args.output/'prefixes.json',prefixes)
    result = dict(decision=decision,inference_source_sha256=source,labels_read=0,outcome_ledgers_read=0,model_calls=0,
        cohort='fully exposed screen610',question_count=len(cases),changed_questions=len(changed),changed_businesses=len(reached),
        control_prompt_token_retrieval_matches=len(cases),selection_reasons=dict(Counter(c['reason'] for c in cases)),
        changed_by_business=dict(Counter(c['business_id'] for c in changed)),changed_by_category=dict(Counter(c['category'] for c in changed)),
        max_added_tokens=max((c['evidence_tokens'] for c in changed),default=0),max_records=1,token_limit=MAX_TOKENS,
        input_sha256=before,tokenizer_sha256=tokenizer_hashes,code_sha256=code_hashes,businesses=business_reports,cases=cases,
        elapsed_seconds=time.perf_counter()-started,limitation='Novel measured metadata does not prove intended metric, correct answer or PA gain; no model output changes measured.')
    atomic_json(args.output/'qualification.json',result)
    atomic_json(args.output/'provenance.json',dict(inference_source_sha256=source,
        files={p.name:sha(p) for p in args.output.glob('*.json') if p.name!='provenance.json'}))
    print(json.dumps({k:result[k] for k in ('decision','question_count','changed_questions','changed_businesses','max_added_tokens')},ensure_ascii=False))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('study','split','archive','databases','tokenizer','output'):
        parser.add_argument('--'+name,type=Path,required=True)
    qualify(parser.parse_args())

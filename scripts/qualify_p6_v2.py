"""CPU qualification of the P6 v1-vs-v2 example pair (no labels, no model calls).

v1 prompts must reproduce the admitted P6 treatment prompts byte-for-byte; v2 adds rule-row applicability
and schema/answer-shape compatibility. Also measures public-rulebook applicability without reading answers.
"""

from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace

if __package__ in (None, ''):
    sys.path[:0] = [str(Path(__file__).resolve().parents[1] / 'src'), str(Path(__file__).resolve().parents[1])]

from datamate.agent.exemplars import (CATEGORY_RULES, GuardedExamplesOrchestrator, GuardedExamplesV2Orchestrator,
                                      answer_shape, has_continuation, load_bank, rule_rows, rules_applicable,
                                      unsafe_conversion)


def sha(path):
    with Path(path).open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def actor(cls, tokenizer, bank, bank_path, rules, compiled):
    from datamate.agent.knowledge_graph import BusinessGraph
    a = object.__new__(cls)
    a.backend = SimpleNamespace(tokenizer=tokenizer, cfg=SimpleNamespace(max_model_len=32768, enable_thinking=False))
    a.max_gen_tokens = 640
    a.example_bank, a.example_bank_sha256 = bank, sha(bank_path)
    a._example_rulebook, a._example_evidence = rules, {}
    a.graph, a.retrieved = BusinessGraph(compiled, rules), {}
    if cls is GuardedExamplesV2Orchestrator:
        a._source_rules = rule_rows(rules)
    return a


def public_applicability(bank, train_rules, public_rules):
    src, tgt = rule_rows(train_rules), rule_rows(public_rules)
    changed = sorted(k for k in src if src[k] != tgt.get(k))
    by_category = {c: rules_applicable(c, src, tgt) for c in sorted({e['category'] for e in bank['examples']})}
    blockers = {c: sorted(k for k in CATEGORY_RULES.get(c, []) if src.get(k) != tgt.get(k))
                for c in by_category}
    return dict(changed_rows=changed, added_rows=sorted(set(tgt) - set(src)), applicable_categories=by_category,
                applicable_examples=sum(by_category[e['category']] for e in bank['examples']),
                blockers=blockers, labels_read=0)


def qualify(bank_path: Path, tokenizer_dir: Path, v1_prompts: Path, output: Path) -> dict:
    from transformers import AutoTokenizer
    from datamate.agent.context import prepare_chat_prompts
    from datamate.agent.prompts import build_question_prompt
    from datamate.compiler import compile_business
    from datamate.provenance import inference_source_fingerprint
    from datamate.rt.calendar_tool import SolarLunarCalendar
    from scripts.audit_p5_prompts import verify_tokenizer

    split = Path('dataset/train')
    rules = (split / 'rulebook.md').read_text()
    bank = load_bank(bank_path, sha(bank_path))
    if bank['rulebook_sha256'] != sha(split / 'rulebook.md'):
        raise ValueError('Bank rulebook differs from development rulebook')
    previous = {r['question_id']: r for r in json.loads(v1_prompts.read_text())}
    questions = [json.loads(line) for line in (Path('outputs/p6_20261115/frozen_payload/dataset/train/questions.jsonl')
                                               .read_text().splitlines())]
    if {q['id'] for q in questions} != set(previous) or len(questions) != 610:
        raise ValueError('Question set differs from admitted P6')
    tokenizer_hashes = verify_tokenizer(tokenizer_dir, '40c069824f4251a91eefaf281ebe4c544efd3e18')
    tokenizer = AutoTokenizer.from_pretrained(tokenizer_dir, local_files_only=True)
    calendar = SolarLunarCalendar.from_csv(split / 'calendar.csv')
    output.mkdir(parents=True, exist_ok=False)
    rows = []
    with tempfile.TemporaryDirectory() as temp:
        for business in sorted({q['business_id'] for q in questions}):
            cb, _ = compile_business(split / 'data' / business, db_path=Path(temp) / (business + '.duckdb'),
                                     calendar_csv_path=split / 'calendar.csv', keep_connection=False,
                                     semantic_views_enabled=False, semantic_views_scope='order_lines')
            actors = {arm: actor(cls, tokenizer, bank, bank_path, rules, cb)
                      for arm, cls in (('v1', GuardedExamplesOrchestrator), ('v2', GuardedExamplesV2Orchestrator))}
            prefix = actors['v1'].build_prefix(cb, rules)
            continuation = has_continuation(cb)
            for q in (q for q in questions if q['business_id'] == business):
                row = dict(question_id=q['id'], business_id=business, target_has_continuation=continuation)
                for arm, a in actors.items():
                    prompt = build_question_prompt(q, calendar=calendar, rulebook_text=rules, global_min_date=cb.global_min_date,
                                                   global_max_date=cb.global_max_date)
                    prompt = a.augment_question_prompt(cb, q, prompt)
                    accepted, _ = prepare_chat_prompts(tokenizer, [[{'role': 'system', 'content': prefix},
                        {'role': 'user', 'content': prompt}]], input_budget=32768 - 640, enable_thinking=False)
                    assert len(accepted) == 1
                    rendered = accepted[0][1]
                    tokens = tokenizer.encode(rendered, add_special_tokens=False)
                    meta = a._example_evidence[q['id']]
                    row.update({arm + '_sha256': hashlib.sha256(rendered.encode()).hexdigest(),
                                arm + '_tokens': len(tokens),
                                arm + '_token_sha256': hashlib.sha256(
                                    json.dumps(tokens, separators=(',', ':')).encode()).hexdigest(),
                                arm + '_example_ids': meta['example_ids'],
                                arm + '_dropped_for_context': meta['dropped_for_context'], arm + '_meta': meta})
                old = previous[q['id']]
                row['v1_reproduces_admitted'] = (row['v1_sha256'] == old['treatment_sha256']
                                                 and row['v1_token_sha256'] == old['treatment_token_sha256']
                                                 and row['v1_example_ids'] == old['example_ids'])
                examples = {e['example_id']: e for e in bank['examples']}
                for i in row['v2_example_ids']:
                    e = examples[i]
                    assert (answer_shape(e['question']) == answer_shape(q['question'])
                            and not unsafe_conversion(e['code'])
                            and (not continuation or '__ffill' in e['code']))
                rows.append(row)
            print('P6V2_CPU', business, len(rows), '/610', flush=True)
    changed = [r for r in rows if r['v1_sha256'] != r['v2_sha256']]
    public = public_applicability(bank, rules, Path('dataset/public_test/rulebook.md').read_text())
    gate = dict(v1_reproduces_admitted_610=all(r['v1_reproduces_admitted'] for r in rows),
                changed_questions_at_least_60=len(changed) >= 60,
                changed_businesses_at_least_8=len({r['business_id'] for r in changed}) >= 8,
                zero_context_drops=not any(r['v1_dropped_for_context'] or r['v2_dropped_for_context'] for r in rows))
    result = dict(decision='CPU_QUALIFIED' if all(gate.values()) else 'NO_GO_CPU', gate=gate,
                  questions=len(rows), changed_questions=len(changed),
                  changed_businesses=len({r['business_id'] for r in changed}),
                  v2_examples=Counter(len(r['v2_example_ids']) for r in rows),
                  v1_examples=Counter(len(r['v1_example_ids']) for r in rows),
                  v2_removed_all_examples=sum(1 for r in rows if r['v1_example_ids'] and not r['v2_example_ids']),
                  v2_substituted=sum(1 for r in rows if r['v2_example_ids'] and r['v2_example_ids'] != r['v1_example_ids']),
                  max_tokens={arm: max(r[arm + '_tokens'] for r in rows) for arm in ('v1', 'v2')},
                  public_applicability=public, bank_sha256=sha(bank_path), tokenizer_sha256=tokenizer_hashes,
                  inference_source_sha256=inference_source_fingerprint(), labels_read=0, model_calls=0,
                  limitation='CPU only; exposed610; compatibility rules were designed after reading P6 transitions.')
    (output / 'prompts.json').write_text(json.dumps(rows, indent=1) + '\n')
    (output / 'report.json').write_text(json.dumps(result, indent=2, default=dict) + '\n')
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--bank', type=Path, default=Path('outputs/p6_20261115/library/bank.json'))
    parser.add_argument('--tokenizer-dir', type=Path, required=True)
    parser.add_argument('--v1-prompts', type=Path, default=Path('outputs/p6_20261115/prompts/prompts.json'))
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(qualify(args.bank, args.tokenizer_dir, args.v1_prompts, args.out), indent=2, default=dict))

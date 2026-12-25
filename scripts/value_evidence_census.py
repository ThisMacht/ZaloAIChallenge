"""P2-A CPU census: would bounded value evidence (8 records / 768 tokens) reach the questions that need it?

    python scripts/value_evidence_census.py RUN_DIR --split SPLIT --out census.json [--tokenizer Qwen/Qwen3-14B]

Evidence is built from question text + compiled data only and sealed (sha256) before labels are read.
A string literal in the run's SQL is a *lookup miss* when it matches no cell of any text column; it is
*fixable* when a gated evidence value equals it after accent/case normalization or contains it.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
import tempfile
from collections import defaultdict
from pathlib import Path

import duckdb

from datamate.agent.knowledge_graph import BusinessGraph, gate_values, normalized, quoted
from datamate.compiler import compile_business
from datamate.eval_pa import score_single_prediction
from datamate.splits import BUSINESS_TO_INDUSTRY

MAX_RECORDS, MAX_TOKENS = 8, 768
_STATUS = {'completed', 'cancelled', 'returned', 'delivering', 'unknown'}
_LITERAL = re.compile(r"'((?:[^'\\]|'')*)'")


def sql_literals(code: str) -> list[str]:
    out = []
    for raw in _LITERAL.findall(re.sub(r"'''|\"\"\"", ' ', code or '')):
        if re.fullmatch(r'(%[A-Za-z]|[\-/:. ])+', raw):
            continue
        text = raw.replace("''", "'").strip('%').strip()
        if len(text) >= 3 and re.search(r'[^\W\d_]', text) and text.lower() not in _STATUS:
            out.append(text)
    return list(dict.fromkeys(out))


def text_columns(con, graph) -> list[tuple[str, str]]:
    return [(c['table'], c['column']) for c in graph.columns.values() if c['dtype'] == 'VARCHAR']


def exists(con, columns, literal: str) -> bool:
    return any(con.execute(f'SELECT 1 FROM {quoted(t)} WHERE CAST({quoted(c)} AS VARCHAR)=? LIMIT 1',
                           [literal]).fetchone() for t, c in columns)


def build_evidence(run_dir: Path, split: Path, count_tokens) -> list[dict]:
    traces = [json.loads(p.read_text(encoding='utf-8')) for p in sorted((run_dir / 'traces').glob('q_*.json'))]
    by_biz = defaultdict(list)
    for t in traces:
        by_biz[t['business_id']].append(t)
    rulebook = (split / 'rulebook.md').read_text(encoding='utf-8')
    rows = []
    with tempfile.TemporaryDirectory() as tmp:
        for biz, items in sorted(by_biz.items()):
            cb, _ = compile_business(split / 'data' / biz, db_path=Path(tmp) / f'{biz}.duckdb',
                                     calendar_csv_path=split / 'calendar.csv')
            graph = BusinessGraph(cb, rulebook)
            dossier = normalized(cb.dossier_markdown)
            with duckdb.connect(str(cb.db_path), read_only=True) as con:
                columns = text_columns(con, graph)
                for t in items:
                    evidence = gate_values(graph.retrieve(t['question'])['value_matches'], count_tokens,
                                           max_records=MAX_RECORDS, max_tokens=MAX_TOKENS)
                    literals = sql_literals(t.get('sql_code') or '')
                    misses = [lit for lit in literals if not exists(con, columns, lit)]
                    fixes = {lit: sorted({e['value'] for e in evidence if normalized(lit) and
                                          normalized(lit) in normalized(e['value'])}) for lit in misses}
                    rows.append({
                        'id': t['question_id'], 'business': biz, 'industry': BUSINESS_TO_INDUSTRY.get(biz, 'unknown'),
                        'evidence': evidence, 'evidence_tokens': count_tokens(json.dumps(evidence, ensure_ascii=False)) if evidence else 0,
                        'novel_values': sum(normalized(e['value']) not in dossier for e in evidence),
                        'literals': literals, 'lookup_misses': misses,
                        'fixable': {k: v for k, v in fixes.items() if v},
                        'ambiguous': any(len(v) > 1 for v in fixes.values()),
                    })
    return rows


def summarize(rows: list[dict], gold: dict, predictions: dict) -> dict:
    for r in rows:
        r['score'] = score_single_prediction(predictions.get(r['id']), gold[r['id']])[0]
    outcome = {1: 'correct', -1: 'wrong', 0: 'abstain'}

    def block(sel):
        return {'questions': len(sel), 'businesses': len({r['business'] for r in sel}),
                'industries': len({r['industry'] for r in sel}), 'ids': [r['id'] for r in sel]}

    report = {'n': len(rows), 'gate': {'max_records': MAX_RECORDS, 'max_tokens': MAX_TOKENS}}
    for score, name in outcome.items():
        sel = [r for r in rows if r['score'] == score]
        report[name] = {
            'n': len(sel),
            'exposed': sum(bool(r['evidence']) for r in sel),
            'exposed_with_novel_value': sum(r['novel_values'] > 0 for r in sel),
            'lookup_miss': block([r for r in sel if r['lookup_misses']]),
            'fixable': block([r for r in sel if r['fixable']]),
            'fixable_unambiguous': block([r for r in sel if r['fixable'] and not r['ambiguous']]),
        }
    tokens = sorted(r['evidence_tokens'] for r in rows if r['evidence'])
    report['evidence_tokens'] = {'exposed_questions': len(tokens),
                                 'mean': round(sum(tokens) / len(tokens), 1) if tokens else 0,
                                 'p95': tokens[int(0.95 * (len(tokens) - 1))] if tokens else 0}
    useful = report['wrong']['fixable'], report['abstain']['fixable']
    report['floor'] = {
        'useful_wrong_or_abstain': useful[0]['questions'] + useful[1]['questions'],
        'useful_businesses': len({r['business'] for r in rows if r['fixable'] and r['score'] != 1}),
        'useful_industries': len({r['industry'] for r in rows if r['fixable'] and r['score'] != 1}),
        'correct_controls_exposed': report['correct']['exposed'],
        'rule': '>=10 useful wrong/abstain contexts from >=3 businesses and >=2 industries, and >=10 exposed correct controls',
    }
    f = report['floor']
    f['verdict'] = ('GO' if f['useful_wrong_or_abstain'] >= 10 and f['useful_businesses'] >= 3
                    and f['useful_industries'] >= 2 and f['correct_controls_exposed'] >= 10 else 'NO-GO/INCONCLUSIVE')
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('run_dir', type=Path)
    parser.add_argument('--split', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--tokenizer', default='Qwen/Qwen3-14B')
    args = parser.parse_args()
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(args.tokenizer)
    rows = build_evidence(args.run_dir, args.split, lambda s: len(tok.encode(s, add_special_tokens=False)))
    sealed = json.dumps([{k: r[k] for k in ('id', 'evidence')} for r in rows], ensure_ascii=False, sort_keys=True)
    evidence_path = args.out.with_suffix('.evidence.jsonl')
    evidence_path.write_text('\n'.join(json.dumps(r, ensure_ascii=False) for r in rows) + '\n', encoding='utf-8')
    sha = hashlib.sha256(sealed.encode()).hexdigest()
    print(f'evidence sealed: {evidence_path} sha256={sha}', file=sys.stderr)
    jsonl = lambda p: [json.loads(x) for x in p.read_text(encoding='utf-8').splitlines() if x.strip()]
    gold = {a['id']: a for a in jsonl(args.split / 'answers.jsonl')}
    predictions = {r['id']: r for r in jsonl(args.run_dir / 'submission.jsonl')}
    report = {'run': str(args.run_dir), 'evidence_sha256': sha, **summarize(rows, gold, predictions)}
    args.out.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding='utf-8')
    print(json.dumps({k: v for k, v in report.items() if k not in ('correct', 'wrong', 'abstain')}, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()

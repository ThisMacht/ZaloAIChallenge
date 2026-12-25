"""Create a paired semantic_sql_audit research config from frozen sql_compact config.

No answers, data files, model access or GPU required. The input config is kept
unchanged; all model/token/question selections are reused exactly.

Usage:
  python scripts/build_semantic_audit_config.py \
    --baseline-config outputs/type_intent_configs/sql_compact.json \
    --output outputs/type_intent_configs/semantic_sql_audit.json
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path


def make_semantic_config(baseline: dict) -> dict:
    if baseline.get('mode') != 'sql_compact':
        raise ValueError('Expected an sql_compact baseline config')
    for required in ('name','model','revision','question_ids','selection'):
        if required not in baseline:
            raise ValueError('Missing baseline config key: '+required)
    if not baseline['question_ids'] or len(set(baseline['question_ids'])) != len(baseline['question_ids']):
        raise ValueError('Invalid or duplicated question selection')
    treatment = dict(baseline)
    treatment['mode'] = 'semantic_sql_audit'
    treatment['name'] = baseline['name'] + '-semantic-sql-audit'
    return treatment


def main() -> None:
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--baseline-config', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args=parser.parse_args()
    baseline=json.loads(args.baseline_config.read_text(encoding='utf-8'))
    treatment=make_semantic_config(baseline)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open('x',encoding='utf-8') as fp:
        json.dump(treatment, fp, ensure_ascii=False, indent=2)
        fp.write('\n')
    print(f'Wrote {args.output}: {len(treatment["question_ids"])} matched development questions')


if __name__ == '__main__':
    main()

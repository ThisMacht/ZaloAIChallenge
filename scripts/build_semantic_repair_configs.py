"""Construct matched Phase-2 and Phase-3 research configurations from one frozen baseline.

Copies a user-supplied development-only config; never reads references/labels.
The original baseline config is NOT modified or copied automatically.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

_MODES = ('semantic_sql_audit','semantic_sql_repair_shadow','semantic_sql_repair_guarded')


def build_configs(baseline: dict) -> dict[str, dict]:
    if baseline.get('mode') != 'sql_compact':
        raise ValueError('Expected an existing sql_compact baseline configuration')
    if not baseline.get('model') or not baseline.get('revision') or not baseline.get('question_ids'):
        raise ValueError('A pinned model, revision and selected development questions are required')
    if len(baseline['question_ids']) != len(set(baseline['question_ids'])):
        raise ValueError('Duplicate question IDs')
    return {mode: {**baseline,'name':f"{baseline['name']}-{mode}",'mode':mode}
            for mode in _MODES}


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--baseline',type=Path,required=True)
    parser.add_argument('--out-dir',type=Path,required=True)
    args=parser.parse_args()
    baseline=json.loads(args.baseline.read_text(encoding='utf-8'))
    configs=build_configs(baseline)
    args.out_dir.mkdir(parents=True,exist_ok=True)
    for mode,config in configs.items():
        path=args.out_dir/(mode+'.json')
        if path.exists():
            raise FileExistsError(f'Refusing to overwrite frozen config: {path}')
        path.write_text(json.dumps(config,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
        print(path)


if __name__=='__main__':main()

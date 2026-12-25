"""P7 corpus qualification: compare generator (compiled SQL) answers with an independent world oracle.

Synthetic data only; no real/protected labels, no model calls.
"""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path
import sys

if __package__ in (None, ''):
    sys.path[:0] = [str(Path(__file__).resolve().parents[1] / 'src'), str(Path(__file__).resolve().parents[1])]

from datamate.agent.executor import answers_equivalent
from datamate.synth.domain_generator import build_synth_corpus
from datamate.synth.world_oracle import WorldOracle


def audit(out: Path, businesses: int, seed: int) -> dict:
    corpus = build_synth_corpus(out, 'dataset/train/calendar.csv', num_businesses=businesses, base_seed=seed)
    rows, by_template = [], defaultdict(Counter)
    for biz in sorted((out / 'businesses').iterdir()):
        world = json.loads((biz / 'world.json').read_text())
        oracle = WorldOracle(world)
        questions = {json.loads(l)['id']: json.loads(l) for l in (biz / 'questions.jsonl').read_text().splitlines()}
        for line in (biz / 'answers.jsonl').read_text().splitlines():
            a = json.loads(line)
            template = a['id'].split(biz.name + '_', 1)[1]
            expected = oracle.answer(template, questions[a['id']]['as_of_date'])
            if expected is None:
                status = 'not_covered'
            elif expected['type'] == 'unanswerable' or a['type'] == 'unanswerable':
                status = 'agree' if expected['type'] == a['type'] else 'disagree'
            else:
                status = 'agree' if answers_equivalent({**expected, 'id': a['id']}, {**a}) else 'disagree'
            by_template[template][status] += 1
            rows.append(dict(id=a['id'], business=biz.name, domain=world['domain_key'], variant=world['spec']['variant_id'],
                             template=template, status=status, generator=a, oracle=expected))
    counts = Counter(r['status'] for r in rows)
    result = dict(samples=len(rows), businesses=businesses, seed=seed, status=dict(counts),
                  by_template={k: dict(v) for k, v in sorted(by_template.items())},
                  disagreements=[r for r in rows if r['status'] == 'disagree'][:40],
                  labels_read=0, model_calls=0, corpus=str(corpus),
                  limitation='Oracle shares rt formatting helpers; HR timesheet template not covered.')
    (out / 'oracle_audit.json').write_text(json.dumps(result, ensure_ascii=False, indent=1, default=str) + '\n')
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--businesses', type=int, default=20)
    parser.add_argument('--seed', type=int, default=20261115)
    args = parser.parse_args()
    r = audit(args.out, args.businesses, args.seed)
    print(json.dumps({k: r[k] for k in ('samples', 'status', 'by_template')}, indent=1))

"""Summarize admitted research runs without confusing smoke and screening sets."""

from __future__ import annotations

import argparse
from dataclasses import asdict
import hashlib
import json
from pathlib import Path
import random


def paired_cluster_delta(left: dict, right: dict, businesses: dict, *, draws=5000, seed=20261103) -> dict:
    """Bootstrap whole businesses, retaining question weighting and pairing."""
    if not left or left.keys()!=right.keys() or set(left)-businesses.keys():
        raise ValueError('Paired comparisons require the exact same nonempty question set')
    if draws<100:
        raise ValueError('At least 100 bootstrap draws are required')
    clusters={}
    for qid in sorted(left):
        if left[qid] not in {-1,0,1} or right[qid] not in {-1,0,1}:
            raise ValueError('PA outcomes must be -1, 0 or 1')
        clusters.setdefault(businesses[qid],[]).append(right[qid]-left[qid])
    stats=[(sum(values),len(values)) for _,values in sorted(clusters.items())]
    rng=random.Random(seed);deltas=[]
    for _ in range(draws):
        sample=rng.choices(stats,k=len(stats))
        deltas.append(sum(value for value,count in sample)/sum(count for value,count in sample))
    deltas.sort()
    transitions={}
    for qid in left:
        key=f'{left[qid]}->{right[qid]}'
        transitions[key]=transitions.get(key,0)+1
    return {'right_minus_left_pa':sum(right[qid]-left[qid] for qid in left)/len(left),
            'businesses':len(stats),'questions':len(left),'bootstrap_draws':draws,'seed':seed,
            'business_cluster_percentile_interval_95':[deltas[int(.025*(draws-1))],deltas[int(.975*(draws-1))]],
            'transitions':transitions,
            'caution':'Exploratory interval; few business clusters and repeated model selection limit inference. Not independent holdout evidence.'}


def compare(run_dir: Path, repository: Path, *, additional_run_dirs=()) -> dict:
    from datamate.eval_pa import score_single_prediction
    from datamate.splits import get_experiment_split
    allowed=set(get_experiment_split().development_businesses)
    questions={q['id']:q for q in map(json.loads,(repository/'dataset/train/questions.jsonl').read_text().splitlines()) if q['business_id'] in allowed}
    gold={q['id']:q for q in map(json.loads,(repository/'dataset/train/answers.jsonl').read_text().splitlines()) if q['id'] in questions}
    groups={};outcomes_by_run={};seen_runs=set()
    paths=sorted({p.resolve() for directory in [run_dir,*additional_run_dirs] for p in directory.glob('run_*.json')})
    for path in paths:
        if '.status.' in path.name:continue
        run=json.loads(path.read_text())
        if not all(run.get(key) is True for key in ['success','execution_verified','gpu_verified']):continue
        if run['run_id'] in seen_runs:continue
        evidence=run.get('metadata',{}).get('evidence')
        if not evidence or evidence.get('state')!='independently_scored':continue
        seen_runs.add(run['run_id'])
        root=Path(evidence['directory'])
        config=json.loads((root/'config.json').read_text())
        summary=json.loads((root/'summary.json').read_text())
        records=[json.loads(line) for line in (root/'submission.jsonl').read_text().splitlines() if line.strip()]
        key=hashlib.sha256('\n'.join(sorted(r['id'] for r in records)).encode()).hexdigest()
        diagnostics={'attempts':0,'errors':0,'token_limit_attempts':0,'wrong_type':0,'wrong_consensus':0}
        outcomes_by_run[run['run_id']]={r['id']:score_single_prediction(r,gold[r['id']])[0] for r in records}
        for record in records:
            trace=json.loads((root/'traces'/(record['id']+'.json')).read_text())
            outcome=score_single_prediction(record,gold[record['id']])[1]
            if outcome=='wrong' and record['type']!=gold[record['id']]['type']:diagnostics['wrong_type']+=1
            if outcome=='wrong' and trace['consensus_status'].startswith('consensus'):diagnostics['wrong_consensus']+=1
            for role in ['sql','pandas','auditor','planning']:
                for attempt in trace.get(role+'_attempts',[]):
                    diagnostics['attempts']+=1
                    diagnostics['errors']+=bool(attempt.get('error'))
                    diagnostics['token_limit_attempts']+=bool((attempt.get('generation') or {}).get('hit_token_limit'))
        row={'job':config['name'],'run_id':run['run_id'],'model':config['model'],'mode':config['mode'],
             'max_tokens':config['max_tokens'],'thinking':config.get('thinking',False),
             'inference_source_sha256':run.get('metadata',{}).get('inference_source_sha256'),
             'revision':config['revision'],
             'questions':len(records),'score':evidence['score'],'diagnostics':diagnostics,
             'elapsed_seconds':summary.get('elapsed_seconds') or summary.get('stacks',[{}])[0].get('elapsed_seconds'),
             'evidence_directory':str(root)}
        groups.setdefault(key,[]).append(row)
    comparisons=[]
    businesses={qid:q['business_id'] for qid,q in questions.items()}
    for rows in groups.values():
        for i,left in enumerate(rows):
            for right in rows[i+1:]:
                comparisons.append({'left':left['run_id'],'right':right['run_id'],
                    **paired_cluster_delta(outcomes_by_run[left['run_id']],outcomes_by_run[right['run_id']],businesses)})
    result={'groups':[{'question_set_sha256':key,'runs':rows} for key,rows in groups.items()],
            'paired_comparisons':comparisons,
            'interpretation':'Only admitted, trace-complete independently scored runs. Separate groups use different questions; budgets and modes are shown explicitly.'}
    (run_dir/'comparison.json').write_text(json.dumps(result,ensure_ascii=False,indent=2))
    return result


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('run_dir',type=Path)
    parser.add_argument('additional_run_dirs',type=Path,nargs='*')
    args=parser.parse_args()
    print(json.dumps(compare(args.run_dir,Path(__file__).resolve().parents[1],additional_run_dirs=args.additional_run_dirs),ensure_ascii=False,indent=2))

"""Label-free Phase-3 trace diagnostics (not a PA/accuracy estimator)."""

from __future__ import annotations

import argparse
from collections import Counter
import json
from pathlib import Path


def summarize_traces(traces: list[dict]) -> dict:
    counts=Counter();by_rule=Counter();reasons=Counter();seen=set();policy=set()
    for trace in traces:
        qid=trace['question_id']
        if qid in seen:raise ValueError('duplicate question_id')
        seen.add(qid)
        info=(trace.get('task_contract') or {}).get('semantic_repair_v1')
        if info is None:raise ValueError(f'Missing semantic_repair_v1 in {qid}')
        policy.add(info['policy']);counts['questions']+=1
        counts['eligible_or_budgeted']+=info['status'] in {'eligible','attempted','business_repair_budget_exhausted'}
        counts['attempted']+=bool(info.get('attempted'))
        counts['candidate_ok']+=info.get('candidate_ok') is True
        counts['candidate_changed']+=info.get('candidate_changed') is True
        counts['promoted']+=bool(info.get('promoted'))
        counts['skipped_by_budget']+=info.get('status')=='business_repair_budget_exhausted'
        for rule in info.get('eligible_rule_ids',[]):by_rule[rule]+=1
        reasons[info.get('promotion_reason') or 'missing']+=1
    return {'policy':sorted(policy),'counts':dict(counts),
            'by_eligible_risk':dict(sorted(by_rule.items())),
            'promotion_reasons':dict(sorted(reasons.items())),
            'warning':'Label-free diagnostics. An executed repair is not necessarily semantically correct; compare independently scored PA.'}


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--traces',type=Path,required=True)
    parser.add_argument('--output',type=Path)
    args=parser.parse_args()
    files=sorted(args.traces.glob('*.json'))
    if not files:raise ValueError('No JSON traces found')
    report=summarize_traces([json.loads(p.read_text(encoding='utf-8')) for p in files])
    out=json.dumps(report,ensure_ascii=False,indent=2)
    if args.output:
        if args.output.exists():raise FileExistsError(args.output)
        args.output.write_text(out+'\n',encoding='utf-8')
    print(out)


if __name__=='__main__':main()

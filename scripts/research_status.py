"""Read local run evidence without opening or disturbing GPU notebook sessions."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import re


def current_progress(path: Path) -> dict:
    progress={}
    if not path.exists():
        return progress
    with path.open() as stream:
        for line in stream:
            try:
                event=json.loads(line)
            except ValueError:
                continue
            if event.get('event')=='progress':
                progress.update({key:event[key] for key in ['timestamp','running','output_chars'] if key in event})
            if event.get('event')=='log':
                text=event.get('full_text',event.get('text',''))
                if isinstance(text,dict):
                    text=str(text.get('head',''))+'\n'+str(text.get('tail',''))
                matches=re.findall(r'"completed": (\d+), "total": (\d+)',text)
                if matches:
                    done,total=matches[-1]
                    progress.update(questions_completed=int(done),questions_total=int(total))
    return progress


def status(directory: Path) -> dict:
    report={'run_directory':str(directory),'slots':{},'admitted_results':[],'failures':[]}
    queue=directory/'parallel_queue.json'
    if queue.exists():
        for name,entry in json.loads(queue.read_text()).get('slots',{}).items():
            report['slots'][name]={**entry,**current_progress(directory/('run_'+entry['run_id']+'.jsonl'))}
            if report['slots'][name].get('running') is True and entry.get('state')=='starting':
                report['slots'][name]['state']='observing'
            training=directory/('run_'+entry['run_id']+'.training_progress.json')
            if training.exists():report['slots'][name]['training']=json.loads(training.read_text())
            evaluation=directory/('run_'+entry['run_id']+'.evaluation_progress.json')
            if evaluation.exists():
                report['slots'][name]['paired_evaluation']=json.loads(evaluation.read_text())
                # Mixed notebook stdout can interleave the two evaluations.
                report['slots'][name].pop('questions_completed',None)
                report['slots'][name].pop('questions_total',None)
    for path in sorted(directory.glob('run_*.json')):
        if '.status.' in path.name:
            continue
        run=json.loads(path.read_text())
        evidence=run.get('metadata',{}).get('evidence',{})
        if all(run.get(key) is True for key in ['success','execution_verified','gpu_verified']) and evidence.get('state')=='independently_scored':
            score=evidence['score']
            report['admitted_results'].append({'job':run['run_name'],'run_id':run['run_id'],
                **{key:score[key] for key in ['total','correct','wrong','abstain','pa_score']}})
        elif run.get('success') is False:
            report['failures'].append({'job':run.get('run_name'),'run_id':run['run_id'],
                'status':run.get('status'),'error':run.get('error')})
    return report


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('run_dirs',type=Path,nargs='+')
    args=parser.parse_args()
    print(json.dumps([status(directory) for directory in args.run_dirs],ensure_ascii=False,indent=2))

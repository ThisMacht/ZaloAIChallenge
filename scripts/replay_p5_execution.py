"""Label-free CPU qualification of threading on frozen, successful P5 programs."""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from functools import partial
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import platform
import sys
import time

if __package__ in (None, ''):
    sys.path[:0] = [str(Path(__file__).resolve().parents[1]), str(Path(__file__).resolve().parents[1]/'src')]

from datamate.agent import executor as sandbox
from datamate.agent.executor import PersistentSandboxPool
from scripts.analyze_p5_controller import record_equal
from scripts.p5_controller_study import sha, require
from scripts.research_benchmark import atomic_json


def _init_replay_worker(threads):
    sandbox._init_sandbox_worker()
    if threads is not None:
        # The connection factory changes only inside this isolated research worker.
        sandbox.duckdb.connect = partial(sandbox.duckdb.connect, config={'threads': threads})


class _ReplayPool(PersistentSandboxPool):
    def __init__(self, max_workers=4, *, duckdb_threads=None):
        require(duckdb_threads is None or (type(duckdb_threads) is int and duckdb_threads == 1),
                'CPU replay duckdb_threads must be None or integer 1')
        self.duckdb_threads = duckdb_threads
        super().__init__(max_workers=max_workers)

    def _new_pool(self):
        return ProcessPoolExecutor(max_workers=self.max_workers, mp_context=self._ctx,
            initializer=_init_replay_worker, initargs=(self.duckdb_threads,))


def load_cases(evidence, protocol):
    require(sha(evidence/'study.json') == protocol['source_study_sha256'], 'Frozen study changed')
    questions = {q['id']: q for q in json.loads((evidence/'study.json').read_text())['questions']
                 if q['business_id'] == protocol['input_business']}
    require(questions, 'No questions in the declared business')
    cases = {}
    for arm in protocol['arms']:
        root = evidence/'cells'/arm
        files = json.loads((root/'manifest.json').read_text())['files']
        for qid, q in questions.items():
            path = root/f'traces/{qid}.json'
            require(sha(path) == files[f'traces/{qid}.json']['sha256'], 'Frozen trace changed')
            trace = json.loads(path.read_text())
            require(all(trace[k] == q[k] for k in ('business_id', 'question', 'as_of_date'))
                    and trace['question_id'] == qid, 'Trace/question binding changed')
            candidates = (trace.get('task_contract') or {}).get('self_consistency_v1', {}).get('candidates', [trace])
            for index, candidate in enumerate(candidates):
                for stage, attempt in enumerate(candidate['sql_attempts']):
                    if attempt['error'] is not None or not attempt['record'] or not attempt['code']:
                        continue
                    key = (qid, q['as_of_date'], attempt['code'])
                    case = cases.setdefault(key, dict(question_id=qid, as_of_date=q['as_of_date'],
                        code=attempt['code'], code_sha256=hashlib.sha256(attempt['code'].encode()).hexdigest(), origins=[]))
                    case['origins'].append(dict(arm=arm, path=index, stage=stage, record=attempt['record']))
    return list(cases.values())


def replay(evidence, protocol_path, output):
    require(not output.exists(), 'Use a fresh immutable replay directory')
    require(os.environ.get('PYTHONHASHSEED') == '0', 'Use PYTHONHASHSEED=0 before starting the replay process')
    protocol = json.loads(protocol_path.read_text())
    require(protocol['gpu_launch_approved'] is False and protocol['design'] == dict(thread_settings=[None, 1],
            databases=2, fresh_pools_per_setting_per_database=2, pool_workers=4, timeout_seconds=10), 'CPU design differs')
    for arm, digest in protocol['databases'].items():
        require(sha(evidence/f'{arm}_{protocol["input_business"]}.duckdb') == digest, 'Original database changed')
    cases = load_cases(evidence, protocol)
    output.mkdir(parents=True)
    atomic_json(output/'cases.json', cases)
    runs, walls = {}, {'default': 0., 'one': 0.}
    for db_name in protocol['databases']:
        db = evidence/f'{db_name}_{protocol["input_business"]}.duckdb'
        for repeat in range(2):
            for threads, label in [(None, 'default'), (1, 'one')]:
                name = f'{db_name}_{repeat}_{label}'
                started = time.perf_counter()
                pool = _ReplayPool(max_workers=4, duckdb_threads=threads)
                try:
                    control = pool.execute("RESULT={'type':'number','answer':con.execute(\"SELECT current_setting('threads')\").fetchone()[0]}", db, 'q_setting', '2026-01-01')
                    require(control.ok and (threads is None or control.record['answer'] == 1), 'Requested setting not active')
                    def execute(case):
                        out = pool.execute(case['code'], db, case['question_id'], case['as_of_date'], timeout_s=10)
                        return dict(ok=out.ok, record=out.record, error=out.error, elapsed_ms=out.elapsed_ms)
                    with ThreadPoolExecutor(max_workers=4) as executor:
                        results = list(executor.map(execute, cases))
                finally:
                    pool.close()
                wall = time.perf_counter()-started; walls[label] += wall
                runs[name] = dict(label=label, db=db_name, repeat=repeat, wall_seconds=wall,
                                  observed_threads=control.record['answer'], results=results)
                atomic_json(output/(name+'.json'), runs[name])
                print(json.dumps(dict(run=name, cases=len(cases), errors=sum(not r['ok'] for r in results), seconds=wall)), flush=True)
    stats = {}
    for label in ['default', 'one']:
        selected = [r['results'] for r in runs.values() if r['label'] == label]
        failures = [dict(case=i, run=j, error=r['error']) for j, run in enumerate(selected) for i, r in enumerate(run) if not r['ok']]
        varies = [i for i, case in enumerate(cases) if any(not record_equal(selected[0][i]['record'], other[i]['record'], case['question_id']) for other in selected[1:])]
        stats[label] = dict(failures=failures, varying_cases=varies, wall_seconds=walls[label])
    for arm, digest in protocol['databases'].items():
        require(sha(evidence/f'{arm}_{protocol["input_business"]}.duckdb') == digest, 'Read-only replay mutated database')
    qualified = not stats['one']['failures'] and not stats['one']['varying_cases']
    report = dict(decision='CPU_CANDIDATE_QUALIFIED_PENDING_REVIEW' if qualified else 'CPU_CANDIDATE_UNQUALIFIED',
        original_P1_decision='BLOCKED', gpu_launch_approved=False, labels_read=0, model_calls=0,
        protocol_sha256=sha(protocol_path), cases_sha256=sha(output/'cases.json'), unique_programs=len(cases),
        original_successful_stages=sum(len(c['origins']) for c in cases), replay_executions=len(cases)*len(runs),
        runtime=dict(python=platform.python_version(), packages={n:importlib.metadata.version(n) for n in ['duckdb','pandas','numpy']}, pythonhashseed=os.environ['PYTHONHASHSEED']),
        stats=stats, cpu_wall_ratio_one_over_default=walls['one']/walls['default'],
        limits='Failure-local exposed CPU replay, not full610, semantic correctness, GPU admission or PA; no original record replaced.')
    atomic_json(output/'report.json', report)
    return report


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--evidence', type=Path, required=True)
    parser.add_argument('--protocol', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(replay(args.evidence, args.protocol, args.out), indent=2))

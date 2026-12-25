"""Score a run against train answers with per-category diagnostics and an optional paired baseline.

    uv run python scripts/eval_report.py RUN_DIR [--baseline BASELINE_DIR] [--out report.json]

RUN_DIR holds `submission.jsonl` and/or trace JSON files (in RUN_DIR or RUN_DIR/traces).
"""

from __future__ import annotations

import argparse
import json
import re
import statistics
import sys
import unicodedata
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))
from compare_research_runs import paired_cluster_delta  # noqa: E402
from datamate.eval_pa import score_single_prediction  # noqa: E402
from datamate.splits import BUSINESS_TO_INDUSTRY, get_experiment_split  # noqa: E402

from datamate.agent.question_categories import CATEGORIES, categorize, normalize


def _jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding='utf-8').splitlines() if line.strip()]


def load_run(run_dir: Path) -> tuple[dict[str, dict | None], dict[str, dict]]:
    trace_dir = run_dir / 'traces' if (run_dir / 'traces').is_dir() else run_dir
    traces = {}
    for path in trace_dir.glob('q_*.json'):
        trace = json.loads(path.read_text(encoding='utf-8'))
        traces[trace.get('question_id', path.stem)] = trace
    if (run_dir / 'submission.jsonl').exists():
        predictions = {r['id']: r for r in _jsonl(run_dir / 'submission.jsonl') if isinstance(r, dict) and 'id' in r}
    else:
        predictions = {qid: t.get('final_record') or t.get('final_answer') for qid, t in traces.items()}
    if not predictions:
        raise ValueError(f'No predictions found in {run_dir}')
    return predictions, traces


def _candidates(trace: dict) -> list[dict]:
    return [v for k, v in trace.items()
            if k.endswith('_record') and k != 'final_record' and isinstance(v, dict)]


def _bucket(rows: list[dict]) -> dict:
    n = len(rows)
    correct = sum(r['score'] == 1 for r in rows)
    wrong = sum(r['score'] == -1 for r in rows)
    return {'n': n, 'correct': correct, 'wrong': wrong, 'abstain': n - correct - wrong,
            'pa': round((correct - wrong) / n, 4) if n else 0.0}


def _group(rows: list[dict], key: str) -> dict:
    groups: dict[str, list[dict]] = {}
    for row in rows:
        groups.setdefault(row[key], []).append(row)
    return {name: _bucket(items) for name, items in sorted(groups.items(), key=lambda kv: -len(kv[1]))}


def score_run(predictions: dict, traces: dict, questions: dict, gold: dict) -> list[dict]:
    rows = []
    for qid, pred in predictions.items():
        if qid not in gold:
            raise ValueError(f'{qid} has no train answer; this report only scores labelled train questions')
        ref, question, trace = gold[qid], questions[qid], traces.get(qid)
        score, _ = score_single_prediction(pred, ref)
        pred_type = (pred or {}).get('type') or 'abstain'
        candidates = _candidates(trace) if trace else []
        rows.append({
            'id': qid, 'business': question['business_id'],
            'industry': BUSINESS_TO_INDUSTRY.get(question['business_id'], 'unknown'),
            'category': categorize(question['question']), 'gold_type': ref['type'], 'pred_type': pred_type,
            'score': score,
            'oracle': score == 1 or any(score_single_prediction(c, ref)[0] == 1 for c in candidates),
            'has_candidates': bool(candidates),
            'consensus': bool(trace) and str(trace.get('consensus_status', '')).startswith('consensus'),
            'elapsed_s': trace['elapsed_ms'] / 1000 if trace and trace.get('elapsed_ms') else None,
        })
    return rows


def diagnostics(rows: list[dict]) -> dict:
    wrong = [r for r in rows if r['score'] == -1]
    traced = [r for r in rows if r['has_candidates']]
    elapsed = sorted(r['elapsed_s'] for r in rows if r['elapsed_s'] is not None)
    attempted = [r for r in rows if r['score'] != 0]
    return {
        'accuracy': round(sum(r['score'] == 1 for r in rows) / len(rows), 4),
        'attempted_accuracy': round(sum(r['score'] == 1 for r in attempted) / len(attempted), 4) if attempted else None,
        'oracle_any_candidate_correct': sum(r['oracle'] for r in traced) if traced else None,
        'selection_loss': sum(r['oracle'] and r['score'] != 1 for r in traced) if traced else None,
        'wrong_consensus': sum(r['consensus'] for r in wrong),
        'wrong_type': sum(r['pred_type'] != r['gold_type'] for r in wrong),
        'false_unanswerable': sum(r['pred_type'] == 'unanswerable' for r in wrong),
        'answered_unanswerable': sum(r['gold_type'] == 'unanswerable' for r in wrong),
        'mean_elapsed_s': round(statistics.mean(elapsed), 2) if elapsed else None,
        'p95_elapsed_s': round(elapsed[int(0.95 * (len(elapsed) - 1))], 2) if elapsed else None,
    }


def compare(rows: list[dict], base_rows: list[dict], businesses: dict) -> dict:
    new = {r['id']: r['score'] for r in rows}
    old = {r['id']: r['score'] for r in base_rows}
    if new.keys() != old.keys():
        raise ValueError('Run and baseline must cover the exact same question IDs')
    result = paired_cluster_delta(old, new, businesses)
    by_category = {}
    for name in {r['category'] for r in rows}:
        ids = [r['id'] for r in rows if r['category'] == name]
        by_category[name] = {'n': len(ids), 'delta_pa': round(sum(new[i] - old[i] for i in ids) / len(ids), 4)}
    regressions = sorted(n for n, v in by_category.items() if v['n'] >= 10 and v['delta_pa'] < -0.05)
    result['by_category'] = dict(sorted(by_category.items(), key=lambda kv: kv[1]['delta_pa']))
    result['regressed_categories'] = regressions
    result['correct_to_wrong'] = result['transitions'].get('1->-1', 0)
    result['correct_to_abstain'] = result['transitions'].get('1->0', 0)
    ci_low = result['business_cluster_percentile_interval_95'][0]
    result['verdict'] = ('keep' if result['right_minus_left_pa'] > 0 and ci_low >= -0.01 and not regressions
                         else 'reject')
    return result


def public_weighted_pa(rows: list[dict], target: Path = ROOT / 'dataset/public_test/questions.jsonl') -> float | None:
    """Re-weight per-category PA to the public test category mix (categories absent from the run are dropped)."""
    if not target.exists():
        return None
    weights: dict[str, int] = {}
    for q in _jsonl(target):
        name = categorize(q['question'])
        weights[name] = weights.get(name, 0) + 1
    by_category = _group(rows, 'category')
    covered = {name: w for name, w in weights.items() if name in by_category}
    total = sum(covered.values())
    return round(sum(by_category[name]['pa'] * w for name, w in covered.items()) / total, 4) if total else None


def build_report(run_dir: Path, baseline_dir: Path | None = None, split: Path = ROOT / 'dataset/train') -> dict:
    questions = {q['id']: q for q in _jsonl(split / 'questions.jsonl')}
    gold = {a['id']: a for a in _jsonl(split / 'answers.jsonl')}
    rows = score_run(*load_run(run_dir), questions, gold)
    policy = get_experiment_split()
    protected = set(policy.calibration_businesses) | set(policy.holdout_businesses)
    report = {
        'run': str(run_dir), 'overall': _bucket(rows), 'public_weighted_pa': public_weighted_pa(rows),
        'diagnostics': diagnostics(rows),
        'by_category': _group(rows, 'category'), 'by_gold_type': _group(rows, 'gold_type'),
        'by_industry': _group(rows, 'industry'), 'by_business': _group(rows, 'business'),
        'protected_businesses_scored': sorted({r['business'] for r in rows} & protected),
    }
    if baseline_dir:
        base_rows = score_run(*load_run(baseline_dir), questions, gold)
        report['vs_baseline'] = {'baseline': str(baseline_dir), **compare(
            rows, base_rows, {r['id']: r['business'] for r in rows})}
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('run_dir', type=Path)
    parser.add_argument('--baseline', type=Path)
    parser.add_argument('--split', type=Path, default=ROOT / 'dataset/train')
    parser.add_argument('--out', type=Path)
    args = parser.parse_args()
    report = build_report(args.run_dir, args.baseline, args.split)
    text = json.dumps(report, ensure_ascii=False, indent=2)
    if args.out:
        args.out.write_text(text, encoding='utf-8')
    print(text)
    if report['protected_businesses_scored']:
        print('WARNING: calibration/holdout businesses were scored; do not use this run for model selection.',
              file=sys.stderr)


if __name__ == '__main__':
    main()

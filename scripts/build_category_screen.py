"""Freeze a label-free, category-stratified development screen (no answers are read).

    uv run python scripts/build_category_screen.py --out docs/research/screen_600.json
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))
from eval_report import categorize  # noqa: E402
from datamate.splits import get_experiment_split  # noqa: E402

SEED = 'datamate-category-screen-20261107-v1'


def _sha(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()


def build_screen(questions_path: Path, per_category: int = 60, exclude: set[str] = frozenset()) -> dict:
    policy = get_experiment_split()
    allowed = set(policy.development_businesses)
    questions = [json.loads(line) for line in questions_path.read_text(encoding='utf-8').splitlines() if line.strip()]
    by_category: dict[str, dict[str, list[dict]]] = {}
    for q in questions:
        if q['business_id'] in allowed and q['id'] not in exclude:
            by_category.setdefault(categorize(q['question']), {}).setdefault(q['business_id'], []).append(q)
    selected = []
    for category in sorted(by_category):
        queues = [sorted(items, key=lambda q: _sha(f"{SEED}\0{q['id']}"))
                  for _, items in sorted(by_category[category].items())]
        picked, row = [], 0
        while len(picked) < per_category and any(row < len(queue) for queue in queues):
            picked += [queue[row] for queue in queues if row < len(queue)][:per_category - len(picked)]
            row += 1
        selected += [{'id': q['id'], 'business_id': q['business_id'], 'category': category,
                      'question_sha256': _sha(q['question'])} for q in picked]
    return {
        'protocol': policy.protocol,
        'created_at': datetime.now(timezone.utc).isoformat(),
        'selection': f'Per question category (scripts/eval_report.py categorize), at most {per_category}; '
                     'round-robin over development businesses in SHA256(seed + NUL + question_id) order. '
                     'No answer file read. Category-stratified, not natural weighting: compare runs with '
                     'paired deltas and public_weighted_pa, not raw PA against the leaderboard.',
        'seed': SEED,
        'questions_source': str(questions_path.relative_to(ROOT)) if questions_path.is_relative_to(ROOT) else str(questions_path),
        'questions_sha256': hashlib.sha256(questions_path.read_bytes()).hexdigest(),
        'count': len(selected),
        'questions': selected,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--questions', type=Path, default=ROOT / 'dataset/train/questions.jsonl')
    parser.add_argument('--per-category', type=int, default=60)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--exclude', type=Path, nargs='*', default=[], help='Screens whose question IDs are left out')
    args = parser.parse_args()
    if args.out.exists():
        raise SystemExit(f'Refusing to overwrite frozen screen {args.out}')
    exclude = {q['id'] for path in args.exclude for q in json.loads(path.read_text(encoding='utf-8'))['questions']}
    screen = build_screen(args.questions, args.per_category, exclude)
    args.out.write_text(json.dumps(screen, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    print(f"{screen['count']} questions -> {args.out}")


if __name__ == '__main__':
    main()

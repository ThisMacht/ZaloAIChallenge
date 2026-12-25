"""Summarize Phase 2 audit-only SQL findings from locally stored JSON traces.

No gold answers, model weights, competition data or network required.
Usage: python scripts/report_semantic_audit.py --traces outputs/.../traces
"""

from __future__ import annotations

import argparse
from collections import Counter
import json
from pathlib import Path
from typing import Any


def summarize_traces(traces: list[dict[str, Any]]) -> dict[str, Any]:
    ids: set[str] = set()
    findings = Counter()
    parse_status = Counter()
    missing = flagged = scanned = dynamic = omitted = probe_failures = 0
    by_business: dict[str, dict[str, int]] = {}
    for trace in traces:
        qid = trace.get('question_id')
        if not isinstance(qid, str) or not qid or qid in ids:
            raise ValueError('Missing or duplicate question_id in trace set')
        ids.add(qid)
        business = str(trace.get('business_id') or 'unknown')
        bucket = by_business.setdefault(business, {'questions': 0, 'flagged_questions': 0})
        bucket['questions'] += 1
        data = (trace.get('task_contract') or {}).get('semantic_audit_v1')
        if not isinstance(data, dict):
            missing += 1
            continue
        parse_status[str(data.get('python_parse_status'))] += 1
        scanned += int(data.get('analyzed_sql_count', 0))
        dynamic += int(data.get('dynamic_or_unsupported_sql_calls', 0))
        omitted += int(data.get('omitted_sql_count', 0))
        probe_failures += len(data.get('probe_errors') or [])
        flags = data.get('findings') or []
        if flags:
            flagged += 1
            bucket['flagged_questions'] += 1
        for item in flags:
            findings[str(item['rule_id'])] += 1
    return {
        'policy': 'audit_only', 'questions': len(ids),
        'questions_missing_audit': missing,
        'questions_flagged': flagged,
        'findings_by_rule': dict(sorted(findings.items())),
        'sql_statements_inspected': scanned,
        'unsupported_or_dynamic_sql_calls': dynamic,
        'sql_statements_omitted_by_cap': omitted,
        'probe_failures': probe_failures,
        'python_parse_status': dict(sorted(parse_status.items())),
        'by_business': dict(sorted(by_business.items())),
        'interpretation': ('Warnings are not proof of incorrectness. Zero warnings do not imply a correct answer; '
                           'audit does not modify predictions or perform repairs.'),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--traces', type=Path, required=True)
    parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    paths = sorted(args.traces.glob('*.json'))
    if not paths:
        parser.error('No trace JSON files found at ' + str(args.traces))
    report = summarize_traces([json.loads(p.read_text(encoding='utf-8')) for p in paths])
    serialized = json.dumps(report, ensure_ascii=False, indent=2)
    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(serialized + '\n', encoding='utf-8')
    print(serialized)


if __name__ == '__main__':
    main()

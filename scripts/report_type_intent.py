"""Summarize DataMate type-intent traces WITHOUT consulting answer labels.

Example:
    uv run python scripts/report_type_intent.py \
        --traces outputs/typed_sql_audit/traces \
        --output outputs/typed_sql_audit/type_intent_report.json

Intended for CPU-side diagnostics after a GPU inference run. The report only
measures type agreement, not true prediction correctness or Penalized Accuracy.
"""

from __future__ import annotations

import argparse
from collections import Counter
import json
from pathlib import Path
from typing import Any

PASSTHROUGH_TYPES = frozenset({"abstain", "unanswerable"})


def _record_type(record: Any) -> str | None:
    if not isinstance(record, dict):
        return None
    value = record.get("type")
    return value if isinstance(value, str) else None


def summarize_traces(traces: list[dict[str, Any]]) -> dict[str, Any]:
    """Aggregate planner/candidate disagreement and repair outcomes.

    A type disagreement is NOT necessarily a wrong answer: the planner may be
    wrong. This function deliberately avoids using gold labels.
    """
    outcomes: Counter[str] = Counter()
    predicted_types: Counter[str] = Counter()
    first_candidate_types: Counter[str] = Counter()
    status: Counter[str] = Counter()
    calls = Counter()
    seen_ids: set[str] = set()

    for trace in traces:
        qid = trace.get("question_id")
        if not isinstance(qid, str) or not qid or qid in seen_ids:
            raise ValueError(f"Missing or duplicate question_id: {qid!r}")
        seen_ids.add(qid)
        policy = trace.get("task_contract") or {}
        intent = policy.get("intended_answer_type")
        if not isinstance(intent, str):
            intent = None
        attempts = trace.get("sql_attempts") or []
        initial = _record_type(attempts[0].get("record")) if attempts else None
        final_candidate = _record_type(trace.get("sql_record"))
        submitted = _record_type(trace.get("final_record"))
        predicted_types[intent or "<unparsed>"] += 1
        first_candidate_types[initial or "<no-record>"] += 1
        status[str(trace.get("consensus_status", "<missing>"))] += 1
        calls["planning"] += len(trace.get("planning_attempts") or [])
        calls["sql"] += len(attempts)
        calls["pandas"] += len(trace.get("pandas_attempts") or [])
        calls["auditor"] += len(trace.get("auditor_attempts") or [])
        if submitted == "abstain":
            outcomes["submitted_abstain"] += 1
        if intent is None:
            outcomes["unparsed_intent"] += 1
        elif initial is None:
            outcomes["no_initial_candidate"] += 1
        elif initial in PASSTHROUGH_TYPES:
            outcomes["answerability_bypass_initial"] += 1
        elif initial != intent:
            outcomes["initial_disagreement"] += 1
            if final_candidate == intent:
                outcomes["resolved_type_after_repair"] += 1
            elif submitted == "abstain":
                outcomes["abstained_after_disagreement"] += 1
        else:
            outcomes["initial_agreement"] += 1
        if intent and final_candidate and final_candidate not in PASSTHROUGH_TYPES:
            if final_candidate == intent:
                outcomes["final_candidate_agreement"] += 1
            else:
                outcomes["final_candidate_disagreement"] += 1
        if len(attempts) > 1:
            outcomes["questions_with_sql_repair"] += 1

    return {
        "question_count": len(traces),
        "caution": "Disagreement with predicted type is not a measured error without independent reference labels.",
        "outcomes": dict(sorted(outcomes.items())),
        "predicted_types": dict(sorted(predicted_types.items())),
        "initial_candidate_types": dict(sorted(first_candidate_types.items())),
        "consensus_status": dict(sorted(status.items())),
        "generation_calls": dict(sorted(calls.items())),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--traces", required=True, type=Path, help="Directory of per-question JSON traces")
    parser.add_argument("--output", type=Path, help="Optional output JSON report")
    args = parser.parse_args()
    paths = sorted(args.traces.glob("*.json"))
    if not paths:
        raise SystemExit(f"No JSON traces found under {args.traces}")
    traces = [json.loads(path.read_text(encoding="utf-8")) for path in paths]
    report = summarize_traces(traces)
    serialized = json.dumps(report, ensure_ascii=False, indent=2) + "\n"
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(serialized, encoding="utf-8")
    print(serialized, end="")


if __name__ == "__main__":
    main()

"""Audit development predictions and candidate coverage against organizer labels."""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path

from datamate.eval_pa import score_single_prediction
from datamate.splits import get_experiment_split


def audit(evidence: Path, split: Path) -> dict:
    questions = {q["id"]: q for q in map(json.loads, (split / "questions.jsonl").read_text().splitlines())}
    records = [json.loads(line) for line in (evidence / "submission.jsonl").read_text().splitlines() if line.strip()]
    allowed = set(get_experiment_split().development_businesses)
    if len({r["id"] for r in records}) != len(records) or any(questions[r["id"]]["business_id"] not in allowed for r in records):
        raise ValueError("Audit requires unique development question IDs")
    ids = {r["id"] for r in records}
    gold = {a["id"]: a for a in map(json.loads, (split / "answers.jsonl").read_text().splitlines()) if a["id"] in ids}
    totals = Counter()
    businesses = defaultdict(Counter)
    errors = Counter()
    failures = []
    for record in records:
        qid = record["id"]
        question = questions[qid]
        trace = json.loads((evidence / "traces" / (qid + ".json")).read_text())
        if trace["question_id"] != qid or trace["business_id"] != question["business_id"] or trace["final_record"] != record:
            raise ValueError("Trace does not match its prediction")
        outcome = score_single_prediction(record, gold[qid])[1]
        totals[outcome] += 1
        businesses[question["business_id"]][outcome] += 1
        candidate_correct = False
        for role in ("sql", "pandas", "auditor", "planning"):
            for attempt in trace.get(role + "_attempts", []):
                totals["attempts"] += 1
                if attempt.get("error"):
                    totals["execution_errors"] += 1
                    errors[str(attempt["error"]).splitlines()[-1][:200]] += 1
                candidate = attempt.get("record")
                if candidate:
                    candidate_correct |= score_single_prediction(candidate, gold[qid])[1] == "correct"
        totals["any_candidate_correct"] += candidate_correct
        businesses[question["business_id"]]["any_candidate_correct"] += candidate_correct
        if outcome == "wrong":
            wrong_type = record["type"] != gold[qid]["type"]
            totals["wrong_type"] += wrong_type
            failures.append({"id": qid, "business_id": question["business_id"], "question": question["question"],
                             "prediction": record, "gold": gold[qid], "correct_candidate_exists": candidate_correct,
                             "wrong_type": wrong_type})
    return {
        "scope": "Organizer training data, development businesses only; exploratory error analysis",
        "evidence_directory": str(evidence.resolve()),
        "prediction_sha256": hashlib.sha256((evidence / "submission.jsonl").read_bytes()).hexdigest(),
        "questions": len(records), "pa": (totals["correct"] - totals["wrong"]) / len(records),
        "counts": dict(totals), "businesses": {b: dict(c) for b, c in sorted(businesses.items())},
        "common_execution_errors": errors.most_common(20), "wrong_predictions": failures,
        "interpretation": "Candidate coverage is a diagnostic upper bound on selection of these candidates, not a deployable score.",
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("evidence", type=Path)
    parser.add_argument("--split", type=Path, default=Path("dataset/train"))
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    result = audit(args.evidence, args.split)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({k: result[k] for k in ("questions", "pa", "counts")}, indent=2))

"""Audit-only answer-type experiment for the DataMate SQL baseline.

Runs the existing TypedSQLOrchestrator's planning call but deliberately keeps
SQL generation, execution validation, repair triggers, and final submission
unchanged by the *predicted* answer type.

This is a diagnostic, not a correctness guarantee. It is useful for measuring
whether a type-enforcement gate would reject otherwise plausible candidates.
"""

from __future__ import annotations

from datamate.agent.typed_path import TypedSQLOrchestrator

_PASSTHROUGH_TYPES = frozenset({"unanswerable", "abstain"})


class TypedSQLAuditOrchestrator(TypedSQLOrchestrator):
    """Record a separate intent prediction without enforcing or hinting it.

    The normal TypedSQLOrchestrator is still the opt-in enforcement treatment.
    This audit mode is also opt-in and costs one extra model generation per
    question, capped at 128 output tokens, so it is NOT a zero-cost baseline.
    """

    def augment_question_prompt(self, compiled_biz, question, prompt):
        # Never put the planner's prediction into the SQL-generation prompt.
        # This makes type-audit useful as a non-interventional diagnostic.
        return prompt

    def validate_outcome(self, outcome, question):
        # Never trigger an extra repair or suppress a candidate based on the
        # planner's type prediction. Runtime errors still follow the ordinary
        # CompactSQLOrchestrator repair path.
        return outcome

    def solve_business_questions(self, compiled_biz, rulebook_text, calendar, questions):
        traces = super().solve_business_questions(
            compiled_biz, rulebook_text, calendar, questions
        )
        for trace in traces:
            info = dict(trace.task_contract or {})
            predicted = info.get("intended_answer_type")
            candidate = (
                trace.sql_record.get("type")
                if isinstance(trace.sql_record, dict)
                else None
            )
            final_type = (
                trace.final_record.get("type")
                if isinstance(trace.final_record, dict)
                else None
            )
            mismatch = (
                predicted is not None
                and candidate is not None
                and candidate not in _PASSTHROUGH_TYPES
                and candidate != predicted
            )
            if predicted is None:
                outcome = "unparsed_intent"
            elif candidate is None:
                outcome = "no_executable_candidate"
            elif candidate in _PASSTHROUGH_TYPES:
                outcome = "answerability_bypass"
            elif mismatch:
                outcome = "type_disagreement"
            else:
                outcome = "type_agreement"
            info.update(
                {
                    "intent_policy": "audit_only",
                    "planner_hint_in_sql_prompt": False,
                    "type_disagreement": bool(mismatch),
                    "candidate_answer_type": candidate,
                    "final_answer_type": final_type,
                    "type_audit_outcome": outcome,
                }
            )
            trace.task_contract = info
        return traces

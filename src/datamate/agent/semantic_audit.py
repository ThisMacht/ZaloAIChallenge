"""Opt-in, non-interventional semantic SQL audit for development experiments.

All generated answers, repair decisions, prompts and backend calls are exactly
those of CompactSQLOrchestrator. The post-execution audit only writes metadata
in QuestionTrace.task_contract['semantic_audit_v1'].
"""

from __future__ import annotations

from datamate.agent.semantic_verifier import DuckDBEvidenceProbe, audit_semantics
from datamate.agent.single_path import CompactSQLOrchestrator


class SemanticSQLAuditOrchestrator(CompactSQLOrchestrator):
    """Use existing SQL execution, then inspect static SQL and bounded DB samples.

    Findings are warnings, *never* reasons to repair, abstain or modify answers.
    This mode intentionally requires no additional LLM generations.
    """

    def solve_business_questions(self, compiled_biz, rulebook_text, calendar, questions):
        traces = super().solve_business_questions(compiled_biz, rulebook_text, calendar, questions)
        if not traces:
            return traces
        by_id = {q['id']: q for q in questions}
        if len(by_id) != len(questions):
            raise ValueError('Duplicate question IDs are not supported by semantic audit')
        probe = DuckDBEvidenceProbe(compiled_biz.db_path)
        for trace in traces:
            question = by_id[trace.question_id]
            findings = audit_semantics(
                code=trace.sql_code,
                question=question['question'],
                as_of_date=question['as_of_date'],
                tables=compiled_biz.tables,
                probe=probe,
            )
            metadata = dict(trace.task_contract or {})
            metadata['semantic_audit_v1'] = findings
            trace.task_contract = metadata
        return traces

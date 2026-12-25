"""Phase-3 adaptive SQL semantic-repair experiment (strictly opt-in).

Shadow mode always preserves baseline output. Guarded mode promotes only a
narrow COUNT(DISTINCT order key) rewrite whose count is independently checked.
Phase-2 warnings are hypotheses, NOT certified logical contradictions.

At most one extra batched LLM generation and one SQL execution per eligible
question. No repair cascade and no inference changes to the normal CLI.
"""

from __future__ import annotations

import json
import re
import time
from typing import Any

from datamate.agent.orchestrator import _attempt_record, log_progress
from datamate.agent.prompts import build_question_prompt
from datamate.agent.semantic_audit import SemanticSQLAuditOrchestrator
from datamate.agent.semantic_promotion import verify_order_count_promotion
from datamate.agent.semantic_verifier import DuckDBEvidenceProbe, audit_semantics

_REPAIRABLE_RISKS = frozenset({
    'possible_line_count_instead_of_orders',
    'possible_join_sum_multiplication',
})


def _safe_feedback(trace, audit: dict[str, Any]) -> str:
    findings = [f for f in audit.get('findings', []) if f.get('rule_id') in _REPAIRABLE_RISKS]
    return (
        'An independent read-only data inspection found a POSSIBLE semantic risk. '
        'This is not a correctness verdict; the original may be correct. '
        'Review the active rulebook, business schema, entity grain and the question. '
        'Propose a full replacement Python program assigning RESULT. '
        'Do not invent missing data; do not change answer types without justification. '
        'For counting orders, distinguish order rows from item rows. '
        'For joined sums, check whether joining multiplies the intended metric. '
        'If the original is correct, you may reproduce it. Return only a Python code block.\n'
        'Original code:\n```python\n' + str(trace.sql_code) + '\n```\n'
        'Original answer: ' + json.dumps(trace.sql_record, ensure_ascii=False) + '\n'
        'Potential risk evidence: ' + json.dumps(findings, ensure_ascii=False)
    )


class SemanticSQLRepairOrchestrator(SemanticSQLAuditOrchestrator):
    """Selectable shadow/guarded branch. Defaults to shadow-only behavior.

    Both policies preserve the pre-existing execution-repair limit; this is at
    most one *additional* semantic review per eligible question. Business cap
    limits extra calls, never baseline inference.
    """

    def __init__(self, *args, semantic_repair_policy: str = 'shadow',
                 max_semantic_repairs_per_business: int = 16, **kwargs):
        if semantic_repair_policy not in {'shadow', 'guarded'}:
            raise ValueError('semantic_repair_policy must be shadow or guarded')
        if not (0 <= max_semantic_repairs_per_business <= 128):
            raise ValueError('Invalid per-business semantic-repair budget')
        super().__init__(*args, **kwargs)
        self.semantic_repair_policy = semantic_repair_policy
        self.max_semantic_repairs_per_business = max_semantic_repairs_per_business

    @staticmethod
    def _finalize_batch_elapsed(traces, started: float) -> None:
        # Match SinglePathOrchestrator's amortized wall-clock per question,
        # including all semantic audit, repair generation, proof and execution.
        if traces:
            elapsed = (time.perf_counter() - started) * 1000 / len(traces)
            for trace in traces:
                trace.elapsed_ms = elapsed

    def solve_business_questions(self, compiled_biz, rulebook_text, calendar, questions):
        batch_started = time.perf_counter()
        traces = super().solve_business_questions(compiled_biz, rulebook_text, calendar, questions)
        if not traces:
            return traces
        by_id = {q['id']: q for q in questions}
        if len(by_id) != len(questions):
            raise ValueError('Duplicate question IDs are not supported by semantic repair')
        selected = []
        for trace in traces:
            audit = (trace.task_contract or {}).get('semantic_audit_v1', {})
            reasons = [f.get('rule_id') for f in audit.get('findings', [])]
            supported = [item for item in reasons if item in _REPAIRABLE_RISKS]
            eligible = (
                bool(supported) and audit.get('python_parse_status') == 'parsed'
                and not audit.get('probe_errors') and not audit.get('dynamic_or_unsupported_sql_calls')
                and not audit.get('omitted_sql_count') and bool(trace.sql_record)
                and trace.final_record.get('type') not in {'abstain', 'unanswerable'}
            )
            status = 'eligible' if eligible else 'not_eligible'
            if eligible and len(selected) >= self.max_semantic_repairs_per_business:
                eligible = False
                status = 'business_repair_budget_exhausted'
            data = {'policy': self.semantic_repair_policy, 'status': status,
                    'attempted': False, 'promoted': False,
                    'candidate_ok': None, 'candidate_changed': None,
                    'eligible_rule_ids': supported,
                    'max_extra_generations_per_question': 1,
                    'promotion_reason': 'not_attempted'}
            trace.task_contract = {**(trace.task_contract or {}), 'semantic_repair_v1': data}
            if eligible:
                selected.append(trace)

        if not selected:
            self._finalize_batch_elapsed(traces, batch_started)
            return traces
        repair_started = time.perf_counter()
        prefix = self.build_prefix(compiled_biz, rulebook_text)
        convs = []
        for trace in selected:
            q = by_id[trace.question_id]
            original_prompt = build_question_prompt(
                q, calendar=calendar, rulebook_text=rulebook_text, global_min_date=compiled_biz.global_min_date,
                global_max_date=compiled_biz.global_max_date)
            raw = trace.sql_attempts[-1].get('raw_output') if trace.sql_attempts else None
            assistant_content = raw if raw else f'```python\n{trace.sql_code}\n```'
            convs.append([
                {'role': 'system', 'content': prefix},
                {'role': 'user', 'content': original_prompt},
                {'role': 'assistant', 'content': assistant_content},
                {'role': 'user', 'content': _safe_feedback(trace,
                    trace.task_contract['semantic_audit_v1'])},
            ])
        log_progress("semantic_repair generate", [by_id[trace.question_id] for trace in selected])
        raw_outputs = self.backend.generate_batch(
            convs, role='sql', max_tokens=self.max_gen_tokens)
        if len(raw_outputs) != len(selected):
            raise ValueError('Semantic-repair generation count differs from selected questions')
        generation_metadata = list(getattr(self.backend, 'last_generation_metadata', []) or [])
        probe = DuckDBEvidenceProbe(compiled_biz.db_path)
        for index, (trace, raw) in enumerate(zip(selected, raw_outputs)):
            q = by_id[trace.question_id]
            log_progress("semantic_repair execute", [q])
            code = self.extract_code(raw)
            outcome = self.pool.execute(
                code=code, db_path=compiled_biz.db_path,
                question_id=q['id'], as_of_date=q['as_of_date'],
                timeout_s=self.script_timeout_s)
            attempt = _attempt_record(raw, outcome,
                generation_metadata[index] if index < len(generation_metadata) else None)
            attempt['phase'] = 'semantic_repair_v1'
            trace.sql_attempts.append(attempt)
            candidate_audit = audit_semantics(
                code=code, question=q['question'], as_of_date=q['as_of_date'],
                tables=compiled_biz.tables, probe=probe)
            info = trace.task_contract['semantic_repair_v1']
            info.update({'status': 'attempted', 'attempted': True,
                         'candidate_ok': bool(outcome.ok),
                         'candidate_changed': bool(outcome.ok and outcome.record != trace.sql_record),
                         'candidate_code': code,
                         'candidate_record': outcome.record,
                         'candidate_error': outcome.error,
                         'candidate_audit_v1': candidate_audit,
                         'extra_generations': 1})
            proof: dict[str, Any] = {'promote': False, 'reason': 'shadow_only'}
            if self.semantic_repair_policy == 'guarded':
                if outcome.ok and outcome.record and code:
                    proof = verify_order_count_promotion(
                        original_code=trace.sql_code, original_record=trace.sql_record,
                        repaired_code=code, repaired_record=outcome.record,
                        original_audit=trace.task_contract['semantic_audit_v1'],
                        repaired_audit=candidate_audit, db_path=compiled_biz.db_path,
                        question=q['question'])
                else:
                    proof = {'promote': False, 'reason': 'candidate_not_executable'}
            info['promotion_reason'] = proof['reason']
            info['promotion_evidence'] = proof.get('evidence')
            if proof['promote']:
                info['promoted'] = True
                info['original_code'] = trace.sql_code
                info['original_record'] = trace.sql_record
                trace.sql_code = outcome.code
                trace.sql_record = outcome.record
                trace.final_record = outcome.record
                trace.consensus_status = 'single_sql_guarded_semantic_repair'
        # Shared/batched model generation is not attributable per question.
        # Store wall time of the whole repair wave and an explicitly amortized
        # share, while elapsed_ms reports total end-to-end business-batch time.
        repair_wall_ms = (time.perf_counter() - repair_started) * 1000
        for trace in selected:
            meta = trace.task_contract['semantic_repair_v1']
            meta['repair_batch_wall_ms'] = repair_wall_ms
            meta['repair_amortized_ms_per_selected_question'] = repair_wall_ms / len(selected)
        self._finalize_batch_elapsed(traces, batch_started)
        return traces


class SemanticSQLRepairShadowOrchestrator(SemanticSQLRepairOrchestrator):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, semantic_repair_policy='shadow', **kwargs)


class SemanticSQLRepairGuardedOrchestrator(SemanticSQLRepairOrchestrator):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, semantic_repair_policy='guarded', **kwargs)


TIME_OF_DAY_NOTE = '''
## DuckDB time-of-day filtering
For a time-of-day window (for example a shift whose hours the active rulebook defines), keep the
date-range filter on the `__date` column and add a separate filter on the clock time of the
`__ts` column: `CAST("<col>__ts" AS TIME) BETWEEN TIME 'HH:MM:SS' AND TIME 'HH:MM:SS'`, or
`EXTRACT(HOUR FROM "<col>__ts")`. DuckDB has no `datetime()` function and cannot cast TIME to
TIMESTAMP; a TIMESTAMP range spanning several days is not a time-of-day filter.
'''


class GuardedTimeOfDayOrchestrator(SemanticSQLRepairGuardedOrchestrator):
    """Guarded k1 plus only a policy-free DuckDB time-of-day note in the shared prefix."""

    def build_prefix(self, compiled_biz, rulebook_text):
        return super().build_prefix(compiled_biz, rulebook_text) + TIME_OF_DAY_NOTE


TIME_OF_DAY_RE = re.compile(r'\bca (sang|chieu|toi|dem)\b|\bkhung gio\b')


class GuardedTimeOfDayGatedOrchestrator(SemanticSQLRepairGuardedOrchestrator):
    """Guarded k1; the time-of-day note is appended only to questions naming a shift/time window."""

    def augment_question_prompt(self, compiled_biz, question, prompt):
        from datamate.agent.knowledge_graph import normalized
        return prompt + '\n' + TIME_OF_DAY_NOTE if TIME_OF_DAY_RE.search(normalized(question['question'])) else prompt

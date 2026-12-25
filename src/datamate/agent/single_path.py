"""Single-path control using the same compiler, prompts, execution and trace schema."""

from __future__ import annotations

import time

from datamate.agent.closed_day import coerce_month_record, rewrite_closed_day_code
from datamate.agent.orchestrator import DualPathOrchestrator, QuestionTrace, _attempt_record, log_progress
from datamate.agent.prompts import build_question_prompt, build_shared_prefix_content


class SinglePathOrchestrator(DualPathOrchestrator):
    """One SQL-oriented generation plus at most one execution repair.

    Successful candidates are emitted without invented correctness probabilities.
    Calibration is a later, separately measured experiment.
    """

    def build_prefix(self,compiled_biz,rulebook_text):
        return build_shared_prefix_content(rulebook_text,compiled_biz.dossier_markdown,mode='sql')

    def augment_question_prompt(self,compiled_biz,question,prompt):
        return prompt

    def solve_business_questions(self, compiled_biz, rulebook_text, calendar, questions):
        if not questions:
            return []
        if compiled_biz.db_path is None:
            raise ValueError('A persistent compiled database is required')
        if self.calibrator is not None:
            raise ValueError('Single-path control requires its own fresh calibration experiment')
        started = time.perf_counter()
        prompts = [build_question_prompt(q, calendar=calendar,
                   rulebook_text=rulebook_text, global_min_date=compiled_biz.global_min_date,
                   global_max_date=compiled_biz.global_max_date) for q in questions]
        prompts=[self.augment_question_prompt(compiled_biz,q,prompt) for q,prompt in zip(questions,prompts)]
        prefix = self.build_prefix(compiled_biz,rulebook_text)
        outcomes = self._run_wave_with_optional_repair(prefix, prompts, questions,
                                                     compiled_biz.db_path, role='sql')
        if len(outcomes) != len(questions):
            raise ValueError('Backend returned fewer candidate outcomes than questions')
        outcomes = [self._apply_closed_day(out, q, compiled_biz) for out, q in zip(outcomes, questions)]
        elapsed = (time.perf_counter()-started)*1000/len(questions)
        traces = []
        for q, out in zip(questions, outcomes):
            record, contract = _present_record(q, out)
            traces.append(QuestionTrace(
                question_id=q['id'], business_id=q['business_id'], as_of_date=q['as_of_date'],
                question=q['question'], consensus_status='single_sql_uncalibrated' if out.ok else 'all_failed',
                confidence=0.0, final_record=record,
                sql_code=out.code, sql_record=record if out.ok else None, sql_error=out.error,
                pandas_code='', pandas_record=None, pandas_error=None,
                elapsed_ms=elapsed, sql_attempts=out.attempts,
                task_contract=contract,
            ))
        return traces

    def _apply_closed_day(self, outcome, question, compiled_biz):
        """Re-execute one tightened date predicate. Keep the original if it fails."""
        if not outcome.ok or not outcome.code or not isinstance(outcome.record, dict):
            return outcome
        if outcome.record.get('type') not in {'number', 'percent'}:
            return outcome
        rewritten = rewrite_closed_day_code(
            outcome.code, question=question['question'], as_of=question['as_of_date'],
            tables=compiled_biz.tables)
        if not rewritten:
            return outcome
        log_progress("closed_day execute", [question])
        checked = self.pool.execute(
            code=rewritten, db_path=compiled_biz.db_path, question_id=question['id'],
            as_of_date=question['as_of_date'], timeout_s=self.script_timeout_s)
        if (not checked.ok or not isinstance(checked.record, dict)
                or checked.record.get('type') != outcome.record.get('type')
                or checked.record.get('answer') == outcome.record.get('answer')):
            return outcome
        checked.attempts = [*outcome.attempts, {
            **_attempt_record(rewritten, checked, None),
            'phase': 'closed_day_v1',
        }]
        checked.closed_day_contract = {'closed_day_v1': {
            'applied': True,
            'original_record': outcome.record,
            'reason': 'tightened_single_day_predicate',
        }}
        return checked


def _present_record(question, outcome):
    record = outcome.record if outcome.ok else {'id': question['id'], 'type': 'abstain'}
    contract = getattr(outcome, 'closed_day_contract', None)
    coerced = coerce_month_record(question['question'], record)
    if coerced != record:
        contract = {**(contract or {}), 'month_type_v1': {
            'applied': True, 'original_type': record.get('type')}}
        record = coerced
    return record, contract


class CompactSQLOrchestrator(SinglePathOrchestrator):
    def build_prefix(self,compiled_biz,rulebook_text):
        return super().build_prefix(compiled_biz,rulebook_text)+'''
## Concise execution interface
Return ONLY one complete Python code block. Keep code concise: no prose, no comments,
no repeated question/configuration declarations. con, rt, AS_OF_DATE, QUESTION_ID,
date, datetime and timedelta already exist as globals. Do not rebind them or open
another database. Use date/AS_OF_DATE directly, never rt.date or rt.AS_OF_DATE.
Do not catch database exceptions and relabel them as unanswerable; surface failures
for repair. Unsupported information must follow the active rulebook's evidence rules.
'''


class ContractOrchestrator(CompactSQLOrchestrator):
    """Experimental task contract and observed cardinality, independently ablatable."""

    def __init__(self,*args,profiles=True,**kwargs):
        super().__init__(*args,**kwargs)
        self.profiles=profiles

    def build_prefix(self,compiled_biz,rulebook_text):
        context=super().build_prefix(compiled_biz,rulebook_text)
        if self.profiles:
            from datamate.agent.data_profiles import build_profile_context
            context+='\n'+build_profile_context(compiled_biz)
        return context+CONTRACT_GUIDE


CONTRACT_GUIDE='''
## Executable task contract
Write Python assigning TASK_CONTRACT, then RESULT = rt.execute_task(con, TASK_CONTRACT).
Choose the metric, source, row/entity grain, time attribution, active rule filters,
unit, customer eligibility and exact answer shape before executing. A successful
query alone does not prove the interpretation. Preserve missing information.
TASK_CONTRACT has answer_spec={type: number|percent|string|date|boolean|list|table}.
For money set unit='VND'; dates set period='day'|'month'; lists MUST set axis='column'
(one output column over rows) or axis='row' (one row over requested quantities).
Tables may set columns=[...], in requested order.
Common operations compile safely:
* operation='count', table=actual table, grain='entity', keys=[actual verified key columns], filters=[...].
  Count distinct orders, not product lines. Use grain='row' only when a row is the requested event.
* operation='sum'|'mean', table, metric_column, filters.
* operation='rank', table, group_by=[...], value_column, metric_column,
  aggregation='SUM'|'COUNT'|'AVG'|'MAX'|'MIN', tie_break=[grouped code/name columns], limit=k.
  Apply the active walk-in/customer policy BEFORE ranking, not after selecting the winner.
Filters are {column: actual column, op: '=|!=|<|<=|>|>=|IN|NOT IN|IS NULL|IS NOT NULL|LIKE', value:...}.
Use actual operator strings, e.g. '>='; IN takes a list. Values are parameterized.
For complex joins/ratios/inventory use operation='sql', query=one SELECT/WITH query,
parameters=[...], and answer_spec. Runtime validates shape and formats the answer.
Keep original rulebook and question overrides authoritative. Revenue, debt,
cancellation rates and price lookups can require different status policies.
If the required data are proven unavailable under active rules, explicitly set
RESULT={'type':'unanswerable','reason':...} and describe evidence in TASK_CONTRACT.
If correctness remains uncertain, set RESULT={'type':'abstain'} instead.
Never substitute zero for NULL, absent cost, or an unsupported comparison period.
'''

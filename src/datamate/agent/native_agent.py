"""Bounded DeepAnalyze Code/Execute protocol over the existing read-only sandbox."""

from __future__ import annotations

import json
import re
import time

from datamate.agent.executor import ExecutionOutcome, extract_python_code
from datamate.agent.orchestrator import DualPathOrchestrator, QuestionTrace, _attempt_record, log_progress
from datamate.agent.prompts import _COMMON_CONTRACT, build_question_prompt


def native_action(raw):
    codes=re.findall(r'<Code>(.*?)</Code>',raw,flags=re.DOTALL)
    if codes:
        code=codes[0].strip()
        if '```' in code:
            code=extract_python_code(code)
        return code,'code'
    answers=re.findall(r'<Answer>(.*?)</Answer>',raw,flags=re.DOTALL)
    if answers:
        text=answers[-1].strip()
        if '```python' in text:
            code=extract_python_code(text)
            if code:return code,'code_in_answer'
        if text.startswith('```'):
            text=re.sub(r'^```(?:json)?\s*|\s*```$','',text)
        try:
            record=json.loads(text)
        except json.JSONDecodeError:
            return None,'invalid_answer'
        return 'RESULT='+repr(record),'answer'
    return None,'analysis'


class NativeAgentOrchestrator(DualPathOrchestrator):
    def solve_business_questions(self,compiled_biz,rulebook_text,calendar,questions):
        if not questions:return []
        started=time.perf_counter()
        # Preserve the checkpoint's documented action tags and execute-role feedback.
        prefix=(_COMMON_CONTRACT+'\nUse your native <Analyze>, <Code>, <Execute>, <Answer> protocol. '+
                'Inside <Code>, use the provided con/rt globals. Never call duckdb.connect(), reassign con, or create a new database. '+
                'The business tables already exist in con; a new connection would hide them. '+
                'Assign RESULT when the typed answer is ready. '+
                'An <Answer> must contain only the final typed JSON object. At most three generation rounds are available. '+
                'Investigate missing information; never fix a failure by inventing zero.\n'+
                '## ACTIVE RULEBOOK\n'+rulebook_text+'\n## BUSINESS DOSSIER\n'+compiled_biz.dossier_markdown)
        conversations=[[{'role':'system','content':prefix},{'role':'user','content':build_question_prompt(q,
            calendar=calendar,rulebook_text=rulebook_text, global_min_date=compiled_biz.global_min_date,
            global_max_date=compiled_biz.global_max_date)}] for q in questions]
        histories=[[] for _ in questions];outcomes={};pending=list(range(len(questions)))
        for round_index in range(3):
            if not pending:break
            log_progress(f"native generate round {round_index + 1}", [questions[i] for i in pending])
            outputs=self.backend.generate_batch([conversations[i] for i in pending],role='native',max_tokens=self.max_gen_tokens)
            if len(outputs)!=len(pending):raise ValueError('Native backend dropped questions')
            generation=getattr(self.backend,'last_generation_metadata',[])
            next_pending=[]
            for offset,(index,raw) in enumerate(zip(pending,outputs)):
                q=questions[index];code,kind=native_action(raw)
                if code:
                    outcome=self.pool.execute(code=code,db_path=compiled_biz.db_path,
                                question_id=q['id'],as_of_date=q['as_of_date'],timeout_s=self.script_timeout_s)
                else:
                    outcome=ExecutionOutcome(ok=False,record=None,stdout='',error='No complete executable Code or typed Answer; continue toward RESULT.',elapsed_ms=0,code='')
                metadata=generation[offset] if offset<len(generation) else None
                attempt=_attempt_record(raw,outcome,metadata);attempt['native_action']=kind
                histories[index].append(attempt);outcomes[index]=outcome
                if outcome.ok:continue
                conversations[index].append({'role':'assistant','content':raw})
                if kind in {'code','code_in_answer'}:
                    conversations[index].append({'role':'execute','content':outcome.stdout+'\n'+(outcome.error or '')})
                next_pending.append(index)
            pending=next_pending
        elapsed=(time.perf_counter()-started)*1000/len(questions)
        traces=[]
        for index,q in enumerate(questions):
            outcome=outcomes[index]
            traces.append(QuestionTrace(question_id=q['id'],business_id=q['business_id'],as_of_date=q['as_of_date'],
                question=q['question'],consensus_status='native_execution_uncalibrated' if outcome.ok else 'all_failed',
                confidence=0.0,final_record=outcome.record if outcome.ok else {'id':q['id'],'type':'abstain'},
                sql_code=outcome.code,sql_record=outcome.record,sql_error=outcome.error,
                pandas_code='',pandas_record=None,pandas_error=None,elapsed_ms=elapsed,sql_attempts=histories[index]))
        return traces

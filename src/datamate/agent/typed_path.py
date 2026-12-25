"""Experimental answer-intent planning with bounded semantic type repair.

Intent is proposed by the same backbone from the question. It is not a gold
label and can be wrong; no output is silently coerced to the proposed type.
"""

from __future__ import annotations

from dataclasses import replace
import json
import re
import time

from datamate.agent.executor import final_response_text
from datamate.agent.orchestrator import log_progress
from datamate.agent.single_path import CompactSQLOrchestrator

ANSWER_TYPES={'number','percent','date','boolean','string','list','table'}
INTENT_PROMPT='''Identify only the requested answer shape for a Vietnamese business question.
Return one JSON object: {"answer_type":"..."}. Choose number, percent, date,
boolean, string, list, or table. Do not answer the question or generate code.
Availability of data is a later check: do not choose unanswerable or abstain here.
number: one count, quantity, money amount or ordinary numeric average.
percent: one percentage/rate/share or percentage increase/decrease, including "bn %".
date: a requested day, month or year, including "tháng nào ... nhiều nhất".
boolean: whether a condition holds, including thresholds expressed as percentages.
string: one requested verbatim entity name/code or other textual scalar.
list: top-k entities or several requested quantities in the question's order.
table: explicitly requested rows with multiple columns, e.g. names and amounts.
Examples of shape only:
"Doanh thu tăng bao nhiêu đồng?" -> {"answer_type":"number"}
"Doanh thu tăng bn %?" -> {"answer_type":"percent"}
"Tỷ lệ huỷ có vượt 10% không?" -> {"answer_type":"boolean"}
"Tháng nào doanh thu cao nhất?" -> {"answer_type":"date"}
"Ai mua nhiều tiền nhất?" -> {"answer_type":"string"}
"Còn mấy thùng, mấy chai lẻ?" -> {"answer_type":"list"}
"Lập bảng khách và số tiền còn nợ" -> {"answer_type":"table"}
'''


def parse_answer_intent(raw: str) -> str | None:
    text=final_response_text(raw)
    if text is None:
        return None
    text=text.strip()
    text=re.sub(r'(?:(?:<turn\|>|<eos>|<pad>)\s*)+$','',text).strip()
    if text.startswith('```'):
        match=re.fullmatch(r'```(?:json)?\s*\n?(.*?)\n?```\s*',text,flags=re.DOTALL)
        if not match:
            return None
        text=match.group(1)
    try:
        result=json.loads(text)
    except (TypeError,ValueError):
        return None
    if not isinstance(result,dict) or set(result)!={'answer_type'}:
        return None
    value=result['answer_type']
    return value if isinstance(value,str) and value in ANSWER_TYPES else None


class TypedSQLOrchestrator(CompactSQLOrchestrator):
    """One short intent call plus initial execution and at most one repair."""

    def solve_business_questions(self,compiled_biz,rulebook_text,calendar,questions):
        if not questions:
            return []
        started=time.perf_counter()
        log_progress("planning generate", questions)
        outputs=self.backend.generate_batch([[{'role':'system','content':INTENT_PROMPT},
            {'role':'user','content':question['question']}] for question in questions],role='planning',max_tokens=128)
        if len(outputs)!=len(questions):
            raise ValueError('Intent planner dropped questions')
        metadata=list(getattr(self.backend,'last_generation_metadata',[]) or [])
        self.intents={q['id']:parse_answer_intent(raw) for q,raw in zip(questions,outputs)}
        traces=super().solve_business_questions(compiled_biz,rulebook_text,calendar,questions)
        for index,(trace,raw) in enumerate(zip(traces,outputs)):
            trace.task_contract={'intended_answer_type':self.intents[trace.question_id],
                                 'source':'same_backbone_question_intent_not_gold'}
            trace.planning_attempts=[{'raw_output':raw,'generation':metadata[index] if index<len(metadata) else None,
                                     'error':None if self.intents[trace.question_id] else 'Unparsed intent; no type constraint applied'}]
            trace.elapsed_ms=(time.perf_counter()-started)*1000/len(questions)
        return traces

    def augment_question_prompt(self,compiled_biz,question,prompt):
        intent=self.intents[question['id']]
        if intent:
            prompt+=('\n\nA separate question-intent pass proposed answer type '+intent+'. '
                'Check this against the question. For a supported answer, use that type rather than the Python value type. '
                'Data availability and uncertainty still require unanswerable or abstain when justified.')
        return prompt

    def validate_outcome(self,outcome,question):
        intent=self.intents[question['id']]
        if outcome.ok and intent and outcome.record['type'] not in {intent,'unanswerable','abstain'}:
            return replace(outcome,ok=False,error='Semantic type mismatch: the question-intent pass proposed '+intent+
                ', but RESULT returned '+outcome.record['type']+'. Review the question and repair the answer shape. '
                'Do not change the computed value or invent missing information merely to satisfy a type check.')
        return outcome

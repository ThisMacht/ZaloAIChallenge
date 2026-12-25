import json

from datamate.agent.typed_path import TypedSQLOrchestrator, parse_answer_intent
from datamate.compiler import compile_business


def test_intent_parser_preserves_native_reasoning_boundaries_and_valid_types():
    assert parse_answer_intent('{"answer_type":"percent"}<turn|><pad>')=='percent'
    assert parse_answer_intent('```json\n{"answer_type":"date"}\n```')=='date'
    assert parse_answer_intent('<|channel>thought\n{"answer_type":"percent"}') is None
    for raw in ['{"answer_type":"unanswerable"}','{"answer_type":42}','{"answer_type":"number","answer":42}']:
        assert parse_answer_intent(raw) is None


def test_type_mismatch_uses_one_repair_and_never_silently_coerces(tmp_path):
    business=tmp_path/'business';business.mkdir()
    (business/'data.csv').write_text('amount\n10\n')
    compiled,_=compile_business(business,db_path=tmp_path/'business.duckdb',keep_connection=False)
    class Backend:
        def __init__(self,repair):self.calls=[];self.repair=repair
        def generate_batch(self,conversations,*,role,max_tokens):
            self.calls.append(role)
            if role=='planning':return ['{"answer_type":"percent"}']
            kind='percent' if self.repair and self.calls.count('sql')==2 else 'number'
            return ['```python\nRESULT={"type":'+repr(kind)+',"answer":12.4}\n```']
    question={'id':'q_intent','business_id':'business','as_of_date':'2026-01-01','question':'Doanh thu tăng bn %?'}
    for repairs_type in [True,False]:
        backend=Backend(repairs_type);agent=TypedSQLOrchestrator(backend,sandbox_workers=1)
        try:trace=agent.solve_business_questions(compiled,'Use percent units.',None,[question])[0]
        finally:agent.close()
        assert backend.calls==['planning','sql','sql']
        assert len(trace.sql_attempts)+len(trace.planning_attempts)==3
        assert trace.sql_attempts[0]['record']['type']=='number'
        assert 'Semantic type mismatch' in trace.sql_attempts[0]['error']
        assert trace.final_record['type']==('percent' if repairs_type else 'abstain')
        assert trace.task_contract['intended_answer_type']=='percent'

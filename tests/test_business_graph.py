import json

from datamate.agent.knowledge_graph import BusinessGraph
from datamate.compiler import compile_business


def test_graph_retrieves_real_values_and_labels_fanout_as_unverified(tmp_path):
    business=tmp_path/'business';business.mkdir()
    (business/'sales.csv').write_text('order_id,customer_id,product,amount\nA,C1,Cà phê sữa,10\nB,C1,Bánh mẫu Alpha,20\nC,C2,Trà đào,30\n')
    # Repeated dimension IDs are deliberately not a valid many-to-one join.
    (business/'customers.csv').write_text('customer_id,name\nC1,An\nC1,Bình\nC2,Chi\n')
    (business/'README.md').write_text('Sales are order rows; customer names need not uniquely identify a customer.\n- Bánh mẫu Alpha: 1 hộp = 6 cái\n')
    compiled,_=compile_business(business,db_path=tmp_path/'graph.duckdb',keep_connection=False)
    graph=BusinessGraph(compiled,'# Revenue\nUse amount in sales; do not duplicate revenue when joining.\n')
    edges=[edge for edge in graph.edges if edge['kind']=='join_candidate']
    assert edges and all(not edge['semantic_relationship_verified'] for edge in edges)
    assert any(edge['left_repeated'] and edge['right_repeated'] for edge in edges)
    result=graph.retrieve('Tổng tiền bán Banh mau Alpha là bao nhiêu?')
    assert any(v['value']=='Bánh mẫu Alpha' and v['table']=='sales' and v['column']=='product' for v in result['value_matches'])
    assert result['graph_sha256']==graph.sha256
    fact=result['document_facts'][0]
    assert fact['entity']=='Bánh mẫu Alpha' and fact['target_quantity']=='6'
    assert fact['source']=='business_README' and fact['line']==2
    assert 'not proof of absence' in result['interpretation']
    assert graph.sha256==BusinessGraph(compiled,'# Revenue\nUse amount in sales; do not duplicate revenue when joining.\n').sha256
    assert all(not col.get('identifier_observation',{}).get('semantic_key_verified',False) for col in graph.columns.values())


def test_graph_limits_preserve_complete_json_and_never_read_answer_files(tmp_path):
    business=tmp_path/'business';business.mkdir()
    (business/'items.csv').write_text('id,product\nA,Alpha coffee\nB,Beta coffee\nC,Gamma coffee\n')
    compiled,_=compile_business(business,db_path=tmp_path/'graph.duckdb',keep_connection=False)
    # The graph's API has no split or answer path; a colocated label file is irrelevant.
    (business/'answers.jsonl').write_text('SECRET GOLD LABEL')
    graph=BusinessGraph(compiled,'Keep original data.',max_values=1)
    result=graph.retrieve('coffee',max_chars=1500)
    text=json.dumps(result,ensure_ascii=False)
    assert len(text)<=1500 and 'SECRET' not in text
    assert result['index_omissions']['truncated_value_columns']>0
    # No values matched means incomplete lookup, never a generated unanswerable label.
    unknown=graph.retrieve('unknown item not stored')
    assert unknown['value_matches']==[] and 'answer' not in unknown


def test_graph_context_reaches_backend_and_survives_trace_serialization(tmp_path):
    from dataclasses import asdict
    from datamate.agent.graph_path import GraphSQLOrchestrator
    business=tmp_path/'business';business.mkdir()
    (business/'sales.csv').write_text('product,amount\nBánh mẫu Alpha,20\nTrà đào,30\n')
    compiled,_=compile_business(business,db_path=tmp_path/'graph.duckdb',keep_connection=False)
    class Backend:
        calls=[]
        def generate_batch(self,conversations,*,role,max_tokens):
            self.calls.extend(conversations)
            return ['```python\nRESULT={"type":"number","answer":con.execute(\'SELECT SUM(amount__vnd) FROM sales WHERE product=?\',["Bánh mẫu Alpha"]).fetchone()[0]}\n```']*len(conversations)
    backend=Backend();agent=GraphSQLOrchestrator(backend,sandbox_workers=1)
    question={'id':'q_graph','business_id':'business','as_of_date':'2026-01-01','question':'Tiền bán Banh mau Alpha là bao nhiêu?'}
    try:
        trace=agent.solve_business_questions(compiled,'Revenue is the sum of amount.',None,[question])[0]
    finally:
        agent.close()
    assert trace.final_record['answer']==20
    prompt=backend.calls[0][-1]['content']
    assert 'Retrieved business graph evidence' in prompt and 'Bánh mẫu Alpha' in prompt
    saved=json.loads(json.dumps(asdict(trace),ensure_ascii=False))
    assert saved['retrieval_evidence']['value_matches'][0]['value']=='Bánh mẫu Alpha'

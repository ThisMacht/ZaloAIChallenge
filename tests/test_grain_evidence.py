"""Synthetic controls for input facts, not reference-based answer repair."""
from copy import deepcopy
from types import SimpleNamespace

import duckdb
import pytest

from scripts.qualify_grain_evidence import business_facts, grain_block, wants_grain_fact, MAX_TOKENS


def world(tmp_path):
    db = tmp_path/'facts.duckdb'
    con = duckdb.connect(str(db))
    con.execute('CREATE TABLE lines("Mã đơn" VARCHAR, d DATE, qty INTEGER)')
    con.execute("INSERT INTO lines VALUES ('A', DATE '2026-01-01', 1),('A', DATE '2026-01-01',2),('B', DATE '2026-01-02',1)")
    table = SimpleNamespace(table_name='lines',raw_columns=['Mã đơn','d','qty'],source_files=['sales.csv'],
        source_sheets=['data'],row_count=3,shadow_columns={},date_columns=['d'],tags=[],is_union_view=False)
    compiled = SimpleNamespace(db_path=db,tables=[table],
        readme_text='## Cột trong `sales.csv`\n- **Mã đơn**: mã đơn\n- **qty**: số lượng\n')
    observation = dict(nonempty_rows=3,distinct_values=2,empty_rows=0,
                       observed_unique_nonempty=False,semantic_key_verified=False)
    graph = SimpleNamespace(tables={'lines':{}},columns={
        'column:lines:Mã đơn':dict(column='Mã đơn',identifier_observation=observation)})
    return compiled,graph,con


def test_fact_reuses_graph_but_preserves_proof_and_unknown_canonical_identity(tmp_path):
    compiled,graph,con = world(tmp_path)
    try:
        before = deepcopy(graph.columns)
        facts,decisions = business_facts(compiled,graph,con)
        assert len(facts)==1 and decisions==[{'table':'lines','status':'supported'}]
        assert graph.columns==before
        assert facts[0]['proof']['selected_rows']==3 and facts[0]['proof']['selected_orders']==2
        block,reason = grain_block('Có bao nhiêu đơn hàng?',facts,lambda s:len(s.split()))
        assert reason=='added' and 'Mã đơn' in block and 'repeated_values' in block
        assert 'canonical_identity_verified": false' in block
        assert 'selected_rows' not in block and 'selected_orders' not in block
        assert 'COUNT(' not in block and '3' not in block and '2' not in block
        assert 'date or status filters' in block
        assert grain_block('Có bao nhiêu đơn hàng?',list(reversed(facts)),lambda s:len(s.split()))[0]==block
    finally:con.close()


@pytest.mark.parametrize('text,expected', [
    ('Có bao nhiêu đơn hàng?',True), ('Số đơn hôm qua?',True),
    ('Tỷ lệ đơn huỷ là bao nhiêu %?',True), ('Bao nhiêu % đơn bị huỷ?',True),
    ('Có bao nhiêu đơn vị sản phẩm?',False), ('Tỷ lệ đơn vị bị huỷ?',False),
    ('Tỷ lệ doanh thu đơn huỷ?',False), ('Tỷ lệ khách có đơn huỷ?',False),
    ('Doanh thu hôm qua?',False), ('Tồn kho bao nhiêu?',False),
    ('Khách nào mua nhiều nhất?',False), ('Giá trị trung bình một đơn?',False),
])
def test_question_routing_controls(text,expected):
    assert wants_grain_fact(text) is expected


@pytest.mark.parametrize('mode,reason', [
    ('no_docs','no_documented_quantity_role'),('financial','no_documented_quantity_role'),
    ('conflicting_docs','order_identity_not_documented'),('unknown_graph','graph_identifier_observation_unavailable'),
    ('counts_disagree','graph_raw_count_disagreement'),('unique','identifier_is_row_unique'),
    ('null','identity_missing_or_reused_across_scopes'),('date_reuse','identity_missing_or_reused_across_scopes'),
    ('semantic_view','semantic_view_excluded'),
])
def test_unproved_or_irrelevant_facts_are_not_rendered(tmp_path,mode,reason):
    compiled,graph,con = world(tmp_path)
    try:
        stat=graph.columns['column:lines:Mã đơn']['identifier_observation']
        if mode=='no_docs':compiled.readme_text=''
        if mode=='financial':compiled.readme_text=compiled.readme_text.replace('số lượng','số tiền thanh toán')
        if mode=='conflicting_docs':compiled.readme_text+='- **Mã đơn**: mã sản phẩm\n'
        if mode=='unknown_graph':graph.columns={}
        if mode=='counts_disagree':stat['distinct_values']=1
        if mode=='unique':
            con.execute("UPDATE lines SET \"Mã đơn\"='C' WHERE rowid=1")
            stat['distinct_values']=3
        if mode=='null':con.execute('UPDATE lines SET "Mã đơn"=NULL WHERE rowid=1')
        if mode=='date_reuse':con.execute("UPDATE lines SET d=DATE '2026-01-02' WHERE rowid=1")
        if mode=='semantic_view':compiled.tables[0].tags=['semantic_view']
        facts,decisions=business_facts(compiled,graph,con)
        assert facts==[] and decisions[0]['reason']==reason
        assert grain_block('Có bao nhiêu đơn hàng?',facts,len)[0]==''
    finally:con.close()


def test_forward_fill_is_not_advertised_as_a_canonical_key(tmp_path):
    compiled,graph,con = world(tmp_path)
    try:
        con.execute('ALTER TABLE lines ADD COLUMN "Mã đơn__ffill" VARCHAR')
        con.execute('UPDATE lines SET "Mã đơn__ffill"="Mã đơn"')
        compiled.tables[0].shadow_columns={'Mã đơn__ffill':'Forward fill'}
        node=graph.columns.pop('column:lines:Mã đơn')
        node['column']='Mã đơn__ffill'
        graph.columns['column:lines:Mã đơn__ffill']=node
        facts,_=business_facts(compiled,graph,con)
        assert facts[0]['record']['identifier']=='Mã đơn'
        con.execute('UPDATE lines SET "Mã đơn"=NULL WHERE rowid=1')
        assert business_facts(compiled,graph,con)[0]==[]
    finally:con.close()


def test_ambiguous_table_or_oversize_keeps_exact_control_prompt(tmp_path):
    compiled,graph,con = world(tmp_path)
    try:
        facts,_=business_facts(compiled,graph,con)
        duplicate=deepcopy(facts[0]);duplicate['record']['table']='other_lines'
        assert grain_block('Có bao nhiêu đơn hàng?',facts+[duplicate],lambda s:len(s.split()))==('', 'no_unique_supported_table')
        assert grain_block('Có bao nhiêu đơn hàng?',facts,lambda s:MAX_TOKENS+1)==('', 'token_budget')
        base='BASE QUESTION AND EXISTING VALUES'
        block,_=grain_block('Có bao nhiêu đơn vị?',facts,len)
        assert base+block==base
    finally:con.close()


def test_readonly_queries_leave_compiled_database_unchanged(tmp_path):
    compiled,graph,con=world(tmp_path);con.close()
    before=compiled.db_path.read_bytes()
    with duckdb.connect(str(compiled.db_path),read_only=True) as con:
        assert business_facts(compiled,graph,con)==business_facts(compiled,graph,con)
    assert compiled.db_path.read_bytes()==before


def test_empty_cohort_rejected_before_tokenizer_or_data_access(tmp_path):
    import json
    from scripts.qualify_grain_evidence import qualify
    study=tmp_path/'study.json'
    study.write_text(json.dumps(dict(questions=[],configs={'control':{'question_ids':[]}})))
    with pytest.raises(ValueError,match='frozen, development-only'):
        qualify(SimpleNamespace(study=study))


def test_actual_p3_opt_in_hook_and_business_reset(tmp_path):
    from datamate.agent.graph_path import GuardedValuesTimeOfDayOrchestrator
    compiled,graph,con=world(tmp_path);con.close()
    graph.retrieve=lambda text:{'value_matches':[]}
    actor=object.__new__(GuardedValuesTimeOfDayOrchestrator)
    actor.backend=SimpleNamespace(tokenizer=SimpleNamespace(encode=lambda s,**kw:s.split()))
    actor.graph,actor.retrieved,actor.grain_evidence_enabled=graph,{},True
    actor.prepare_business_evidence(compiled)
    q={'id':'q_synthetic','question':'Có bao nhiêu đơn hàng?'}
    augmented=actor.augment_question_prompt(compiled,q,'BASE')
    assert augmented=='BASE'+actor.grain_metadata[q['id']]['block']
    assert actor.grain_metadata[q['id']]['reason']=='added'
    assert actor.grain_probe_ms>0
    actor.prepare_business_evidence(compiled)
    assert actor.grain_metadata=={}
    actor.grain_evidence_enabled=False
    assert actor.augment_question_prompt(compiled,q,'BASE')=='BASE'


def test_disabled_hook_never_probes_or_adds_evidence(monkeypatch):
    from datamate.agent.graph_path import GuardedValuesTimeOfDayOrchestrator
    monkeypatch.setattr('datamate.agent.grain_evidence.business_facts',lambda *args:pytest.fail('Disabled feature probed'))
    actor=object.__new__(GuardedValuesTimeOfDayOrchestrator)
    actor.prepare_business_evidence(None)
    assert not hasattr(actor,'grain_facts')


@pytest.mark.parametrize('value',[None,0,1,'false'])
def test_hook_rejects_non_boolean_flag(value):
    from datamate.agent.graph_path import GuardedValuesTimeOfDayOrchestrator
    with pytest.raises(ValueError,match='boolean'):
        GuardedValuesTimeOfDayOrchestrator(object(),grain_evidence_enabled=value)

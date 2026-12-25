from datetime import date
import duckdb
import pytest

from datamate.rt.task_plan import execute_task, render_answer


def test_orders_and_identical_ledger_events_have_different_grain():
    con=duckdb.connect()
    con.execute("CREATE TABLE lines(order_id VARCHAR, status VARCHAR, amount INT)")
    con.execute("INSERT INTO lines VALUES ('A','cancelled',10),('A','cancelled',20),('B','cancelled',30),('C','completed',40)")
    task={'operation':'count','table':'lines','grain':'entity','keys':['order_id'],
          'filters':[{'column':'status','op':'=','value':'cancelled'}],'answer_spec':{'type':'number'}}
    assert execute_task(con,task)['answer']==2
    con.execute('CREATE TABLE ledger(value INT)');con.execute('INSERT INTO ledger VALUES (10),(10)')
    assert execute_task(con,{'operation':'count','table':'ledger','grain':'row','answer_spec':{'type':'number'}})['answer']==2
    con.close()


def test_missing_order_identity_is_uncertain_not_zero_or_unanswerable():
    con=duckdb.connect()
    con.execute("CREATE TABLE lines(order_id VARCHAR); INSERT INTO lines VALUES ('A'),('')")
    with pytest.raises(ValueError,match='incomplete'):
        execute_task(con,{'operation':'count','table':'lines','grain':'entity','keys':['order_id'],
                         'answer_spec':{'type':'number'}})
    con.close()


def test_renderer_uses_declared_intent_and_preserves_unknowns():
    assert render_answer({'type':'date','period':'month'},[(date(2025,10,1),)])['answer']=='2025-10'
    assert render_answer({'type':'string'},[('2025-10',)])['type']=='string'
    assert render_answer({'type':'list','axis':'row'},[(3,17)])['answer']==[3,17]
    assert render_answer({'type':'list','axis':'column'},[('A',),('B',)])['answer']==['A','B']
    with pytest.raises(ValueError,match='NULL'):
        render_answer({'type':'percent'},[(None,)])
    with pytest.raises(ValueError,match='axis'):
        render_answer({'type':'list'},[(3,17)])


def test_rank_applies_universe_before_limit_and_preserves_ties():
    con=duckdb.connect()
    con.execute("CREATE TABLE sales(code VARCHAR,name VARCHAR,revenue INT)")
    con.execute("INSERT INTO sales VALUES ('W','Khách lẻ',1000),('B','Bình',20),('A','An',20)")
    task={'operation':'rank','table':'sales','group_by':['code','name'],'value_column':'name',
          'metric_column':'revenue','aggregation':'SUM','tie_break':['code'],'limit':2,
          'filters':[{'column':'code','op':'!=','value':'W'}],
          'answer_spec':{'type':'list','axis':'column'}}
    assert execute_task(con,task)['answer']==['An','Bình']
    con.close()


def test_sql_escape_is_single_read_query_and_requires_exact_scalar_shape():
    con=duckdb.connect()
    task={'operation':'sql','query':'SELECT 100','answer_spec':{'type':'number'}}
    assert execute_task(con,task)['answer']==100
    for query in ['CREATE TABLE forbidden(i INT)','SELECT 1; SELECT 2']:
        with pytest.raises(ValueError,match='SELECT'):
            execute_task(con,{**task,'query':query})
    with pytest.raises(ValueError,match='exactly one'):
        execute_task(con,{**task,'query':'SELECT 1,2'})
    con.close()

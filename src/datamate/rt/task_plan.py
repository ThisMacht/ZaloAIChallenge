"""Small typed query plans and deterministic answer rendering.

The caller supplies business interpretation and rule-derived filters. This
module validates physical bindings and compiles common operations; it does not
invent revenue/status/customer defaults for an unseen rulebook.
"""

from __future__ import annotations

from datetime import date, datetime
import re
from typing import Any

from datamate.rt.ledger_ops import format_submission_record, round_vnd, round_2dec


def _identifier(value: str) -> str:
    if not isinstance(value,str) or not value:
        raise ValueError('A concrete table/column binding is required')
    return '"'+value.replace('"','""')+'"'


def render_answer(spec: dict, rows: list[tuple], columns: list[str] | None = None) -> dict:
    kind=spec['type']
    if kind in {'number','percent','string','date','boolean'}:
        if len(rows)!=1 or len(rows[0])!=1:
            raise ValueError('A scalar answer requires exactly one row and one column')
        value=rows[0][0]
        if value is None:
            raise ValueError('Unknown/NULL is not a supported numeric zero or an unanswerability proof')
        if kind=='number' and spec.get('unit')=='VND':value=round_vnd(value)
        if kind=='date':
            period=spec.get('period','day')
            if period not in {'day','month'}:raise ValueError('Date period must be day or month')
            if isinstance(value,(date,datetime)):
                value=value.strftime('%Y-%m' if period=='month' else '%Y-%m-%d')
            elif period=='month' and isinstance(value,str) and re.fullmatch(r'\d{4}-\d{2}-\d{2}',value):
                value=date.fromisoformat(value).strftime('%Y-%m')
        return format_submission_record('__task__',kind,value)
    if kind=='list':
        axis=spec.get('axis')
        if axis=='column' and all(len(row)==1 for row in rows):
            values=[row[0] for row in rows]
        elif axis=='row' and len(rows)==1:
            values=list(rows[0])
        else:
            raise ValueError('Declare list axis: one column over rows, or one row over columns')
        return format_submission_record('__task__','list',values)
    if kind=='table':
        names=spec.get('columns',columns)
        if not names or any(len(row)!=len(names) for row in rows):
            raise ValueError('Table columns must match execution shape')
        return format_submission_record('__task__','table',{'columns':names,'rows':[list(row) for row in rows]})
    raise ValueError('Unsupported executed answer type: '+str(kind))


def execute_task(con, task: dict[str,Any]) -> dict:
    """Execute a bounded declarative task, or a free SQL query with typed output."""
    if not isinstance(task,dict) or not isinstance(task.get('answer_spec'),dict):
        raise ValueError('TASK_CONTRACT needs an answer_spec')
    operation=task.get('operation')
    if operation=='sql':
        query=task.get('query')
        if not isinstance(query,str) or not query.strip():raise ValueError('SQL query is required')
        statements=con.extract_statements(query)
        if len(statements)!=1 or str(statements[0].type).split('.')[-1]!='SELECT':
            raise ValueError('A task SQL escape requires one SELECT statement')
        cursor=con.execute(query,task.get('parameters',[]))
        return render_answer(task['answer_spec'],cursor.fetchall(),[c[0] for c in cursor.description])
    if operation not in {'count','sum','mean','rank'}:
        raise ValueError('Use count, sum, mean, rank or sql; missing information needs explicit investigation')
    table=_identifier(task.get('table'))
    available={row[0] for row in con.execute('DESCRIBE SELECT * FROM '+table).fetchall()}

    def column(name):
        if name not in available:raise ValueError('Unresolved physical column: '+str(name))
        return _identifier(name)

    where=[];parameters=[]
    for condition in task.get('filters',[]):
        col=column(condition['column']);op=condition['op']
        if op in {'=','!=','<','<=','>','>=','LIKE'}:
            if condition.get('value') is None:raise ValueError('Use explicit NULL predicates')
            where.append(col+' '+op+' ?');parameters.append(condition['value'])
        elif op in {'IN','NOT IN'}:
            values=condition['value']
            if not isinstance(values,list) or not values:raise ValueError('IN needs a nonempty list')
            where.append(col+' '+op+' ('+','.join('?' for _ in values)+')');parameters.extend(values)
        elif op in {'IS NULL','IS NOT NULL'}:where.append(col+' '+op)
        else:raise ValueError('Unsupported filter operator')
    suffix=' WHERE '+' AND '.join(where) if where else ''
    if operation=='count':
        grain=task.get('grain')
        if grain=='row':aggregate='COUNT(*)'
        elif grain=='entity':
            keys=task.get('keys')
            if not isinstance(keys,list) or not keys:raise ValueError('Entity counts require verified keys')
            keycols=[column(key) for key in keys]
            invalid=' OR '.join(f'({col} IS NULL OR TRIM(CAST({col} AS VARCHAR))=\'\')' for col in keycols)
            existing=con.execute('SELECT COUNT(*) FROM '+table+suffix+(' AND ' if where else ' WHERE ')+'('+invalid+')',parameters).fetchone()[0]
            if existing:raise ValueError('Entity keys are incomplete in the selected rows; investigate continuation/identity')
            expression=keycols[0] if len(keycols)==1 else '('+','.join(keycols)+')'
            aggregate='COUNT(DISTINCT '+expression+')'
        else:raise ValueError('Declare count grain as row or entity')
        query='SELECT '+aggregate+' FROM '+table+suffix
    elif operation in {'sum','mean'}:
        aggregate={'sum':'SUM','mean':'AVG'}[operation]+'('+column(task['metric_column'])+')'
        query='SELECT '+aggregate+' FROM '+table+suffix
    else:
        groups=task.get('group_by')
        if not isinstance(groups,list) or not groups:raise ValueError('Ranking needs explicit grouping columns')
        group_columns=[column(name) for name in groups]
        value=column(task['value_column'])
        measure=column(task['metric_column'])
        if task.get('aggregation') not in {'SUM','COUNT','AVG','MAX','MIN'}:raise ValueError('Explicit ranking aggregation required')
        if task['value_column'] not in groups:raise ValueError('Returned entity must be grouped')
        ties=task.get('tie_break')
        if not isinstance(ties,list) or not ties or any(name not in groups for name in ties):
            raise ValueError('Ranking needs explicit grouped tie-break columns')
        limit=task.get('limit')
        if isinstance(limit,bool) or not isinstance(limit,int) or not 1<=limit<=10000:raise ValueError('Invalid ranking limit')
        query=('SELECT '+value+' FROM '+table+suffix+' GROUP BY '+','.join(group_columns)+
               ' ORDER BY '+task['aggregation']+'('+measure+') DESC,'+
               ','.join(column(name)+' ASC' for name in ties)+' LIMIT '+str(limit))
    cursor=con.execute(query,parameters)
    return render_answer(task['answer_spec'],cursor.fetchall(),[c[0] for c in cursor.description])

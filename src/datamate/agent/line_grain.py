"""Opt-in, reference-free abstention for direct counts at the wrong order grain.

Only a restricted RESULT dependency is inspected. No generated Python or repaired
program is executed; unsupported programs keep their original answer.
"""
from __future__ import annotations

import ast
from copy import deepcopy
from decimal import Decimal
import hashlib
import json
import re
import time

import duckdb

from datamate.agent.graph_path import GuardedValuesTimeOfDayOrchestrator
from datamate.agent.question_categories import normalize
from datamate.agent.semantic_verifier import explicit_order_count_intent
from datamate.compiler.documented_roles import read_documented_roles, roles_for_sheet
from datamate.eval_pa import is_json_number


class Unsupported(ValueError):
    pass


def _quote(name):
    return '"' + name.replace('"', '""') + '"'


def _order_policy(question, rulebook):
    text = normalize(question)
    if not explicit_order_count_intent(question):
        return False
    if re.search(r'\bdong\b|trung binh|binh quan|moi don|phan tram|ti le|ty le|%|bao nhieu ngay|so ngay', text):
        return False
    rows = {}
    for line in rulebook.splitlines():
        parts = line.strip().split('|')
        if len(parts) >= 4:
            name, value = (normalize(p.replace('*', '')) for p in parts[1:3])
            if name not in {'ten goi, nhan', 'so don'}:
                continue
            if name in rows:
                return False
            rows[name] = value
    # shortcut: documented Markdown policy subset only; unfamiliar policies stay unknown.
    return ('file co ma thi theo ma' in rows.get('ten goi, nhan', '')
            and bool(rows.get('so don'))
            and not re.search(r'\bdong\b|ban ghi|don vi', rows['so don']))


def _result_query(code):
    """Resolve only aliases/subscripts on a single fetch leading to RESULT.answer."""
    tree = ast.parse(code)
    if len(list(ast.walk(tree))) > 2500:
        raise Unsupported('python_size')
    bindings = {}
    sql_inputs = []
    for statement in tree.body:
        if isinstance(statement, (ast.Import, ast.ImportFrom)):
            if any((a.asname or a.name.split('.')[0]) in {'con', 'RESULT'} for a in statement.names):
                raise Unsupported('capability_rebind')
            for alias in statement.names:
                bindings[alias.asname or alias.name.split('.')[0]] = (ast.Constant(None), {})
        elif (isinstance(statement, ast.Assign) and len(statement.targets) == 1
              and isinstance(statement.targets[0], ast.Name)):
            name = statement.targets[0].id
            if name == 'con':
                raise Unsupported('capability_rebind')
            for call in (n for n in ast.walk(statement.value) if isinstance(n, ast.Call)):
                func = call.func
                if isinstance(func, ast.Attribute) and func.attr == 'execute':
                    if (not isinstance(func.value, ast.Name) or func.value.id != 'con'
                            or len(call.args) != 1 or call.keywords):
                        raise Unsupported('unsupported_sql_call')
                    sql_inputs.append((call.args[0], bindings.copy()))
                elif isinstance(func, ast.Attribute) and func.attr == 'fetchone':
                    continue
                elif ((isinstance(func, ast.Name) and func.id in {'date', 'datetime', 'timedelta'})
                      or (isinstance(func, ast.Attribute) and isinstance(func.value, ast.Name)
                          and func.value.id == 'datetime' and func.attr in {'date', 'datetime', 'timedelta', 'time'})):
                    continue
                else:
                    raise Unsupported('unsupported_python_call')
            bindings[name] = (statement.value, bindings.copy())
        elif isinstance(statement, ast.Expr) and isinstance(statement.value, ast.Constant):
            continue
        else:
            raise Unsupported('python_statement')
    steps = 0

    def resolve(node, environment):
        nonlocal steps
        steps += 1
        if steps > 500:
            raise Unsupported('python_dependency_budget')
        if isinstance(node, ast.Name):
            value, previous = environment[node.id]
            return resolve(value, previous)
        if isinstance(node, ast.Dict):
            if any(k is None or not isinstance(k, ast.Constant) for k in node.keys):
                raise Unsupported('record_unpack')
            keys = [k.value for k in node.keys]
            if len(keys) != len(set(keys)):
                raise Unsupported('duplicate_record_keys')
            return {k.value: (v, environment) for k, v in zip(node.keys, node.values)}
        if isinstance(node, ast.Subscript):
            source = resolve(node.value, environment)
            index = ast.literal_eval(node.slice)
            if not isinstance(index, int) or isinstance(index, bool) or index != 0:
                raise Unsupported('non_scalar_index')
            if isinstance(source, tuple) and source[0] == 'row':
                return ('count', source[1])
            raise Unsupported('non_scalar_index')
        if (isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute)
                and node.func.attr == 'fetchone' and not node.args and not node.keywords):
            query = node.func.value
            if (isinstance(query, ast.Call) and isinstance(query.func, ast.Attribute)
                    and isinstance(query.func.value, ast.Name) and query.func.value.id == 'con'
                    and query.func.attr == 'execute' and len(query.args) == 1 and not query.keywords):
                return ('row', resolve(query.args[0], environment))
        if isinstance(node, ast.Constant):
            return node.value
        raise Unsupported('non_direct_count_dependency')

    result = resolve(ast.Name(id='RESULT', ctx=ast.Load()), bindings)
    if not isinstance(result, dict) or 'answer' not in result or 'type' not in result:
        raise Unsupported('result_shape')
    if resolve(*result['type']) != 'number':
        raise Unsupported('answer_type_not_supported')
    answer = resolve(*result['answer'])
    if not isinstance(answer, tuple) or answer[0] != 'count' or not isinstance(answer[1], str):
        raise Unsupported('non_direct_count_dependency')
    for node, environment in sql_inputs:
        query = resolve(node, environment)
        if not isinstance(query, str) or not re.match(r'^\s*SELECT\b', query, re.I) or ';' in query:
            raise Unsupported('non_readonly_program')
    return answer[1]


def _count_node(connection, sql):
    if len(sql) > 12000:
        raise Unsupported('sql_size')
    data = json.loads(connection.execute('SELECT json_serialize_sql(?)', [sql]).fetchone()[0])
    if data.get('error') or len(data.get('statements', [])) != 1:
        raise Unsupported('sql_parse')
    node = data['statements'][0]['node']
    source = node.get('from_table', {})
    if (node.get('type') != 'SELECT_NODE' or source.get('type') != 'BASE_TABLE'
            or any(source.get(k) for k in ('schema_name', 'catalog_name', 'sample', 'at_clause', 'column_name_alias'))
            or any(node.get(k) for k in ('modifiers', 'group_expressions', 'having', 'qualify', 'sample'))
            or node.get('cte_map', {}).get('map') or len(node.get('select_list', [])) != 1
            or node.get('aggregate_handling') != 'STANDARD_HANDLING'):
        raise Unsupported('sql_shape')
    expr = node['select_list'][0]
    if (expr.get('class') != 'FUNCTION' or expr.get('function_name') != 'count_star'
            or expr.get('children') or expr.get('distinct') or expr.get('filter')
            or expr.get('schema') or expr.get('catalog') or expr.get('order_bys', {}).get('orders')):
        raise Unsupported('not_direct_count_star')

    def predicate(value):
        if isinstance(value, list):
            for item in value:
                predicate(item)
        elif isinstance(value, dict):
            if value.get('class') not in (None, 'COMPARISON', 'CONJUNCTION', 'COLUMN_REF', 'CONSTANT', 'CAST', 'BETWEEN', 'OPERATOR'):
                raise Unsupported('sql_predicate')
            if value.get('class') == 'OPERATOR' and value.get('type') not in {'COMPARE_IN', 'COMPARE_NOT_IN', 'OPERATOR_IS_NULL', 'OPERATOR_IS_NOT_NULL', 'OPERATOR_NOT'}:
                raise Unsupported('sql_operator')
            for key, child in value.items():
                if key not in {'value', 'cast_type', 'query_location'}:
                    predicate(child)
    predicate(node.get('where_clause'))
    return node


def _documented_key(compiled, table):
    files = [roles_for_sheet(read_documented_roles(compiled.readme_text), f, table.raw_columns)
             for f in table.source_files]
    if not files:
        raise Unsupported('order_identity_not_documented')
    keys = [c for c, hint in files[0].items() if hint['role'] == 'order_id'
            and all(f.get(c, {}).get('role') == 'order_id' for f in files)]
    if len(keys) != 1:
        raise Unsupported('order_identity_not_documented')
    key = keys[0]
    return key, [{'source_file': f, **hints[key]} for f, hints in zip(table.source_files, files)]


def _population_proof(compiled, con, node):
    """Full selected order-key cardinality and date/origin scope; not a policy verdict."""
    source = node['from_table']
    tables = {t.table_name.casefold(): t for t in compiled.tables}
    table = tables[source['table_name'].casefold()]
    key, hints = _documented_key(compiled, table)
    # Missing raw IDs are unsupported: a compiler ffill alone cannot prove continuation.
    dates = table.date_columns
    if not dates:
        raise Unsupported('identity_scope_dates_unknown')
    scope = list(dates)
    for origins, column in [(table.source_files, '__source_file'),
                            (getattr(table, 'source_sheets', []), '__source_sheet')]:
        if len(set(origins)) > 1:
            if column not in table.shadow_columns or column in table.raw_columns:
                raise Unsupported('cross_source_identity_scope_unknown')
            scope.append(column)
    if getattr(table, 'is_union_view', False) and '__source_file' not in scope:
        raise Unsupported('cross_source_identity_scope_unknown')
    cols = ','.join(_quote(c) for c in [key, *scope])
    nulls = ' OR '.join(_quote(c) + ' IS NULL' for c in [key, *scope])
    blanks = ' OR '.join('TRIM(CAST(' + _quote(c) + " AS VARCHAR))=''"
                         for c in [key, *[c for c in scope if c not in dates]])
    trusted = f'''SELECT COUNT(*), COUNT(DISTINCT {_quote(key)}),
        COUNT(DISTINCT ({cols})), COUNT(*) FILTER(WHERE {nulls}
        OR {blanks}) FROM {_quote(table.table_name)}'''
    proof = json.loads(con.execute('SELECT json_serialize_sql(?)', [trusted]).fetchone()[0])
    proof_node = proof['statements'][0]['node']
    proof_node['from_table'] = deepcopy(source)
    proof_node['where_clause'] = deepcopy(node.get('where_clause'))
    proof_sql = con.execute('SELECT json_deserialize_sql(?)', [json.dumps(proof)]).fetchone()[0]
    rows, orders, scopes, missing = con.execute(proof_sql).fetchone()
    if missing or scopes != orders:
        raise Unsupported('identity_missing_or_reused_across_scopes')
    return dict(table=table.table_name, order_key=key, key_evidence=hints[0], key_documentation=hints,
                selected_rows=rows, selected_orders=orders, identity_date_columns=dates,
                identity_scope_columns=scope)


def verify_line_grain(compiled, question, record, code, rulebook, connection=None):
    report = dict(status='unknown', flagged=False, reason='unsupported', version='direct_order_count_v1')
    if not _order_policy(question['question'], rulebook):
        return {**report, 'reason': 'intent_or_policy_not_verified'}
    if not isinstance(record, dict) or record.get('type') != 'number' or not is_json_number(record.get('answer')):
        return {**report, 'reason': 'answer_type_not_supported'}
    if not code or len(code) > 24000:
        return {**report, 'reason': 'program_size'}
    owned = connection is None
    con = connection
    try:
        sql = _result_query(code)
        if owned:
            con = duckdb.connect(str(compiled.db_path), read_only=True)
        node = _count_node(con, sql)
        proof = _population_proof(compiled, con, node)
        rows, orders = proof['selected_rows'], proof['selected_orders']
        if Decimal(str(record['answer'])) != Decimal(rows):
            raise Unsupported('original_result_not_reproduced')
        flagged = rows > orders
        return dict(report, status='verified_grain_mismatch' if flagged else 'no_difference', flagged=flagged,
                    reason='direct_line_count_for_order_intent' if flagged else 'one_row_per_selected_order',
                    **proof,
                    sql_sha256=hashlib.sha256(sql.encode()).hexdigest())
    except (Unsupported, SyntaxError, KeyError, TypeError, ValueError, RecursionError, duckdb.Error) as exc:
        return {**report, 'reason': str(exc)[:240] if isinstance(exc, Unsupported) else type(exc).__name__}
    finally:
        if owned and con is not None:
            con.close()


class LineGrainGuardOrchestrator(GuardedValuesTimeOfDayOrchestrator):
    def __init__(self, *args, line_grain_policy='shadow', **kwargs):
        if line_grain_policy not in {'shadow', 'abstain'}:
            raise ValueError('Unknown line-grain policy')
        self.line_grain_policy = line_grain_policy
        super().__init__(*args, **kwargs)

    def solve_business_questions(self, compiled_biz, rulebook_text, calendar, questions):
        started = time.perf_counter()
        traces = super().solve_business_questions(compiled_biz, rulebook_text, calendar, questions)
        by_id = {q['id']: q for q in questions}
        for trace in traces:
            original = deepcopy(trace.final_record)
            evidence = verify_line_grain(compiled_biz, by_id[trace.question_id], original,
                                         trace.sql_code, rulebook_text)
            evidence.update(policy=self.line_grain_policy, original_record=original, abstained=False)
            if evidence['flagged'] and self.line_grain_policy == 'abstain':
                trace.final_record = {'id': trace.question_id, 'type': 'abstain'}
                trace.consensus_status = 'single_sql_line_grain_abstain'
                evidence['abstained'] = True
            trace.task_contract = {**(trace.task_contract or {}), 'line_grain_v1': evidence}
        self._finalize_batch_elapsed(traces, started)
        return traces

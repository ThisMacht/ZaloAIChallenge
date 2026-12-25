"""Research-only ratio-grain evidence. Never repairs or changes a final answer.

The comparison is conditional on the generated population, not a correctness
verdict about the question, status mapping or active business policy.
"""
from __future__ import annotations

import ast
from collections import Counter
from copy import deepcopy
from dataclasses import dataclass
from decimal import Decimal
import hashlib
import json
import re

import duckdb

from datamate import rt
from datamate.agent.line_grain import Unsupported, _count_node, _population_proof, _quote
from datamate.agent.question_categories import normalize
from datamate.compiler.documented_roles import read_documented_roles, roles_for_sheet
from datamate.eval_pa import is_json_number


@dataclass
class Choice:
    condition: tuple
    yes: tuple
    no: tuple


def ratio_formula(code):
    """Resolve a small symbolic DSL; no generated Python or SQL is executed."""
    if not code or len(code) > 24000:
        raise Unsupported('program_size')
    tree = ast.parse(code)
    if len(list(ast.walk(tree))) > 2500:
        raise Unsupported('python_size')
    sql_inputs = []
    steps = 0

    def bind(statements, env, depth=0):
        for statement in statements:
            if isinstance(statement, (ast.Import, ast.ImportFrom)):
                for alias in statement.names:
                    name = alias.asname or alias.name.split('.')[0]
                    if name in {'con', 'rt', 'RESULT'}:
                        raise Unsupported('capability_rebind')
                    env[name] = (ast.Constant(None), {})
            elif (isinstance(statement, ast.Assign) and len(statement.targets) == 1
                  and isinstance(statement.targets[0], ast.Name)):
                name = statement.targets[0].id
                if name in {'con', 'rt'}:
                    raise Unsupported('capability_rebind')
                for call in (n for n in ast.walk(statement.value) if isinstance(n, ast.Call)):
                    func = call.func
                    if (isinstance(func, ast.Attribute) and isinstance(func.value, ast.Name)
                            and func.value.id == 'con' and func.attr == 'execute'
                            and len(call.args) == 1 and not call.keywords):
                        sql_inputs.append((call.args[0], env.copy()))
                    elif isinstance(func, ast.Attribute) and func.attr == 'fetchone':
                        continue
                    elif (isinstance(func, ast.Attribute) and isinstance(func.value, ast.Name)
                          and func.value.id == 'rt' and func.attr == 'round_2dec'):
                        continue
                    elif ((isinstance(func, ast.Name) and func.id in {'date', 'datetime', 'timedelta'})
                          or (isinstance(func, ast.Attribute) and isinstance(func.value, ast.Name)
                              and func.value.id == 'datetime' and func.attr in {'date', 'datetime', 'timedelta'})):
                        continue
                    else:
                        raise Unsupported('unsupported_python_call')
                env[name] = (statement.value, env.copy())
            elif isinstance(statement, ast.If) and depth == 0:
                before = env.copy()
                yes, no = bind(statement.body, before.copy(), 1), bind(statement.orelse, before.copy(), 1)
                for name in yes.keys() | no.keys():
                    if name not in yes or name not in no:
                        raise Unsupported('branch_binding_missing')
                    if yes[name] is not no[name]:
                        env[name] = Choice((statement.test, before), yes[name], no[name])
            elif isinstance(statement, ast.Expr) and isinstance(statement.value, ast.Constant):
                continue
            else:
                raise Unsupported('python_statement')
        return env

    def binding(value):
        if isinstance(value, Choice):
            return ('if', resolve(*value.condition), binding(value.yes), binding(value.no))
        return resolve(*value)

    def resolve(node, env):
        nonlocal steps
        steps += 1
        if steps > 1000:
            raise Unsupported('python_dependency_budget')
        if isinstance(node, ast.Name):
            return binding(env[node.id])
        if isinstance(node, ast.Constant) and not isinstance(node.value, bool):
            return node.value
        if isinstance(node, ast.Dict):
            if any(not isinstance(k, ast.Constant) for k in node.keys):
                raise Unsupported('record_keys')
            keys = [k.value for k in node.keys]
            if len(keys) != len(set(keys)):
                raise Unsupported('duplicate_record_keys')
            return {k.value: resolve(v, env) for k, v in zip(node.keys, node.values)
                    if k.value in {'type', 'answer'}}
        if isinstance(node, ast.BinOp) and isinstance(node.op, (ast.Div, ast.Mult)):
            return ('div' if isinstance(node.op, ast.Div) else 'mul', resolve(node.left, env), resolve(node.right, env))
        if isinstance(node, ast.Compare) and len(node.ops) == 1 and isinstance(node.ops[0], ast.Eq):
            return ('eq', resolve(node.left, env), resolve(node.comparators[0], env))
        if isinstance(node, ast.IfExp):
            return ('if', resolve(node.test, env), resolve(node.body, env), resolve(node.orelse, env))
        if isinstance(node, ast.Subscript) and type(ast.literal_eval(node.slice)) is int and ast.literal_eval(node.slice) == 0:
            source = resolve(node.value, env)
            if isinstance(source, tuple) and source[0] == 'row':
                return ('count', source[1])
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute):
            if (isinstance(node.func.value, ast.Name) and node.func.value.id == 'rt'
                    and node.func.attr == 'round_2dec' and len(node.args) == 1 and not node.keywords):
                return ('round', resolve(node.args[0], env))
            query = node.func.value
            if (node.func.attr == 'fetchone' and not node.args and not node.keywords
                    and isinstance(query, ast.Call) and isinstance(query.func, ast.Attribute)
                    and isinstance(query.func.value, ast.Name) and query.func.value.id == 'con'
                    and query.func.attr == 'execute' and len(query.args) == 1 and not query.keywords):
                return ('row', resolve(query.args[0], env))
        raise Unsupported('ratio_dependency_unsupported')

    env = bind(tree.body, {})
    result = binding(env['RESULT'])
    if not isinstance(result, dict) or result.get('type') != 'percent':
        raise Unsupported('answer_type_not_percent')
    formula = result['answer']
    for node, scope in sql_inputs:
        query = resolve(node, scope)
        if not isinstance(query, str) or not re.match(r'^\s*SELECT\b', query, re.I) or ';' in query:
            raise Unsupported('non_readonly_program')
    return formula


def _ratio_shape(formula):
    core, zero = formula, None
    if isinstance(core, tuple) and core[0] == 'if':
        _, test, yes, core = core
        if not isinstance(test, tuple) or test[0] != 'eq' or yes != 0:
            raise Unsupported('unsupported_zero_guard')
        zero = test[1] if test[2] == 0 else test[2] if test[1] == 0 else None
        if zero is None:
            raise Unsupported('unsupported_zero_guard')
    if isinstance(core, tuple) and core[0] == 'round':
        core = core[1]
    if isinstance(core, tuple) and core[0] == 'mul':
        division = core[1] if core[2] == 100 else core[2] if core[1] == 100 else None
        if not isinstance(division, tuple) or division[0] != 'div':
            raise Unsupported('not_scaled_count_ratio')
        numerator, denominator = division[1:]
    elif isinstance(core, tuple) and core[0] == 'div':
        product, denominator = core[1:]
        if not isinstance(product, tuple) or product[0] != 'mul':
            raise Unsupported('not_scaled_count_ratio')
        numerator = product[1] if product[2] == 100 else product[2] if product[1] == 100 else None
    else:
        raise Unsupported('not_scaled_count_ratio')
    if not all(isinstance(v, tuple) and len(v) == 2 and v[0] == 'count' and isinstance(v[1], str)
               for v in (numerator, denominator)):
        raise Unsupported('not_two_counts')
    if zero is not None and zero != denominator:
        raise Unsupported('zero_guard_not_denominator')
    return numerator[1], denominator[1]


def _evaluate(formula, values):
    if not isinstance(formula, tuple):
        return formula
    op, *args = formula
    if op == 'count':
        return values[args[0]]
    if op == 'if':
        return _evaluate(args[1] if _evaluate(args[0], values) else args[2], values)
    if op == 'round':
        return rt.round_2dec(_evaluate(args[0], values))
    left, right = (_evaluate(v, values) for v in args)
    if op == 'eq':
        return left == right
    return left / right if op == 'div' else left * right


def _clean(node):
    if isinstance(node, list):
        return [_clean(n) for n in node]
    if isinstance(node, dict):
        return {k: _clean(v) for k, v in node.items() if k != 'query_location'}
    return node


def _atoms(where):
    if where is None:
        return []
    if where.get('type') == 'CONJUNCTION_AND':
        return [atom for child in where['children'] for atom in _atoms(child)]
    return [where]


def verify_order_ratio(compiled, question, record, code, rulebook, connection=None):
    report = dict(status='unknown', flagged=False, reason='unsupported',
                  version='order_ratio_shadow_v1', auto_abstain_eligible=False)
    text = normalize(question['question'])
    if (not ('huy' in text and re.search(r'\bdon\b', text) and re.search(r'%|phan tram|ti le|ty le', text))
            or re.search(r'\bdon vi\b|\bkhach\b|\bdoanh thu\b|\btien\b', text)):
        return {**report, 'reason': 'ratio_intent_not_supported'}
    if not isinstance(record, dict) or record.get('type') != 'percent' or not is_json_number(record.get('answer')):
        return {**report, 'reason': 'answer_type_not_supported'}
    owned, con = connection is None, connection
    try:
        formula = ratio_formula(code)
        nsql, dsql = _ratio_shape(formula)
        if owned:
            con = duckdb.connect(str(compiled.db_path), read_only=True)
        numerator, denominator = _count_node(con, nsql), _count_node(con, dsql)
        if _clean(numerator['from_table']) != _clean(denominator['from_table']):
            raise Unsupported('different_sources_or_aliases')
        n_atoms, d_atoms = _atoms(numerator.get('where_clause')), _atoms(denominator.get('where_clause'))
        counts = Counter(json.dumps(_clean(a), sort_keys=True) for a in n_atoms)
        counts.subtract(json.dumps(_clean(a), sort_keys=True) for a in d_atoms)
        extra = [a for a in n_atoms if counts[json.dumps(_clean(a), sort_keys=True)] > 0]
        if any(v < 0 for v in counts.values()) or sum(counts.values()) != 1 or len(extra) != 1 or not d_atoms:
            raise Unsupported('not_same_base_population_plus_one_predicate')
        np, dp = (_population_proof(compiled, con, node) for node in (numerator, denominator))
        predicate = extra[0]
        if predicate.get('type') != 'COMPARE_EQUAL':
            raise Unsupported('numerator_not_status_equality')
        column, literal = predicate.get('left', {}), predicate.get('right', {})
        if column.get('class') == 'CONSTANT':
            column, literal = literal, column
        if (column.get('class') != 'COLUMN_REF' or literal.get('class') != 'CONSTANT'
                or not isinstance(literal.get('value', {}).get('value'), str)):
            raise Unsupported('numerator_not_status_equality')
        name = column['column_names'][-1]
        table = next(t for t in compiled.tables if t.table_name == dp['table'])
        roles = read_documented_roles(compiled.readme_text)
        documented = all(roles_for_sheet(roles, f, table.raw_columns).get(name, {}).get('role') == 'order_status'
                         for f in table.source_files)
        if not documented and not (name == '__order_status' and name in table.shadow_columns):
            raise Unsupported('status_column_origin_unsupported')
        # Constrain the first experiment to date-only denominator predicates.
        refs = [v['column_names'][-1] for a in d_atoms for v in _walk(a) if v.get('class') == 'COLUMN_REF']
        if not refs or set(refs) - set(dp['identity_date_columns']):
            raise Unsupported('denominator_not_date_only')
        # One order may not satisfy the numerator predicate on only some lines.
        key_projection = deepcopy(denominator)
        expression = json.loads(con.execute('SELECT json_serialize_sql(?)', ['SELECT 1 FROM ' + _quote(dp['table'])]).fetchone()[0])
        key_ast = json.loads(con.execute('SELECT json_serialize_sql(?)', ['SELECT ' + _quote(dp['order_key']) + ' FROM ' + _quote(dp['table'])]).fetchone()[0])['statements'][0]['node']['select_list'][0]
        key_projection['select_list'] = [{**key_ast, 'alias': '_audit_key'}, {**deepcopy(extra[0]), 'alias': '_audit_selected'}]
        expression['statements'][0]['node'] = key_projection
        selected_sql = con.execute('SELECT json_deserialize_sql(?)', [json.dumps(expression)]).fetchone()[0]
        inconsistent = con.execute('SELECT COUNT(*) FROM (SELECT 1 FROM (' + selected_sql + ') s GROUP BY _audit_key '
            'HAVING COUNT(*) FILTER(WHERE _audit_selected IS NULL)>0 OR COUNT(DISTINCT _audit_selected)>1)').fetchone()[0]
        if inconsistent:
            raise Unsupported('numerator_splits_order_lines')
        raw = _evaluate(formula, {nsql: np['selected_rows'], dsql: dp['selected_rows']})
        orders = _evaluate(formula, {nsql: np['selected_orders'], dsql: dp['selected_orders']})
        if Decimal(str(raw)) != Decimal(str(record['answer'])):
            raise Unsupported('original_result_not_reproduced')
        changed = rt.round_2dec(raw) != rt.round_2dec(orders)
        return dict(report, status='shadow_grain_difference' if changed else 'no_difference', flagged=changed,
            reason='rounded_ratio_depends_on_line_multiplicity' if changed else 'same_rounded_ratio',
            numerator=np, denominator=dp, raw_answer=raw, order_weighted_answer=orders,
            status_column=name, status_literal=literal['value']['value'], status_role_documented=documented,
            status_and_question_window_verified=False, rulebook_policy_verified=False,
            program_sha256=hashlib.sha256(code.encode()).hexdigest())
    except (Unsupported, SyntaxError, KeyError, TypeError, ValueError, ArithmeticError, RecursionError, duckdb.Error) as exc:
        return {**report, 'reason': str(exc)[:240] if isinstance(exc, Unsupported) else type(exc).__name__}
    finally:
        if owned and con is not None:
            con.close()


def _walk(value):
    if isinstance(value, dict):
        yield value
        for child in value.values():
            yield from _walk(child)
    elif isinstance(value, list):
        for child in value:
            yield from _walk(child)

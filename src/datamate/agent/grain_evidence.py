"""Bounded identifier observations for an opt-in P3 prompt feature.

Full-table facts are not canonical identities, eligibility policies or answers.
"""
from __future__ import annotations

import json
import re

import duckdb

from datamate.agent.line_grain import Unsupported, _count_node, _population_proof, _quote
from datamate.agent.question_categories import normalize
from datamate.agent.semantic_verifier import explicit_order_count_intent
from datamate.compiler.documented_roles import read_documented_roles, roles_for_sheet

MAX_TOKENS = 256

NOTE = '''\n\n## Observed identifier grain (metadata, not SQL columns or an answer)
The fact below covers the whole compiled table, without date or status filters.
Repeated identifiers are not a canonical-key proof. Use the question and active
rulebook to choose the metric, scoped identity and filters.
'''

def wants_grain_fact(question):
    text = normalize(question)
    if re.search(r'%|phan tram|ti le|ty le', text):
        return bool(re.search(r'\bdon\b', text) and re.search(r'\bhuy\b', text)
                    and not re.search(r'\bdon vi\b|\bkhach\b|\bdoanh thu\b|\btien\b', text))
    return explicit_order_count_intent(question)

def business_facts(compiled, graph, con):
    """Reuse graph measurements; qualify raw-column/date/origin scope independently."""
    roles = read_documented_roles(compiled.readme_text)
    facts, decisions = [], []
    for table in sorted(compiled.tables, key=lambda t: t.table_name):
        if table.table_name not in graph.tables:
            continue
        try:
            if 'semantic_view' in table.tags:
                raise Unsupported('semantic_view_excluded')
            hints = [roles_for_sheet(roles, f, table.raw_columns) for f in table.source_files]
            if not hints or not all(any(h['role'] == 'quantity' for h in source.values()) for source in hints):
                raise Unsupported('no_documented_quantity_role')
            node = _count_node(con, 'SELECT COUNT(*) FROM ' + _quote(table.table_name))
            proof = _population_proof(compiled, con, node)
            key = proof['order_key']
            observed = [graph.columns.get('column:' + table.table_name + ':' + c, {})
                        for c in (key, key + '__ffill')]
            observed = [c for c in observed if 'identifier_observation' in c]
            if len(observed) != 1:
                raise Unsupported('graph_identifier_observation_unavailable')
            stat = observed[0]['identifier_observation']
            if (stat['nonempty_rows'] != proof['selected_rows'] or stat['empty_rows'] != 0
                    or stat['distinct_values'] != proof['selected_orders']
                    or table.row_count != proof['selected_rows']):
                raise Unsupported('graph_raw_count_disagreement')
            if proof['selected_rows'] <= proof['selected_orders']:
                raise Unsupported('identifier_is_row_unique')
            record = dict(table=table.table_name, identifier=key, documented_role='order_id',
                          repeated_values=True, raw_id_complete=True, canonical_identity_verified=False)
            facts.append(dict(record=record, proof=proof, observed_column=observed[0]['column']))
            decisions.append(dict(table=table.table_name, status='supported'))
        except (Unsupported, KeyError, TypeError, ValueError, duckdb.Error) as exc:
            decisions.append(dict(table=table.table_name, status='unknown',
                                  reason=str(exc) if isinstance(exc, Unsupported) else type(exc).__name__))
    return facts, decisions

def grain_block(question, facts, count_tokens):
    if not wants_grain_fact(question):
        return '', 'unsupported_intent'
    if len(facts) != 1:
        return '', 'no_unique_supported_table'
    block = NOTE + json.dumps(facts[0]['record'], ensure_ascii=False, sort_keys=True)
    if count_tokens(block) > MAX_TOKENS:
        return '', 'token_budget'
    return block, 'added'

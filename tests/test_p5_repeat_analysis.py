"""Voting/reproducibility must preserve ordered-list semantics and table multiplicity."""

from scripts.analyze_p5_repeat import record_difference


def test_table_row_permutation_is_distinct_from_an_ordered_list_permutation():
    table = {'id': 'q_test', 'type': 'table', 'answer': {'columns': ['name'], 'rows': [['A'], ['B']]}}
    other = {**table, 'answer': {'columns': ['name'], 'rows': [['B'], ['A']]}}
    assert record_difference(table, other) == 'table_row_permutation'
    left = {'id': 'q_test', 'type': 'list', 'answer': ['A', 'B']}
    right = {**left, 'answer': ['B', 'A']}
    assert record_difference(left, right) == 'ordered_list_permutation'


def test_table_multiplicity_and_list_membership_changes_are_not_permutations():
    table = {'id': 'q_test', 'type': 'table', 'answer': {'columns': ['name'], 'rows': [['A'], ['A']]}}
    other = {**table, 'answer': {'columns': ['name'], 'rows': [['A'], ['B']]}}
    assert record_difference(table, other) == 'value_or_type_difference'
    left = {'id': 'q_test', 'type': 'list', 'answer': ['A', 'B']}
    assert record_difference(left, {**left, 'answer': ['A', 'C']}) == 'value_or_type_difference'
    assert record_difference(left, left) == 'identical'

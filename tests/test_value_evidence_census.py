import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
from value_evidence_census import sql_literals  # noqa: E402

from datamate.agent.knowledge_graph import gate_values as gate  # noqa: E402


def test_sql_literals_keep_entity_names_only():
    code = """q = '''SELECT * FROM t WHERE "Tên" ILIKE '%coca cola%' AND "__order_status" = 'cancelled'
    AND "Ngày__date" BETWEEN '2025-10-01' AND '2025-10-31' AND x = 'O''Neil' AND fmt = '%Y-%m' '''"""
    assert sql_literals(code) == ['coca cola', "O'Neil"]


def test_value_evidence_prompt_is_additive_and_bounded():
    from types import SimpleNamespace
    from datamate.agent.graph_path import GuardedValueEvidenceOrchestrator

    orch = object.__new__(GuardedValueEvidenceOrchestrator)
    orch.backend = SimpleNamespace(tokenizer=SimpleNamespace(encode=lambda s, add_special_tokens: s.split()))
    orch.retrieved = {}
    q = {'id': 'q_1', 'question': 'mau gia lap beta'}
    orch.graph = SimpleNamespace(retrieve=lambda text: {'value_matches': []})
    assert orch.augment_question_prompt(None, q, 'BASE') == 'BASE'
    matches = [{'table': 't', 'column': 'c', 'value': f'Mẫu giả lập Beta {i}', 'observed_rows': 1} for i in range(12)]
    orch.graph = SimpleNamespace(retrieve=lambda text: {'value_matches': matches})
    prompt = orch.augment_question_prompt(None, q, 'BASE')
    assert prompt.startswith('BASE\n\n## Observed values') and len(orch.retrieved['q_1']) == 8
    assert 'Mẫu giả lập Beta 0' in prompt and 'Mẫu giả lập Beta 8' not in prompt

    from datamate.agent.graph_path import GuardedValueEvidenceV2Orchestrator
    v2 = object.__new__(GuardedValueEvidenceV2Orchestrator)
    v2.backend, v2.retrieved = orch.backend, {}
    v2.graph = SimpleNamespace(retrieve=lambda text: {'value_matches': [
        {'value': 'hộp'}, {'value': 'Hộp'}, {'value': 'Mẫu giả lập Beta'}]})
    v2.augment_question_prompt(None, {'id': 'q_2', 'question': 'giá một hộp mau gia lap beta'}, 'BASE')
    assert [v['value'] for v in v2.retrieved['q_2']] == ['Hộp', 'Mẫu giả lập Beta']

    from datamate.agent.graph_path import GuardedValuesTimeOfDayOrchestrator
    from datamate.agent.semantic_repair import TIME_OF_DAY_NOTE
    both = object.__new__(GuardedValuesTimeOfDayOrchestrator)
    both.backend, both.retrieved, both.graph = orch.backend, {}, v2.graph
    plain = v2.augment_question_prompt(None, {'id': 'q_3', 'question': 'giá hộp'}, 'BASE')
    assert both.augment_question_prompt(None, {'id': 'q_3', 'question': 'giá hộp'}, 'BASE') == plain
    shift = both.augment_question_prompt(None, {'id': 'q_4', 'question': 'doanh thu ca sáng'}, 'BASE')
    assert shift.endswith(TIME_OF_DAY_NOTE) and '## Observed values' in shift

    from datamate.agent.graph_path import DOCUMENT_DATE_NOTE, GuardedValuesV3Orchestrator
    v3 = object.__new__(GuardedValuesV3Orchestrator)
    v3.backend, v3.retrieved = orch.backend, {}
    v3.graph = SimpleNamespace(retrieve=lambda text: {'value_matches': [
        {'value': 'hộp'}, {'value': 'Hapacol 250 hộp'}, {'value': 'Hapacol  250 hộp'}]})
    p = v3.augment_question_prompt(None, {'id': 'q_5', 'question': 'giá nhập Hapacol 250 hộp'}, 'BASE')
    assert [v['value'] for v in v3.retrieved['q_5']] == ['Hapacol 250 hộp', 'Hapacol  250 hộp']
    assert 'differ between tables' in p and p.endswith(DOCUMENT_DATE_NOTE)
    assert not v3.augment_question_prompt(None, {'id': 'q_6', 'question': 'doanh thu Hapacol'}, 'BASE').endswith(DOCUMENT_DATE_NOTE)


def test_gate_caps_records_then_tokens():
    values = [{'value': 'x' * 10} for _ in range(12)]
    assert len(gate(values, len)) == 8
    assert 0 < len(gate(values, lambda s: len(s) * 10)) < 8

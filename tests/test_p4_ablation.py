import pytest

from scripts.research_benchmark import validate_p4_pair


def test_p4_pair_gate_before_gpu(monkeypatch):
    a = dict(experiment='p4_semantic_views', name='off', semantic_views_enabled=False,
             p4_gate_status='blocked', max_tokens=640, question_ids=['q_1', 'q_2'])
    b = {**a, 'name': 'on', 'semantic_views_enabled': True}
    monkeypatch.setenv('VLLM_BATCH_INVARIANT', '1')
    with pytest.raises(ValueError, match='not qualified'):
        validate_p4_pair(a, b)
    a['p4_gate_status'] = b['p4_gate_status'] = 'qualified'
    validate_p4_pair(a, b)
    bad = {**b, 'max_tokens': 1536}
    with pytest.raises(ValueError, match='differ only'):
        validate_p4_pair(a, bad)
    with pytest.raises(ValueError, match='differ only'):
        validate_p4_pair(a, {**b, 'question_ids': ['q_2', 'q_1']})
    monkeypatch.delenv('VLLM_BATCH_INVARIANT')
    with pytest.raises(ValueError, match='VLLM_BATCH_INVARIANT'):
        validate_p4_pair(a, b)


def test_blocked_single_arm_stops_before_gpu_imports(tmp_path):
    from scripts.research_benchmark import run
    with pytest.raises(ValueError, match='not qualified'):
        run({'experiment': 'p4_semantic_views', 'p4_gate_status': 'blocked'}, tmp_path, tmp_path / 'out')
    assert not (tmp_path / 'out').exists()


def test_p4_scope_is_fixed_in_both_arms(monkeypatch):
    monkeypatch.setenv('VLLM_BATCH_INVARIANT', '1')
    a = dict(experiment='p4_semantic_views', name='off', semantic_views_enabled=False,
             semantic_views_scope='order_lines', p4_gate_status='qualified')
    b = {**a, 'name': 'on', 'semantic_views_enabled': True}
    validate_p4_pair(a, b)
    with pytest.raises(ValueError, match='differ only'):
        validate_p4_pair(a, {**b, 'semantic_views_scope': 'all'})
    with pytest.raises(ValueError, match='Unsupported P4'):
        validate_p4_pair({**a, 'semantic_views_scope': 'typo'}, {**b, 'semantic_views_scope': 'typo'})

"""Synthetic CPU checks: no model, development labels or prospective GPU claims."""

from copy import deepcopy
from dataclasses import asdict
import json
from pathlib import Path
from types import SimpleNamespace
import sys

import duckdb
import pytest

from datamate.agent.executor import ExecutionOutcome
from datamate.agent.graph_path import GuardedValuesTimeOfDayOrchestrator
from datamate.agent.generation_evidence import native_generate
from datamate.agent.self_consistency import (
    SelfConsistencyOrchestrator, _PathBackend, trace_attempts, typed_vote_key, vote_three,
)
from datamate.agent.vllm_backend import VLLMChatBackend, VLLMConfig
from datamate.eval_pa import match_table
from datamate.provenance import inference_source_fingerprint
from scripts.research_benchmark import package_evidence, validate_config


CASES = json.loads((Path(__file__).parent / 'fixtures/p5_vote_cases.json').read_text())['cases']


@pytest.mark.parametrize('case', CASES, ids=lambda c: c['name'])
def test_typed_vote_fixtures(case):
    result, meta = vote_three(case['candidates'], 'q_fixture')
    assert meta['selected_index'] == case['expected_selected_index']
    assert result['type'] == case['expected_type']
    assert meta['denominator'] == 3


def test_unknown_reference_positional_fallback_does_not_merge_swapped_columns():
    a = dict(columns=['A', 'B'], rows=[[1, 2]])
    c = dict(columns=['B', 'A'], rows=[[2, 1]])
    reference = dict(columns=['X', 'Y'], rows=[[1, 2]])
    assert not match_table(c, reference) and match_table(a, reference)
    candidates = [dict(candidate_index=i, execution_ok=True,
                       record=dict(id='q', type='table', answer=answer)) for i, answer in enumerate([c, a, a])]
    result, meta = vote_three(candidates, 'q')
    assert meta['selected_index'] == 1
    assert match_table(result['answer'], reference)


def test_row_multiset_and_typed_cells():
    def key(rows): return typed_vote_key(dict(id='q', type='table', answer=dict(columns=['A'], rows=rows)), 'q')
    assert key([[1], [2], [1]]) == key([[2], [1.0], [1]])
    assert key([[1], [1]]) != key([[1]])
    assert key([[False]]) != key([[0]])
    assert key([[None]]) is None


@pytest.mark.parametrize('record', [dict(id='other', type='number', answer=1),
    dict(id='q', type='number', answer=True), dict(id='q', type='number', answer=float('nan')),
    dict(id='q', type='boolean', answer=0), dict(id='q', type='date', answer='2026-02-30'),
    dict(id='q', type='number', answer=1, reason=None), dict(id='q', type='list', answer=[{}]),
    dict(id='q', type='table', answer=dict(columns=['A'], rows=[[1, 2]]))])
def test_malformed_records_never_vote(record):
    assert typed_vote_key(record, 'q') is None


def test_voter_requires_three_paths_and_never_reorders_candidates():
    with pytest.raises(ValueError): vote_three([], 'q')
    with pytest.raises(ValueError): vote_three([dict(candidate_index=i) for i in [1, 0, 2]], 'q')


class Tokenizer:
    def encode(self, text, **kwargs): return [ord(c) for c in text]
    def apply_chat_template(self, messages, **kwargs): return '|'.join(m['content'] for m in messages)


class NativeLLM:
    def __init__(self, bad=None): self.calls, self.bad = [], bad
    def generate(self, prompts, *, sampling_params, **kwargs):
        self.calls.append(sampling_params)
        if self.bad == 'raise': raise RuntimeError('synthetic generation failure')
        results = [SimpleNamespace(prompt=p, prompt_token_ids=Tokenizer().encode(p),
            outputs=[SimpleNamespace(index=i, text=f'child {i}', token_ids=[i],
                                     finish_reason='stop', stop_reason=None)
                     for i in reversed(range(sampling_params.n))]) for p in prompts]
        if self.bad == 'indices': results[0].outputs[0].index = 7
        if self.bad == 'prompt': results[0].prompt = 'wrong'
        if self.bad == 'tokens': results[0].prompt_token_ids = [999]
        if self.bad == 'count': results.pop()
        if self.bad == 'limit': results[0].outputs[0].token_ids = [1] * 641
        return results


def native_backend(monkeypatch, tmp_path, bad=None):
    monkeypatch.setitem(sys.modules, 'vllm', SimpleNamespace(SamplingParams=SimpleNamespace))
    backend = object.__new__(VLLMChatBackend)
    backend.cfg = VLLMConfig('fake', max_model_len=32768, seed=1009, temperature=.3, enable_thinking=False)
    backend.tokenizer, backend.llm = Tokenizer(), NativeLLM(bad)
    backend.generation_calls, backend._lora_reqs = 0, {}
    backend.generation_evidence_dir = tmp_path
    return backend


def test_native_three_orders_indices_counts_children_and_preserves_k1(monkeypatch, tmp_path):
    backend = native_backend(monkeypatch, tmp_path)
    conversations = [[dict(role='user', content='hello')]]
    assert backend.generate_candidates_batch(conversations) == [['child 0'], ['child 1'], ['child 2']]
    assert backend.generation_calls == 1
    assert [m[0]['effective_seed'] for m in backend.last_candidate_metadata] == [1009, 1010, 1011]
    assert backend.generate_batch(conversations, max_tokens=640) == ['child 0']
    assert backend.last_generation_metadata[0]['sampling']['n'] == 1
    assert backend.generation_calls == 2
    assert [p.n for p in backend.llm.calls] == [3, 1]
    assert len(json.loads((tmp_path/'call_000001.json').read_text())['outputs'][0]['candidates']) == 3


@pytest.mark.parametrize('bad', ['indices', 'prompt', 'tokens', 'count', 'limit', 'raise'])
def test_bad_native_response_keeps_attempt_evidence_and_fails(monkeypatch, tmp_path, bad):
    backend = native_backend(monkeypatch, tmp_path, bad)
    with pytest.raises((ValueError, RuntimeError)):
        backend.generate_candidates_batch([[dict(role='user', content='hello')]])
    evidence = json.loads((tmp_path/'call_000001.json').read_text())
    assert evidence['sampling']['n'] == 3 and evidence['requested_sequences'] == 3
    assert evidence['status'] == ('generation_failed' if bad == 'raise' else 'returned')
    assert backend.generation_calls == len(backend.llm.calls) == 1


def test_context_skip_has_no_native_call(monkeypatch, tmp_path):
    backend = native_backend(monkeypatch, tmp_path)
    backend.cfg.max_model_len = 641
    outputs = backend.generate_candidates_batch([[dict(role='user', content='too long')]])
    assert outputs[0] == outputs[1] == outputs[2]
    assert backend.generation_calls == 0
    assert backend.last_candidate_metadata[2][0]['reason'] == 'context_budget'
    assert not list(tmp_path.iterdir())


def test_native_evidence_precedes_call_and_never_overwrites_previous_evidence(tmp_path):
    path, calls = tmp_path/'call.json', []
    def generate(*args, **kwargs):
        assert json.loads(path.read_text())['status'] == 'started'
        calls.append(1)
        return None
    params = SimpleNamespace(n=3, temperature=.3, top_p=1, seed=0, max_tokens=640)
    assert native_generate(SimpleNamespace(generate=generate), ['prompt'], params, evidence_path=path) is None
    evidence = path.read_bytes()
    assert json.loads(evidence)['raw_response_repr'] == 'None'
    with pytest.raises(FileExistsError):
        native_generate(SimpleNamespace(generate=generate), ['prompt'], params, evidence_path=path)
    assert path.read_bytes() == evidence and len(calls) == 1


ORIGINAL = "n=con.execute('SELECT COUNT(*) FROM order_lines').fetchone()[0]\nRESULT={'type':'number','answer':n}"
REPAIRED = 'n=con.execute(\'SELECT COUNT(DISTINCT "Mã đơn hàng") FROM order_lines\').fetchone()[0]\nRESULT={"type":"number","answer":n}'


class Backend:
    """Deterministic seed-coupled test backend; actual GPU coupling remains unproven."""
    def __init__(self, seed=0, fail=False):
        self.cfg = SimpleNamespace(seed=seed, temperature=.3, enable_thinking=False)
        self.tokenizer, self.calls, self.generation_calls = Tokenizer(), [], 0
        self.fail = fail
    def _outputs(self, convs):
        return ['```python\n' + ('FAIL' if len(c) == 2 and i == 0 else
                (REPAIRED if len(c) > 2 and 'POSSIBLE semantic risk' in c[-1]['content'] else ORIGINAL))
                + '\n```' for i, c in enumerate(convs)]
    def generate_candidates_batch(self, convs, **kwargs):
        self.calls.append((3, len(convs), self.cfg.seed)); self.generation_calls += 1
        self.last_candidate_metadata = [[dict(tokens_generated=7, native_call=self.generation_calls,
            sampling=dict(n=3, seed=self.cfg.seed), candidate_index=i) for _ in convs] for i in range(3)]
        return [self._outputs(convs) for _ in range(3)]
    def generate_batch(self, convs, **kwargs):
        self.calls.append((1, len(convs), self.cfg.seed)); self.generation_calls += 1
        if self.fail: raise RuntimeError('repair failed')
        self.last_generation_metadata = [dict(tokens_generated=7, native_call=self.generation_calls,
            sampling=dict(n=1, seed=self.cfg.seed)) for _ in convs]
        return self._outputs(convs)


class Pool:
    def execute(self, *, code, question_id, **kwargs):
        ok = code != 'FAIL'
        return ExecutionOutcome(ok=ok, record=dict(id=question_id, type='number',
            answer=2 if 'DISTINCT' in code else 3) if ok else None,
            stdout='', error=None if ok else 'synthetic failure', elapsed_ms=1, code=code)
    def close(self): pass


@pytest.fixture
def business(tmp_path, monkeypatch):
    monkeypatch.setattr('datamate.agent.orchestrator.PersistentSandboxPool', lambda **kwargs: Pool())
    class Graph:
        sha256 = 'synthetic'
        def __init__(self, *args): pass
        def retrieve(self, question): return dict(value_matches=[])
    monkeypatch.setattr('datamate.agent.graph_path.BusinessGraph', Graph)
    db = tmp_path/'synthetic.duckdb'
    with duckdb.connect(str(db)) as con:
        con.execute('CREATE TABLE order_lines("Mã đơn hàng" VARCHAR, "Tên hàng" VARCHAR)')
        con.execute("INSERT INTO order_lines VALUES ('A','x'),('A','y'),('B','z')")
    return SimpleNamespace(db_path=db, dossier_markdown='order_lines', global_min_date='2025-01-01',
        global_max_date='2026-01-15', tables=[SimpleNamespace(table_name='order_lines',
        raw_columns=['Mã đơn hàng', 'Tên hàng'], shadow_columns={}, date_columns=[])])


def questions(n):
    return [dict(id=f'q_{i}', business_id='synthetic', as_of_date='2026-01-15',
                 question='Có bao nhiêu đơn hàng?') for i in range(n)]


@pytest.mark.parametrize('seed', [0, 1009])
def test_three_whole_business_paths_have_symmetric_repairs_and_once_only_cost(business, seed):
    backend = Backend(seed)
    agent = SelfConsistencyOrchestrator(backend, max_gen_tokens=640)
    try: traces = agent.solve_business_questions(business, 'Live rules', None, questions(20))
    finally: agent.close()
    assert backend.calls == [(3, 20, seed), (1, 1, seed), (1, 16, seed),
                            (1, 1, seed+1), (1, 16, seed+1), (1, 1, seed+2), (1, 16, seed+2)]
    assert backend.cfg.seed == seed and backend.cfg.temperature == .3
    attempts = [a for t in traces for a in trace_attempts(t)]
    assert len(attempts) == 60 + 3 + 48
    assert sum(a['generation']['tokens_generated'] for a in attempts) == 111 * 7
    assert backend.generation_calls == 7
    for trace in traces:
        assert trace.consensus_status == 'k3_typed_quorum'
        assert len(trace_attempts(trace)) <= 9
        assert trace.task_contract['self_consistency_v1']['selected_index'] == 0
    paths = [t.task_contract['self_consistency_v1']['candidates'] for t in traces]
    assert [sum(any(a.get('phase') == 'semantic_repair_v1' for a in row[i]['sql_attempts'])
                for row in paths) for i in range(3)] == [16, 16, 16]
    # Control still runs the existing P3 class, with an identical path-0 outcome/stages.
    baseline = GuardedValuesTimeOfDayOrchestrator(Backend(seed), max_gen_tokens=640)
    try: single = baseline.solve_business_questions(business, 'Live rules', None, questions(20))
    finally: baseline.close()
    for actual, row in zip(single, paths):
        assert asdict(actual)['final_record'] == row[0]['final_record']
        assert actual.sql_code == row[0]['sql_code']
        assert [a.get('phase') for a in actual.sql_attempts] == [a.get('phase') for a in row[0]['sql_attempts']]


def test_request_state_restored_after_failure(business):
    backend = Backend(1009, fail=True)
    agent = SelfConsistencyOrchestrator(backend, max_gen_tokens=640)
    try:
        with pytest.raises(RuntimeError, match='repair failed'):
            agent.solve_business_questions(business, 'Live rules', None, questions(1))
        assert agent.backend is backend
        assert backend.cfg.seed == 1009 and backend.cfg.temperature == .3
    finally: agent.close()


def test_cached_initial_requires_identical_prompt_and_budget():
    backend, state = Backend(), {}
    convs = [[dict(role='user', content='initial')]]
    _PathBackend(backend, state, 0).generate_batch(convs, role='sql', max_tokens=640)
    with pytest.raises(ValueError, match='prompts/order/budget'):
        _PathBackend(backend, state, 1).generate_batch(convs, role='sql', max_tokens=639)
    assert backend.generation_calls == 1


def config():
    return dict(experiment='p5_controller', model='Qwen/Qwen3-14B',
        revision='40c069824f4251a91eefaf281ebe4c544efd3e18', backend='vllm', seed=0,
        mode='semantic_sql_repair_guarded_values_v2_time_of_day_k3', temperature=.3,
        context_tokens=32768, max_tokens=640, thinking=False, repair=True, semantic_views_enabled=False,
        p5_gate_status='awaiting_independent_review', gpu_launch_approved=False)


def test_gpu_gate_is_blocked_before_engine_load(monkeypatch):
    with pytest.raises(ValueError, match='blocked'): validate_config(config())
    monkeypatch.setenv('VLLM_BATCH_INVARIANT', '1')
    monkeypatch.setenv('VLLM_USE_FLASHINFER_SAMPLER', '0')
    approved = dict(config(), p5_gate_status='qualified', gpu_launch_approved=True,
                    inference_source_sha256=inference_source_fingerprint())
    validate_config(approved)
    for key, value in [('experiment', 'other'), ('seed', True), ('seed', 1), ('thinking', True),
                       ('max_tokens', 641), ('temperature', 0), ('semantic_views_enabled', True)]:
        with pytest.raises(ValueError): validate_config(dict(approved, **{key: value}))
    with pytest.raises(ValueError, match='inference code'):
        validate_config(dict(approved, inference_source_sha256='stale'))


@pytest.mark.parametrize('answers, selected', [([1, 2, 3], None), ([1, 2, 2], 1)])
def test_controller_retains_nonwinning_paths_and_never_uses_primary_fallback(business, monkeypatch, answers, selected):
    class Divergent(Backend):
        def generate_candidates_batch(self, convs, **kwargs):
            super().generate_candidates_batch(convs, **kwargs)
            return [[f'```python\nRESULT={answer}\n```' for _ in convs] for answer in answers]
        def generate_batch(self, *args, **kwargs):
            raise AssertionError('No generation is allowed after the initial wave in this fixture')
    def execute(self, *, code, question_id, **kwargs):
        return ExecutionOutcome(ok=True, record=dict(id=question_id, type='number', answer=int(code.split('=')[1])),
                                stdout='', error=None, elapsed_ms=0, code=code)
    monkeypatch.setattr(Pool, 'execute', execute)
    backend = Divergent()
    actor = SelfConsistencyOrchestrator(backend, max_gen_tokens=640)
    try: trace = actor.solve_business_questions(business, 'Active rules', None, questions(1))[0]
    finally: actor.close()
    contract = trace.task_contract['self_consistency_v1']
    assert contract['selected_index'] == selected
    assert [t['final_record']['answer'] for t in contract['candidates']] == answers
    assert len(trace_attempts(trace)) == 3 and backend.generation_calls == 1
    assert trace.final_record == (dict(id='q_0', type='abstain') if selected is None
                                  else dict(id='q_0', type='number', answer=2))
    assert contract['diagnostic_path0_fallback']['answer'] == (1 if selected is None else 2)


def test_native_journals_enter_hashed_result_archive(tmp_path):
    for name in ['config', 'summary', 'runtime', 'progress']:
        (tmp_path/f'{name}.json').write_text('{}')
    (tmp_path/'submission.jsonl').write_text('')
    (tmp_path/'native_calls').mkdir()
    (tmp_path/'native_calls/call_000001.json').write_text('{"status":"returned"}')
    package_evidence(tmp_path)
    manifest = json.loads((tmp_path/'manifest.json').read_text())
    assert 'native_calls/call_000001.json' in manifest['files']

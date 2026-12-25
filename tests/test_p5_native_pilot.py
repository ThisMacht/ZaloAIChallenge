import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace

import pytest

import scripts.p5_native_pilot as pilot
from scripts.p5_native_pilot import WAVES, assess_process, inspect_weights, run_waves, token_sha
from scripts.stage_p5_native_pilot import LAUNCH


def inputs():
    rows = [dict(question_id=f'q_{i}', business_id=f'biz_{i // 2}', prompt=f'prompt {i}',
                 prompt_sha256=hashlib.sha256(f'prompt {i}'.encode()).hexdigest(), tokens=2) for i in range(32)]
    config = dict(prompt_token_sha256={r['question_id']: token_sha([1, i]) for i, r in enumerate(rows)})
    return rows, config


class FakeLLM:
    def __init__(self, corrupt=None):
        self.calls = []
        self.corrupt = corrupt

    def generate(self, prompts, *, sampling_params, use_tqdm):
        assert use_tqdm is False
        self.calls.append(sampling_params)
        results = []
        for i, prompt in enumerate(prompts):
            children = [SimpleNamespace(index=child, token_ids=[1 if sampling_params.temperature == 0 else sampling_params.seed + child + 2],
                                        text='```python\nRESULT = 1\n```', finish_reason='stop', stop_reason=None)
                        for child in reversed(range(sampling_params.n))]
            results.append(SimpleNamespace(prompt=prompt, prompt_token_ids=[1, i], outputs=children))
        if self.corrupt == 'cardinality':
            results.pop()
        elif self.corrupt == 'indices':
            results[0].outputs[0].index = 9
        elif self.corrupt == 'prompt':
            results[0].prompt = 'different'
        elif self.corrupt == 'input_tokens':
            results[0].prompt_token_ids = [2, 3]
        elif self.corrupt == 'decode_limit':
            results[0].outputs[0].token_ids = [1] * 641
        return results


def test_native_waves_count_all_children_and_preserve_seed_coupling(tmp_path):
    rows, config = inputs()
    llm = FakeLLM()
    summary = run_waves(llm, rows, config, tmp_path, SimpleNamespace, memory=lambda: 'fake CPU telemetry')
    assert len(llm.calls) == 6
    assert sum(s['sequences'] for s in summary) == 320
    assert [(p.n, p.seed, p.temperature, p.max_tokens) for p in llm.calls] == [
        (w['n'], w['seed'], w['temperature'], 640) for w in WAVES]
    assert all(s['native_calls'] == 1 for s in summary)
    verdict = assess_process(tmp_path)
    assert verdict['coupling_pass']
    assert all(len(qids) == 32 for qids in verdict['distinct_triples'].values())
    wave = json.loads((tmp_path / 'wave_2.json').read_text())
    assert [c['index'] for c in wave[0]['candidates']] == [0, 1, 2]
    assert [c['effective_seed'] for c in wave[0]['candidates']] == [0, 1, 2]
    assert wave[0]['candidates'][0]['ast_sha256'] is not None


@pytest.mark.parametrize('bad', ['cardinality', 'indices', 'prompt', 'input_tokens', 'decode_limit'])
def test_native_wave_fails_closed_on_bad_response(tmp_path, bad):
    rows, config = inputs()
    with pytest.raises(ValueError):
        run_waves(FakeLLM(bad), rows, config, tmp_path, SimpleNamespace, memory=lambda: None)
    assert not (tmp_path / 'wave_0.json').exists()
    evidence = json.loads((tmp_path / 'native_call_0.json').read_text())
    assert evidence['status'] == 'returned'
    assert evidence['validation'] == 'not_performed'
    assert evidence['requested_sequences'] == 32
    assert evidence['outputs']


@pytest.mark.parametrize('wave', [2, 4, 5])
def test_coupling_mismatch_is_not_hidden(tmp_path, wave):
    rows, config = inputs()
    run_waves(FakeLLM(), rows, config, tmp_path, SimpleNamespace, memory=lambda: None)
    path = tmp_path / f'wave_{wave}.json'
    records = json.loads(path.read_text())
    records[0]['candidates'][0]['token_ids'] = [999]
    path.write_text(json.dumps(records))
    assert not assess_process(tmp_path)['coupling_pass']


@pytest.mark.parametrize('bad', [None, 'checksum', 'missing_shard'])
def test_weight_inspection_uses_release_hash_not_cache_filename(tmp_path, monkeypatch, bad):
    blob = tmp_path / ('a' * 64)
    blob.write_bytes(b'fixture')
    (tmp_path / 'shard.safetensors').symlink_to(blob)
    (tmp_path / 'model.safetensors.index.json').write_text(json.dumps({'weight_map': {'weight': 'shard.safetensors'}}))
    class Header:
        def __enter__(self): return self
        def __exit__(self, *args): pass
        def keys(self): return ['weight']
        def get_slice(self, key): return SimpleNamespace(get_shape=lambda: [3, 4])
        def get_tensor(self, key): raise AssertionError('Weights must not be materialized')
    monkeypatch.setitem(sys.modules, 'safetensors', SimpleNamespace(safe_open=lambda *a, **k: Header()))
    expected = {'shard.safetensors': hashlib.sha256(b'fixture').hexdigest()}
    if bad == 'checksum': expected['shard.safetensors'] = '0' * 64
    if bad == 'missing_shard': expected = {}
    if bad:
        with pytest.raises(ValueError, match='release SHA256|inventory differs'):
            inspect_weights(tmp_path, expected)
        return
    result = inspect_weights(tmp_path, expected)
    assert result['parameters'] == 12
    assert result['files']['shard.safetensors']['sha256'] == hashlib.sha256(b'fixture').hexdigest()
    (tmp_path / 'model.safetensors.index.json').write_text(json.dumps({'weight_map': {'other': 'shard.safetensors'}}))
    with pytest.raises(ValueError, match='keys differ'):
        inspect_weights(tmp_path, expected)


def test_launcher_is_syntax_valid_and_has_no_full610_or_label_read_path():
    compile('from pathlib import Path\n' + LAUNCH, '<pilot launcher>', 'exec')
    assert 'answers.jsonl' not in LAUNCH
    assert 'full610_approved=False' in LAUNCH
    assert 'for number in (1, 2)' in LAUNCH


@pytest.mark.parametrize('bad', [None, 'revision', 'missing_hash', 'no_weights'])
def test_release_weight_metadata_is_bound_to_revision_and_content_hash(monkeypatch, bad):
    from types import ModuleType
    from scripts.stage_p5_native_pilot import release_weight_checksums
    calls = []
    def info(model, **kwargs):
        calls.append((model, kwargs))
        return SimpleNamespace(sha='other' if bad == 'revision' else 'pinned',
            siblings=[] if bad == 'no_weights' else [SimpleNamespace(rfilename='shard.safetensors',
                lfs=None if bad == 'missing_hash' else SimpleNamespace(sha256='1' * 64))])
    hub = ModuleType('huggingface_hub')
    hub.HfApi = lambda: SimpleNamespace(model_info=info)
    monkeypatch.setitem(sys.modules, 'huggingface_hub', hub)
    if bad:
        with pytest.raises(ValueError): release_weight_checksums('model', 'pinned')
    else:
        assert release_weight_checksums('model', 'pinned') == {'shard.safetensors': '1' * 64}
    assert calls == [('model', dict(revision='pinned', files_metadata=True))]


@pytest.mark.parametrize('bad', [None, 'source', 'input', 'scope', 'tokens', 'waves', 'unapproved', 'design_only', 'full610', 'weight_hashes'])
def test_pilot_admission_guards_before_loading_engine(tmp_path, monkeypatch, bad):
    rows, cfg = inputs()
    raw = ('\n'.join(json.dumps(r) for r in rows) + '\n').encode()
    protocol = dict(protocol_revision=1, gpu_launch_approved=True, runnable=True, status='NATIVE_PILOT_STAGED', future_full610=dict(approved=False),
                    pilot=dict(inputs_sha256=hashlib.sha256(raw).hexdigest(),
                               question_ids=[r['question_id'] for r in rows], waves=WAVES))
    cfg.update(model='Qwen/Qwen3-14B', revision='40c069824f4251a91eefaf281ebe4c544efd3e18',
               backend='vllm', context_tokens=32768, max_tokens=640, thinking=False,
               semantic_views_enabled=False, pins=pilot.PINS, waves=WAVES, inference_source_sha256='fixture',
               model_weight_sha256={'shard.safetensors': '1' * 64})
    monkeypatch.setattr(pilot, 'inference_source_fingerprint', lambda: 'fixture')
    if bad == 'source': cfg['inference_source_sha256'] = 'other'
    if bad == 'input': raw += b'\n'
    if bad == 'scope': cfg['semantic_views_enabled'] = True
    if bad == 'tokens': cfg['prompt_token_sha256'] = {}
    if bad == 'waves': cfg['waves'] = WAVES[:-1]
    if bad == 'unapproved': protocol['gpu_launch_approved'] = False
    if bad == 'design_only': protocol['runnable'] = False
    if bad == 'full610': protocol['future_full610']['approved'] = True
    if bad == 'weight_hashes': cfg.pop('model_weight_sha256')
    (tmp_path / 'config.json').write_text(json.dumps(cfg))
    (tmp_path / 'protocol.json').write_text(json.dumps(protocol))
    (tmp_path / 'probe_inputs.jsonl').write_bytes(raw)
    if bad:
        with pytest.raises(ValueError): pilot.read_inputs(tmp_path)
    else:
        admitted, data = pilot.read_inputs(tmp_path)
        assert len(data) == 32 and admitted['semantic_views_enabled'] is False


def test_renamed_table_fixture_and_reference_counterexample():
    from datamate.agent.executor import answers_equivalent
    def table(cols, row):
        return dict(id='q_fixture', type='table', answer=dict(columns=cols, rows=[row]))
    a, renamed, reordered = table(['A', 'B'], [1, 2]), table(['X', 'Y'], [1, 2]), table(['B', 'A'], [2, 1])
    assert answers_equivalent(a, renamed)
    assert answers_equivalent(a, reordered)
    assert not answers_equivalent(reordered, renamed)
    # This records scorer limits only; no controller/voter is implemented by the native pilot.


def test_stage_and_standalone_check_only_without_model_or_labels(tmp_path, monkeypatch):
    import scripts.stage_p5_native_pilot as staging
    import scripts.audit_p5_prompts as auditor
    from datamate.provenance import inference_source_fingerprint
    from types import ModuleType
    repo = tmp_path / 'repo'
    package = repo / 'src/datamate'; package.mkdir(parents=True)
    source_root = Path(__file__).resolve().parents[1]
    (package / '__init__.py').write_text('')
    (package / 'provenance.py').write_bytes((source_root / 'src/datamate/provenance.py').read_bytes())
    (repo / 'scripts').mkdir()
    for name in ('p5_native_pilot.py', 'research_benchmark.py'):
        (repo / 'scripts' / name).write_bytes((source_root / 'scripts' / name).read_bytes())
    rows, _ = inputs()
    raw = ('\n'.join(json.dumps(r) for r in rows) + '\n').encode()
    (repo / 'prompts.jsonl').write_bytes(raw)
    protocol = dict(protocol_revision=1, gpu_launch_approved=True, future_full610=dict(approved=False),
        inference_source_sha256=inference_source_fingerprint(package), model='Qwen/Qwen3-14B',
        revision='40c069824f4251a91eefaf281ebe4c544efd3e18',
        pilot=dict(inputs='prompts.jsonl', inputs_sha256=hashlib.sha256(raw).hexdigest(),
                   question_ids=[r['question_id'] for r in rows], waves=WAVES))
    directory = repo / 'outputs/p5_k3_pilot'; directory.mkdir(parents=True)
    (directory / 'protocol.json').write_text(json.dumps(protocol))
    transformer = ModuleType('transformers')
    transformer.AutoTokenizer = SimpleNamespace(from_pretrained=lambda *a, **k:
        SimpleNamespace(encode=lambda text, **kw: [1, int(text.split()[-1])]))
    monkeypatch.setitem(sys.modules, 'transformers', transformer)
    hub = ModuleType('huggingface_hub')
    hub.HfApi = lambda: SimpleNamespace(model_info=lambda *a, **k: SimpleNamespace(sha=protocol['revision'],
        siblings=[SimpleNamespace(rfilename='shard.safetensors', lfs=SimpleNamespace(sha256='1' * 64))]))
    monkeypatch.setitem(sys.modules, 'huggingface_hub', hub)
    monkeypatch.setattr(auditor, 'verify_tokenizer', lambda *args: {'tokenizer.json': 'fixture'})
    monkeypatch.setattr(staging.importlib.metadata, 'version', lambda name: pilot.PINS[name])
    monkeypatch.setattr(staging.subprocess, 'check_output', lambda *a, **k: 'fixture-commit\n')
    receipt = staging.stage(repo, tmp_path / 'handoff', tmp_path / 'tokenizer')
    env = os.environ.copy(); env.pop('PYTHONPATH', None); env.pop('PYTHONHOME', None)
    command = [sys.executable, receipt['launcher'], '--check-only']
    result = subprocess.run(command, check=True, capture_output=True, text=True, env=env)
    assert 'VERIFIED' in result.stdout and '32 prompts; no labels' in result.stdout
    bundle = Path(receipt['bundle'])
    bundle.write_bytes(bundle.read_bytes() + b'corruption')
    failed = subprocess.run(command, capture_output=True, text=True, env=env)
    assert failed.returncode != 0 and 'checksum mismatch' in failed.stderr
    with pytest.raises(FileExistsError): staging.stage(repo, tmp_path / 'handoff', tmp_path / 'tokenizer')

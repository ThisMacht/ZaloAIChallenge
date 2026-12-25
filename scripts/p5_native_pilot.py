"""Generation-only P5 native n=3 pilot. Never execute programs or read labels."""

from __future__ import annotations

import argparse
import ast
from collections import Counter
import hashlib
import importlib.metadata
import json
import math
import os
from pathlib import Path
import platform
import subprocess
import time

from datamate.provenance import inference_source_fingerprint
from scripts.research_benchmark import atomic_json, load_backend, sha256

WAVES = [
    dict(arm='greedy_initial', n=1, seed=0, temperature=0),
    dict(arm='sampled_k1', n=1, seed=0, temperature=0.3),
    dict(arm='sampled_k3', n=3, seed=0, temperature=0.3),
    dict(arm='sampled_k1', n=1, seed=1009, temperature=0.3),
    dict(arm='sampled_k3', n=3, seed=1009, temperature=0.3),
    dict(arm='greedy_repeat', n=1, seed=0, temperature=0),
]
ENV = dict(VLLM_BATCH_INVARIANT='1', VLLM_USE_FLASHINFER_SAMPLER='0',
           HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1', PYTHONNOUSERSITE='1')
CACHE_KEYS = ('VLLM_CACHE_ROOT', 'TORCHINDUCTOR_CACHE_DIR', 'TRITON_CACHE_DIR')
TELEMETRY_ENV = ('CUDA_VISIBLE_DEVICES', 'CUDA_MODULE_LOADING', 'CUBLAS_WORKSPACE_CONFIG',
    'NVIDIA_TF32_OVERRIDE', 'PYTHONHASHSEED', 'VLLM_ATTENTION_BACKEND', 'VLLM_USE_V1',
    'VLLM_WORKER_MULTIPROC_METHOD', 'VLLM_DISABLE_COMPILE_CACHE', 'VLLM_TORCH_COMPILE_LEVEL',
    'VLLM_ENABLE_V1_MULTIPROCESSING', 'TORCHINDUCTOR_FORCE_DISABLE_CACHES', 'TORCH_LOGS')
PINS = {'vllm': '0.26.0', 'torch': '2.11.0', 'transformers': '5.14.1',
        'duckdb': '1.5.4', 'pandas': '3.1.1', 'pyarrow': '26.0.1',
        'openpyxl': '3.1.5', 'python-calamine': '0.9.1',
        'tokenizers': '0.22.2', 'Jinja2': '3.1.6'}


def require(condition, message):
    if not condition:
        raise ValueError(message)


def token_sha(tokens):
    return hashlib.sha256(json.dumps(list(tokens), separators=(',', ':')).encode()).hexdigest()


def read_inputs(root):
    config = json.loads((root / 'config.json').read_text())
    protocol = json.loads((root / 'protocol.json').read_text())
    require(protocol['protocol_revision'] == 1 and protocol['gpu_launch_approved'] is True
            and protocol['runnable'] is True and protocol['status'] == 'NATIVE_PILOT_STAGED'
            and protocol['future_full610']['approved'] is False, 'Pilot-only approval required')
    require(config['model'] == 'Qwen/Qwen3-14B'
            and config['revision'] == '40c069824f4251a91eefaf281ebe4c544efd3e18'
            and config['backend'] == 'vllm' and config['context_tokens'] == 32768
            and config['max_tokens'] == 640 and config['thinking'] is False
            and config['semantic_views_enabled'] is False, 'Use frozen P3 inputs and model')
    require(config['pins'] == PINS and config['waves'] == WAVES == protocol['pilot']['waves'],
            'Pilot pins or waves changed')
    require(config['inference_source_sha256'] == inference_source_fingerprint(), 'Inference source changed')
    hashes = config.get('model_weight_sha256')
    require(isinstance(hashes, dict) and bool(hashes)
            and all(isinstance(h, str) and len(h) == 64 and all(c in '0123456789abcdef' for c in h)
                    for h in hashes.values()), 'Pinned release weight checksums are missing or malformed')
    require(sha256(root / 'probe_inputs.jsonl') == protocol['pilot']['inputs_sha256'], 'Pilot inputs changed')
    rows = [json.loads(line) for line in (root / 'probe_inputs.jsonl').read_text().splitlines()]
    require(len(rows) == 32 and len({r['question_id'] for r in rows}) == 32
            and sorted(r['question_id'] for r in rows) == sorted(protocol['pilot']['question_ids'])
            and sorted(Counter(r['business_id'] for r in rows).values()) == [2] * 16,
            'Expected frozen ordered 32-question/16-business pilot')
    for row in rows:
        require(hashlib.sha256(row['prompt'].encode()).hexdigest() == row['prompt_sha256']
                and 0 < row['tokens'] <= 32768 - 640, 'Invalid prompt hash/context')
    require(set(config['prompt_token_sha256']) == {r['question_id'] for r in rows}, 'Missing CPU token hashes')
    return config, rows


def inspect_weights(snapshot, expected_sha256):
    """Inspect safetensor headers and hash bytes, without materializing tensors."""
    from safetensors import safe_open
    index_path = snapshot / 'model.safetensors.index.json'
    index = json.loads(index_path.read_text())['weight_map']
    require(isinstance(expected_sha256, dict) and set(index.values()) == set(expected_sha256),
            'Model shard inventory differs from pinned release checksums')
    files = {'model.safetensors.index.json': dict(sha256=sha256(index_path), bytes=index_path.stat().st_size)}
    count = 0
    for name in sorted(set(index.values())):
        require(Path(name).name == name and name.endswith('.safetensors'), 'Unsafe model shard name')
        path = snapshot / name
        require(path.is_file(), 'Stage model weights before the offline pilot: ' + name)
        with safe_open(path, framework='np') as tensors:
            keys = set(tensors.keys())
            require(keys == {key for key, shard in index.items() if shard == name}, 'Shard/index keys differ')
            count += sum(math.prod(tensors.get_slice(key).get_shape()) for key in keys)
        with path.open('rb') as stream:
            digest = hashlib.file_digest(stream, 'sha256').hexdigest()
        # Cache blob identifiers need not equal the file's content SHA256.
        require(digest == expected_sha256[name], 'Model weight differs from pinned release SHA256: ' + name)
        files[name] = dict(bytes=path.stat().st_size, sha256=digest)
    return dict(parameters=count, files=files)


def gpu_snapshot():
    return subprocess.check_output(['nvidia-smi', '--query-gpu=uuid,name,driver_version,memory.total,memory.used',
                                    '--format=csv,noheader,nounits'], text=True).strip()


def run_waves(llm, rows, config, output, sampling_params, memory=gpu_snapshot):
    """One native call per wave; dependency injection keeps CPU tests GPU-free."""
    from datamate.agent.executor import extract_python_code
    prompts = [r['prompt'] for r in rows]
    summaries = []
    for number, wave in enumerate(WAVES):
        params = sampling_params(n=wave['n'], temperature=wave['temperature'], top_p=1.0,
                                 max_tokens=640, seed=wave['seed'])
        before = memory()
        started = time.perf_counter()
        from datamate.agent.generation_evidence import native_generate
        outputs = native_generate(llm, prompts, params,
                                  evidence_path=output / f'native_call_{number}.json')
        elapsed = time.perf_counter() - started
        require(len(outputs) == len(rows), 'Native request cardinality differs')
        records = []
        for row, result in zip(rows, outputs):
            require(result.prompt == row['prompt'], 'Native prompt/order changed')
            input_tokens = list(result.prompt_token_ids)
            require(len(input_tokens) == row['tokens'] and token_sha(input_tokens)
                    == config['prompt_token_sha256'][row['question_id']], 'GPU input token IDs differ from CPU')
            require(len(result.outputs) == wave['n'] and sorted(c.index for c in result.outputs)
                    == list(range(wave['n'])), 'Completion indices/cardinality differ')
            candidates = []
            for child in sorted(result.outputs, key=lambda c: c.index):
                tokens = list(child.token_ids)
                require(len(tokens) <= 640, 'Decode budget exceeded')
                code = extract_python_code(child.text)
                try:
                    tree = ast.dump(ast.parse(code), include_attributes=False) if code else None
                except (SyntaxError, ValueError):
                    tree = None
                candidates.append(dict(index=child.index, effective_seed=wave['seed'] + child.index,
                    seed_provenance='vLLM 0.26 child-seed rule; requested, not worker RNG-state measurement',
                    text=child.text, token_ids=tokens, token_sha256=token_sha(tokens),
                    finish_reason=child.finish_reason, stop_reason=child.stop_reason,
                    code=code, code_sha256=hashlib.sha256(code.encode()).hexdigest() if code else None,
                    ast_sha256=hashlib.sha256(tree.encode()).hexdigest() if tree else None))
            records.append(dict(question_id=row['question_id'], business_id=row['business_id'],
                prompt_sha256=row['prompt_sha256'], prompt_token_ids=input_tokens,
                prompt_token_sha256=token_sha(input_tokens), sampling=wave, candidates=candidates))
        name = f'wave_{number}.json'
        atomic_json(output / name, records)
        summaries.append(dict(wave=number, **wave, native_calls=1, sequences=sum(len(r['candidates']) for r in records),
            generated_tokens=sum(len(c['token_ids']) for r in records for c in r['candidates']),
            elapsed_seconds=elapsed, sampling_params_repr=repr(params),
            gpu_memory_before=before, gpu_memory_after=memory(), file=name, sha256=sha256(output / name)))
        atomic_json(output / 'progress.json', dict(completed_waves=len(summaries), waves=summaries))
        print(json.dumps(dict(event='pilot_wave_completed', **summaries[-1])), flush=True)
    return summaries


def assess_process(root):
    waves = [json.loads((root / f'wave_{i}.json').read_text()) for i in range(6)]
    def differences(a, b):
        return [x['question_id'] for x, y in zip(a, b)
                if (x['candidates'][0]['token_ids'], x['candidates'][0]['text'])
                != (y['candidates'][0]['token_ids'], y['candidates'][0]['text'])]
    greedy = differences(waves[0], waves[5])
    coupling = {str(seed): differences(waves[i], waves[i + 1]) for seed, i in [(0, 1), (1009, 3)]}
    diverse = {str(seed): [row['question_id'] for row in waves[i]
                 if len({tuple(c['token_ids']) for c in row['candidates']}) > 1]
                 for seed, i in [(0, 2), (1009, 4)]}
    return dict(greedy_repeat_mismatches=greedy, child0_mismatches=coupling, distinct_triples=diverse,
                coupling_pass=not greedy and not any(coupling.values()))


def run(root, output):
    config, rows = read_inputs(root)
    require(all(os.environ.get(k) == v for k, v in ENV.items()), 'Offline/batch-invariant env is required')
    require(not os.environ.get('PYTHONPATH') and not os.environ.get('PYTHONHOME'), 'Remove kernel path injection')
    caches = {key: Path(os.environ[key]).resolve() for key in CACHE_KEYS}
    require(len(set(caches.values())) == 3 and all(not p.exists() for p in caches.values()), 'Fresh distinct cache roots required')
    packages = {d.metadata['Name']: d.version for d in importlib.metadata.distributions() if d.metadata['Name']}
    actual = {key: importlib.metadata.version(key) for key in PINS}
    require(all(actual[k].split('+')[0] == v for k, v in PINS.items()), 'Pinned packages differ: ' + repr(actual))
    output.mkdir(parents=True, exist_ok=False)
    for path in caches.values():
        path.mkdir(parents=True, exist_ok=False)
    from huggingface_hub import snapshot_download
    from transformers import AutoTokenizer
    import torch
    require(torch.version.cuda == '13.0', 'CUDA wheel differs')
    snapshot = Path(snapshot_download(config['model'], revision=config['revision'], local_files_only=True))
    require(snapshot.name == config['revision'], 'Model snapshot revision differs')
    assets = {name: sha256(snapshot / name) for name in config['tokenizer_sha256']}
    require(assets == config['tokenizer_sha256'], 'Pinned tokenizer assets differ')
    tokenizer = AutoTokenizer.from_pretrained(snapshot, local_files_only=True)
    require(all(token_sha(tokenizer.encode(r['prompt'], add_special_tokens=False))
                == config['prompt_token_sha256'][r['question_id']] for r in rows), 'Tokenizer behavior changed')
    weights = inspect_weights(snapshot, config['model_weight_sha256'])
    require(weights['parameters'] == 14768307200 <= 15_000_000_000, 'Pinned model size differs/exceeds cap')
    other_assets = {p.relative_to(snapshot).as_posix(): sha256(p) for p in snapshot.rglob('*')
                    if p.is_file() and p.suffix != '.safetensors'}
    optional = {}
    for name in ('triton', 'flashinfer-python', 'flashinfer', 'huggingface-hub', 'safetensors'):
        try:
            optional[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            optional[name] = None
    runtime = dict(python=platform.python_version(), pid=os.getpid(), packages=packages, selected_packages={**actual, **optional},
        cuda=torch.version.cuda, gpu=gpu_snapshot(), parameters=weights['parameters'],
        model_snapshot=str(snapshot), weights=weights, model_other_assets=other_assets, tokenizer_sha256=assets,
        env={k: os.environ.get(k) for k in (*ENV, *CACHE_KEYS, *TELEMETRY_ENV)},
        fresh_cache_roots={k: str(v) for k, v in caches.items()}, worker_peak_memory='not measured; nvidia-smi samples are not peak',
        source_sha256=inference_source_fingerprint(), config_sha256=sha256(root / 'config.json'))
    atomic_json(output / 'runtime.json', runtime)
    started = time.perf_counter()
    backend = load_backend(config)
    engine_config = backend.llm.llm_engine.vllm_config
    require(engine_config.model_config.seed == 0, 'Engine seed is not 0')
    runtime.update(load_seconds=time.perf_counter() - started, engine_config_repr=repr(engine_config),
        engine_worker_processes=subprocess.check_output(['nvidia-smi', '--query-compute-apps=pid,process_name,used_gpu_memory',
                                                         '--format=csv,noheader,nounits'], text=True).strip())
    atomic_json(output / 'runtime.json', runtime)
    from vllm import SamplingParams
    waves = run_waves(backend.llm, rows, config, output, SamplingParams)
    atomic_json(output / 'summary.json', dict(**assess_process(output), native_calls=len(waves),
        generated_sequences=sum(w['sequences'] for w in waves), generated_tokens=sum(w['generated_tokens'] for w in waves),
        elapsed_generation_seconds=sum(w['elapsed_seconds'] for w in waves), labels_read=0, programs_executed=0,
        waves=waves, cache_files={key: sorted(str(p.relative_to(path)) for p in path.rglob('*') if p.is_file())
                                 for key, path in caches.items()}, cache_log_review='REQUIRED; file inventory alone does not prove cold compilation'))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    run(args.root.resolve(), args.out.resolve())

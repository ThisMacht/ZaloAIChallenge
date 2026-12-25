"""Run one immutable development-only model experiment with durable raw evidence."""

from __future__ import annotations

import argparse
import base64
import hashlib
import json
import os
from pathlib import Path
import platform
import random
import tarfile
import time

NATIVE_EVIDENCE_EXPERIMENTS = ('p5_controller', 'p6_examples', 'p5_grain_evidence')


def atomic_json(path: Path, value) -> None:
    temporary = path.with_suffix('.tmp')
    with temporary.open('w') as stream:
        json.dump(value, stream, ensure_ascii=False, indent=2)
        stream.flush()
        os.fsync(stream.fileno())
    temporary.replace(path)


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def package_evidence(root: Path) -> dict:
    """Only regular, explicitly owned evidence files enter the result archive."""
    names = ['config.json', 'summary.json', 'runtime.json', 'submission.jsonl',
             'progress.json', *[p.relative_to(root).as_posix() for directory in ('traces', 'native_calls')
                               for p in sorted((root/directory).glob('*.json'))]]
    files = {name:{'bytes':(root/name).stat().st_size,'sha256':sha256(root/name)} for name in names}
    atomic_json(root/'manifest.json', {'files':files})
    temporary = root/'evidence.partial'
    with tarfile.open(temporary,'w:gz') as archive:
        for name in [*names,'manifest.json']:
            archive.add(root/name,arcname=name,recursive=False)
    target = root/'evidence.tar.gz';temporary.replace(target)
    result={'path':str(target.resolve()),'bytes':target.stat().st_size,'sha256':sha256(target)}
    # A bounded terminal backup survives loss of ephemeral runtime files.
    if target.stat().st_size<=2*1024*1024:
        result['archive_gz_b64']=base64.b64encode(target.read_bytes()).decode()
    return result


def load_backend(config: dict):
    from datamate.agent.hf_backend import HFTransformersChatBackend
    if config.get('backend','hf')=='vllm':
        if config.get('output_style','python')!='python' or config.get('prompt_suffix') or not config.get('add_generation_prompt',True):
            raise ValueError('vLLM research backend only supports the default python output style')
        from datamate.agent.vllm_backend import VLLMChatBackend
        return VLLMChatBackend(config['model'], revision=config['revision'],
                  enable_thinking=config.get('thinking',False), seed=config.get('seed', 0),
                  temperature=config.get('temperature', 0.0),
                  max_model_len=config.get('context_tokens',32768),
                  gpu_memory_utilization=config.get('gpu_memory_utilization',0.88))
    return HFTransformersChatBackend(config['model'], revision=config['revision'],
              lora_path=config.get('lora_path'),
              batch_size=config.get('batch_size',4), enable_thinking=config.get('thinking',False),
              max_context_tokens=config.get('context_tokens',32768),
              output_style=config.get('output_style','python'),
              add_generation_prompt=config.get('add_generation_prompt',True),
              prompt_suffix=config.get('prompt_suffix',''),allow_tf32=config.get('allow_tf32'))


def validate_config(config: dict, *, split: Path | None = None) -> None:
    temperature = config.get('temperature', 0.0)
    if (type(temperature) not in (int, float) or not 0 <= temperature <= 2
            or ('temperature' in config and config.get('backend') != 'vllm')):
        raise ValueError('temperature must be a finite number in [0, 2] on the vLLM backend')
    if config.get("experiment") == "p4_semantic_views" and config.get("p4_gate_status") != "qualified":
        raise ValueError("P4 CPU invariant gate is not qualified; do not launch GPU")
    if config.get('experiment') == 'p5_grain_evidence' or 'grain_evidence_enabled' in config:
        from datamate.provenance import require_current_inference_source
        if (config.get('experiment') != 'p5_grain_evidence'
                or config.get('mode') != 'semantic_sql_repair_guarded_values_v2_time_of_day'
                or type(config.get('grain_evidence_enabled')) is not bool
                or config.get('semantic_views_enabled') is not False
                or config.get('model') != 'Qwen/Qwen3-14B'
                or config.get('revision') != '40c069824f4251a91eefaf281ebe4c544efd3e18'
                or config.get('backend') != 'vllm' or config.get('max_tokens') != 640
                or config.get('context_tokens') != 32768 or config.get('temperature') != 0.
                or type(config.get('seed')) is not int or config['seed'] != 0
                or config.get('repair') is not True or config.get('thinking') is not False
                or config.get('grain_gate_status') != 'qualified' or config.get('gpu_launch_approved') is not True):
            raise ValueError('Grain A/B requires qualified explicit P3 flags, model and budget')
        require_current_inference_source(config)
    if '_line_grain_' in config.get('mode', ''):
        from datamate.provenance import require_current_inference_source
        if (config.get('experiment') != 'p5_line_grain'
                or config['mode'] not in (
                    'semantic_sql_repair_guarded_values_v2_time_of_day_line_grain_shadow',
                    'semantic_sql_repair_guarded_values_v2_time_of_day_line_grain_guarded')
                or config.get('semantic_views_enabled') is not False):
            raise ValueError('Line-grain candidate requires an explicit P5 experiment with views off')
        require_current_inference_source(config)
    if config.get('experiment') == 'p6_examples':
        from datamate.agent.exemplars import load_bank
        from datamate.provenance import require_current_inference_source
        if (config.get('mode') not in ('semantic_sql_repair_guarded_values_v2_time_of_day',
                                      'semantic_sql_repair_guarded_values_v2_time_of_day_examples',
                                      'semantic_sql_repair_guarded_values_v2_time_of_day_examples_v2')
                or config.get('semantic_views_enabled') is not False
                or config.get('max_tokens') != 640 or config.get('context_tokens') != 32768
                or config.get('backend') != 'vllm' or config.get('temperature') != 0.0
                or config.get('model') != 'Qwen/Qwen3-14B'
                or config.get('revision') != '40c069824f4251a91eefaf281ebe4c544efd3e18'
                or type(config.get('seed')) is not int or config['seed'] != 0
                or config.get('thinking') is not False or config.get('repair') is not True
                or config.get('p6_gate_status') != 'qualified'
                or config.get('gpu_launch_approved') is not True):
            raise ValueError('P6 requires qualified frozen greedy P3 with explicit views off and budget')
        require_current_inference_source(config)
        load_bank(config['example_bank'], config['example_bank_sha256'])
        if config['mode'].endswith('_examples_v2') and (
                hashlib.sha256(Path(config['example_source_rulebook']).read_bytes()).hexdigest()
                != config['example_source_rulebook_sha256']):
            raise ValueError('P6 v2 source rulebook checksum differs')
        if split is not None and any((split/'businesses').glob('*/compiled_meta.json')):
            raise ValueError('P6 requires raw inputs')
    elif config.get('mode') in ('semantic_sql_repair_guarded_values_v2_time_of_day_examples', 'semantic_sql_repair_guarded_values_v2_time_of_day_examples_v2'):
        raise ValueError('Example controller requires a qualified P6 experiment')
    if str(config.get("experiment", "")).startswith("p5"):
        if config.get("semantic_views_enabled") is not False:
            raise ValueError("P5 requires explicit semantic_views_enabled=false on the P3 baseline")
        if split is not None and any((split / "businesses").glob("*/compiled_meta.json")):
            raise ValueError("P5 requires raw input under data/; precompiled packs are unsupported")
    if config.get('experiment') == 'p5_sampling':
        if (config.get('temperature') not in (0.0, 0.3) or config.get('backend') != 'vllm'
                or config.get('mode') != 'semantic_sql_repair_guarded_values_v2_time_of_day'
                or config.get('max_tokens') != 640 or config.get('thinking') is not False
                or config.get('repair') is not True):
            raise ValueError('P5 sampling requires explicit temperature 0/0.3 and the frozen P3 controller/budget')
    k3_mode = 'semantic_sql_repair_guarded_values_v2_time_of_day_k3'
    if config.get('experiment') == 'p5_controller' or config.get('mode') == k3_mode:
        if (config.get('experiment') != 'p5_controller' or config.get('backend') != 'vllm'
                or config.get('model') != 'Qwen/Qwen3-14B'
                or config.get('revision') != '40c069824f4251a91eefaf281ebe4c544efd3e18'
                or config.get('mode') not in (k3_mode, k3_mode.removesuffix('_k3'))
                or type(config.get('seed')) is not int or config['seed'] not in (0, 1009)
                or config.get('temperature') not in (0.0, 0.3)
                or (config.get('mode') == k3_mode and config.get('temperature') != 0.3)
                or config.get('max_tokens') != 640 or config.get('context_tokens') != 32768
                or config.get('thinking') is not False or config.get('repair') is not True
                or config.get('semantic_views_enabled') is not False or config.get('lora_path')):
            raise ValueError('P5 controller requires explicit frozen P3 model, seeds, budget and views off')
        if config.get('p5_gate_status') != 'qualified' or config.get('gpu_launch_approved') is not True:
            raise ValueError('P5 controller GPU launch is blocked pending independent CPU/protocol review')
        from datamate.provenance import require_current_inference_source
        require_current_inference_source(config)
        if (os.environ.get('VLLM_BATCH_INVARIANT') != '1'
                or os.environ.get('VLLM_USE_FLASHINFER_SAMPLER') != '0'):
            raise ValueError('P5 controller requires batch invariance and disabled FlashInfer sampler')


def run(config: dict, split: Path, output: Path, backend=None, *, emit_artifacts=True) -> dict:
    validate_config(config, split=split)
    if config.get('experiment') == 'p5_controller' and backend is None:
        raise ValueError('P5 controller requires the shared, offline-verified six-arm study runner')
    if config.get('experiment') == 'p5_grain_evidence' and backend is None:
        raise ValueError('Grain A/B requires its verified shared-engine study runner')
    import importlib.metadata
    import numpy as np
    import torch
    from datamate.agent.orchestrator import DualPathOrchestrator
    from datamate.agent.single_path import SinglePathOrchestrator, CompactSQLOrchestrator, ContractOrchestrator
    from datamate.agent.native_sql import NativeSQLOrchestrator
    from datamate.agent.native_agent import NativeAgentOrchestrator
    from datamate.agent.graph_path import (GraphSQLOrchestrator, GuardedValueEvidenceOrchestrator,
                                           GuardedValueEvidenceV2Orchestrator,
                                           GuardedValuesTimeOfDayOrchestrator,
                                           GuardedValuesV3Orchestrator)
    from datamate.agent.typed_path import TypedSQLOrchestrator
    from datamate.agent.type_intent_audit import TypedSQLAuditOrchestrator
    from datamate.agent.semantic_audit import SemanticSQLAuditOrchestrator
    from datamate.agent.semantic_repair import (SemanticSQLRepairShadowOrchestrator,
                                                SemanticSQLRepairGuardedOrchestrator,
                                                GuardedTimeOfDayOrchestrator,
                                                GuardedTimeOfDayGatedOrchestrator)
    from datamate.provenance import inference_source_fingerprint
    from datamate.splits import get_experiment_split

    started = time.perf_counter()
    output.mkdir(parents=True,exist_ok=False)
    atomic_json(output/'config.json',config)
    policy = get_experiment_split()
    allowed = set(policy.development_businesses)
    selected = config['question_ids']
    if not selected or len(selected)!=len(set(selected)):
        raise ValueError('Question IDs must be nonempty and unique')
    all_questions = [json.loads(line) for line in (split/'questions.jsonl').read_text().splitlines() if line.strip()]
    by_id = {q['id']:q for q in all_questions}
    if set(selected)-by_id.keys() or any(by_id[qid]['business_id'] not in allowed for qid in selected):
        raise ValueError('Research inference is restricted to development businesses')
    if any(not __import__('re').fullmatch(r'q_[a-f0-9]+',qid) for qid in selected):
        raise ValueError('Unsafe question identifier')
    atomic_json(output/'progress.json',{'state':'loading','completed':0,'questions':len(selected)})
    random.seed(0);np.random.seed(0);torch.manual_seed(0)
    torch.cuda.reset_peak_memory_stats()
    owns_backend = backend is None
    if owns_backend:
        backend = load_backend(config)
    if config.get('backend', 'hf') == 'vllm':
        # Shared-engine arms must reset request decoding before every run, including the control.
        backend.cfg.temperature = config.get('temperature', 0.0)
        backend.cfg.seed = config.get('seed', 0)
        backend.generation_evidence_dir = output/'native_calls' if config.get('experiment') in NATIVE_EVIDENCE_EXPERIMENTS else None
    loaded = time.perf_counter()
    generation_calls_at_start = getattr(backend, 'generation_calls', None)
    if config.get('backend','hf')=='vllm':
        if config.get('experiment') in NATIVE_EVIDENCE_EXPERIMENTS:
            parameters = getattr(backend, 'verified_parameter_count', None)
            if type(parameters) is not int or parameters != 14768307200:
                raise ValueError('Controlled research requires offline verified weight headers and release checksums')
        else:
            from huggingface_hub import get_safetensors_metadata
            parameters = sum(get_safetensors_metadata(config['model'],revision=config['revision']).parameter_count.values())
    else:
        parameters = sum(p.numel() for p in backend.model.parameters())
    if parameters>15000000000:
        backend.close()
        raise ValueError('Model exceeds the inference parameter limit')
    runtime = {'python':platform.python_version(),'gpu':torch.cuda.get_device_name(0),
               'cuda':torch.version.cuda,'parameters':parameters,
               'packages':{name:importlib.metadata.version(name) for name in ['torch','transformers','duckdb']},
               'model':config['model'],'revision':config['revision'],
               'backend':config.get('backend','hf'),
               'allow_tf32':getattr(backend,'allow_tf32',None),
               'vllm_batch_invariant':os.environ.get('VLLM_BATCH_INVARIANT','0'),
               'shared_engine':not owns_backend,
               'inference_source_sha256':inference_source_fingerprint()}
    if config.get('backend', 'hf') == 'vllm':
        runtime['sampling'] = dict(n=1, temperature=backend.cfg.temperature, top_p=1.0,
                                   seed=backend.cfg.seed, stages='all_model_calls')
        if config.get('mode', '').endswith('_k3'):
            runtime['sampling'].update(n=3, stages='initial n3; per-path n1 repairs',
                                       effective_path_seeds=[backend.cfg.seed + i for i in range(3)])
    if config.get('lora_path'):
        from datamate.calibration.abstention import adapter_fingerprint
        runtime['adapter_sha256']=adapter_fingerprint(config['lora_path'])
    for name in ['flash-linear-attention','fla-core','causal-conv1d','vllm']:
        try:runtime['packages'][name]=importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:runtime['packages'][name]=None
    if getattr(getattr(getattr(backend,'model',None),'config',None),'model_type',None)=='qwen3_5':
        from transformers.models.qwen3_5 import modeling_qwen3_5
        runtime['linear_attention_kernels']={name:getattr(getattr(modeling_qwen3_5,name,None),'__module__',None)
            for name in ['chunk_gated_delta_rule','fused_recurrent_gated_delta_rule','causal_conv1d_fn']}
    atomic_json(output/'runtime.json',runtime)
    from datamate.agent.self_consistency import SelfConsistencyOrchestrator, trace_attempts
    from datamate.agent.exemplars import GuardedExamplesOrchestrator, GuardedExamplesV2Orchestrator
    from datamate.agent.line_grain import LineGrainGuardOrchestrator
    orchestrator_cls = {'dual':DualPathOrchestrator,'sql':SinglePathOrchestrator,
                       'sql_compact':CompactSQLOrchestrator,'contract':ContractOrchestrator,'native_sql':NativeSQLOrchestrator,
                       'native_agent':NativeAgentOrchestrator,'graph_sql':GraphSQLOrchestrator,
                       'typed_sql':TypedSQLOrchestrator,
                       'typed_sql_audit':TypedSQLAuditOrchestrator,
                       'semantic_sql_audit':SemanticSQLAuditOrchestrator,
                       'semantic_sql_repair_shadow':SemanticSQLRepairShadowOrchestrator,
                       'semantic_sql_repair_guarded':SemanticSQLRepairGuardedOrchestrator,
                       'semantic_sql_repair_guarded_values':GuardedValueEvidenceOrchestrator,
                       'semantic_sql_repair_guarded_values_v2':GuardedValueEvidenceV2Orchestrator,
                       'semantic_sql_repair_guarded_time_of_day':GuardedTimeOfDayOrchestrator,
                       'semantic_sql_repair_guarded_time_of_day_gated':GuardedTimeOfDayGatedOrchestrator,
                       'semantic_sql_repair_guarded_values_v2_time_of_day':GuardedValuesTimeOfDayOrchestrator,
                       'semantic_sql_repair_guarded_values_v2_time_of_day_line_grain_shadow':LineGrainGuardOrchestrator,
                       'semantic_sql_repair_guarded_values_v2_time_of_day_line_grain_guarded':LineGrainGuardOrchestrator,
                       'semantic_sql_repair_guarded_values_v2_time_of_day_k3':SelfConsistencyOrchestrator,
                       'semantic_sql_repair_guarded_values_v2_time_of_day_examples':GuardedExamplesOrchestrator,
                       'semantic_sql_repair_guarded_values_v2_time_of_day_examples_v2':GuardedExamplesV2Orchestrator,
                       'semantic_sql_repair_guarded_values_v3':GuardedValuesV3Orchestrator}[config['mode']]
    extra = ({'example_bank':config['example_bank'], 'example_bank_sha256':config['example_bank_sha256']}
             if issubclass(orchestrator_cls, GuardedExamplesOrchestrator) else {})
    if orchestrator_cls is GuardedExamplesV2Orchestrator:
        extra.update(example_source_rulebook=config['example_source_rulebook'],
                     example_source_rulebook_sha256=config['example_source_rulebook_sha256'])
    if orchestrator_cls is LineGrainGuardOrchestrator:
        extra['line_grain_policy'] = 'abstain' if config['mode'].endswith('_guarded') else 'shadow'
    if 'grain_evidence_enabled' in config:
        extra['grain_evidence_enabled'] = config['grain_evidence_enabled']
    orchestrator = orchestrator_cls(backend, sandbox_workers=4,
                    max_gen_tokens=config.get('max_tokens',1024),
                    enable_self_repair=config.get('repair',True), **extra)
    completed = 0

    def on_trace(trace):
        nonlocal completed
        completed += 1
        atomic_json(output/'progress.json', {'state':'running','completed':completed,
                    'questions':len(selected),'last_question_id':trace.question_id,
                    'elapsed_seconds':round(time.perf_counter()-started,2)})
        print(json.dumps({'event':'question_completed','id':trace.question_id,
                          'completed':completed,'total':len(selected)}),flush=True)

    try:
        traces = orchestrator.run_split(split,output/'submission.jsonl',
                  logs_dir=output/'traces',cache_db_dir=output/'databases',
                  filter_question_ids=set(selected),on_trace=on_trace,
                  semantic_views_enabled=config.get('semantic_views_enabled'),
                  semantic_views_scope=config.get('semantic_views_scope', 'all'))
    finally:
        orchestrator.close()
        if owns_backend:
            backend.close()
    if len(traces)!=len(selected):
        raise ValueError('Incomplete experiment output')
    # This harness needs no answer file. Scoring happens locally after collection.
    summary = {'job':config['name'],'evaluation_protocol':policy.protocol,
               'selection':config['selection'],'question_ids':[t.question_id for t in traces],
               'score':None,'scoring_status':'pending_independent_local_scoring','runtime':runtime,
               'load_seconds':round(loaded-started,3),
               'elapsed_seconds':round(time.perf_counter()-started,3),
               'peak_allocated_gb':round(torch.cuda.max_memory_allocated()/1024**3,3),
               'generation_attempts':sum(len(trace_attempts(t)) for t in traces)}
    attempts = [a for t in traces for a in trace_attempts(t)]
    summary['generated_sequences'] = sum('tokens_generated' in (a.get('generation') or {}) for a in attempts)
    summary['generated_tokens'] = sum((a.get('generation') or {}).get('tokens_generated', 0) for a in attempts)
    summary['backend_generation_calls'] = (backend.generation_calls - generation_calls_at_start
                                          if generation_calls_at_start is not None else None)
    atomic_json(output/'summary.json',summary)
    atomic_json(output/'progress.json',{'state':'complete','completed':completed,'questions':len(selected)})
    archive = package_evidence(output)
    if emit_artifacts:
        print('__MOLAB_ARTIFACT__ '+json.dumps({'name':'research_benchmark','value':summary}),flush=True)
        print('__MOLAB_ARTIFACT__ '+json.dumps({'name':'research_evidence','value':archive}),flush=True)
    return summary


def validate_p4_pair(config, pair):
    """A blocked CPU qualification must stop before loading the GPU engine."""
    if not (config.get('experiment') == 'p4_semantic_views' or pair.get('experiment') == 'p4_semantic_views'):
        return
    allowed_differences = {'name', 'semantic_views_enabled'}
    if {k:v for k,v in config.items() if k not in allowed_differences} != {k:v for k,v in pair.items() if k not in allowed_differences}:
        raise ValueError('P4 arms may differ only in name and semantic_views_enabled')
    if config.get('semantic_views_enabled') is not False or pair.get('semantic_views_enabled') is not True:
        raise ValueError('P4 pair must be explicit views-off / views-on')
    if config.get('semantic_views_scope', 'all') not in ('all', 'order_lines'):
        raise ValueError('Unsupported P4 semantic_views_scope')
    if config.get('p4_gate_status') != 'qualified':
        raise ValueError('P4 CPU invariant gate is not qualified; do not launch GPU')
    if os.environ.get('VLLM_BATCH_INVARIANT') != '1':
        raise ValueError('P4 requires VLLM_BATCH_INVARIANT=1')


def validate_p5_pair(config, pair):
    if not any(c.get('experiment') == 'p5_sampling' for c in (config, pair)):
        return
    for c in (config, pair):
        validate_config(c)
    allowed = {'name', 'temperature'}
    if ({k:v for k,v in config.items() if k not in allowed}
            != {k:v for k,v in pair.items() if k not in allowed}
            or config['temperature'] != 0.0 or pair['temperature'] != 0.3):
        raise ValueError('P5 sampling arms may differ only in name and temperature (0 -> 0.3)')
    if os.environ.get('VLLM_BATCH_INVARIANT') != '1':
        raise ValueError('P5 requires VLLM_BATCH_INVARIANT=1')


def validate_grain_pair(config, pair):
    if not any(c.get('experiment') == 'p5_grain_evidence' for c in (config,pair)):
        return
    for c in (config,pair):
        validate_config(c)
    allowed = {'name','grain_evidence_enabled'}
    if ({k:v for k,v in config.items() if k not in allowed} != {k:v for k,v in pair.items() if k not in allowed}
            or config['grain_evidence_enabled'] is not False or pair['grain_evidence_enabled'] is not True):
        raise ValueError('Grain pair may differ only in name and explicit off/on grain flag')
    if os.environ.get('VLLM_BATCH_INVARIANT')!='1' or os.environ.get('VLLM_USE_FLASHINFER_SAMPLER')!='0':
        raise ValueError('Grain pair requires batch invariance and disabled FlashInfer sampler')


def validate_p6_pair(config, pair):
    if not any(c.get('experiment') == 'p6_examples' for c in (config, pair)):
        return
    for c in (config, pair):
        validate_config(c)
    allowed = {'name', 'mode'}
    baseline = 'semantic_sql_repair_guarded_values_v2_time_of_day'
    if ({k:v for k,v in config.items() if k not in allowed}
            != {k:v for k,v in pair.items() if k not in allowed}
            or (config['mode'], pair['mode']) not in {(baseline, baseline+'_examples'),
                                                      (baseline+'_examples', baseline+'_examples_v2')}):
        raise ValueError('P6 pair may differ only in name and example controller')
    if (os.environ.get('VLLM_BATCH_INVARIANT') != '1'
            or os.environ.get('VLLM_USE_FLASHINFER_SAMPLER') != '0'):
        raise ValueError('P6 requires batch invariance and disabled FlashInfer sampler')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config',type=Path,required=True)
    parser.add_argument('--split',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--pair-config',type=Path,
                        help='Second arm run on the same loaded engine; vLLM is only deterministic within one process.')
    parser.add_argument('--pair-output',type=Path)
    args = parser.parse_args()
    config = json.loads(args.config.read_text())
    validate_config(config, split=args.split)
    if config.get('experiment') == 'p5_controller':
        raise ValueError('Use p5_controller_study.py run for the six-arm process protocol')
    if not args.pair_config:
        if config.get('experiment') == 'p5_sampling':
            raise ValueError('P5 sampling requires a paired control on one shared engine')
        run(config,args.split,args.output)
        return
    pair = json.loads(args.pair_config.read_text())
    validate_config(pair, split=args.split)
    engine_keys = ['backend','model','revision','context_tokens','thinking','gpu_memory_utilization']
    if not args.pair_output or any(config.get(k)!=pair.get(k) for k in engine_keys):
        raise ValueError('Paired arms need --pair-output and identical engine settings')
    validate_p4_pair(config, pair)
    validate_p5_pair(config, pair)
    validate_p6_pair(config, pair)
    validate_grain_pair(config, pair)
    backend = load_backend(config)
    try:
        run(config,args.split,args.output,backend=backend)
        run(pair,args.split,args.pair_output,backend=backend)
    finally:
        backend.close()


if __name__=='__main__':
    main()

"""Validated final single-path configuration shared by CLI, staging and calibration."""

from __future__ import annotations

import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import platform

from datamate.provenance import inference_source_fingerprint
from datamate.calibration.single_path import SinglePathCalibrator
from datamate.agent.graph_path import GuardedValuesTimeOfDayOrchestrator
from datamate.agent.line_grain import LineGrainGuardOrchestrator

SCHEMA = 'datamate_deployment_v1'
CONTROLLER = 'semantic_sql_repair_guarded_values_v2_time_of_day'
LINE_GRAIN_CONTROLLER = CONTROLLER + '_line_grain_guarded'
# CUDA 12.x wheels: CUDA 13 needs driver >=580, the ZAC 2x5090 host shows R570 (CUDA 12.8).
RUNTIME_CUDA = '12.9'
RUNTIME_PACKAGES = {'vllm':'0.26.0','torch':'2.11.0','transformers':'5.14.1',
    'duckdb':'1.5.4','pandas':'3.1.1','pyarrow':'26.0.1','openpyxl':'3.1.5',
    'python-calamine':'0.9.1','tokenizers':'0.22.2','Jinja2':'3.1.6','numpy':'2.4.6',
    'triton':'3.6.0','flashinfer-python':'0.6.14','huggingface-hub':'1.33.0','ninja':'1.13.2'}


def sha(path):
    with Path(path).open('rb') as f:
        return hashlib.file_digest(f,'sha256').hexdigest()


def inference_hash(manifest):
    core = {k:v for k,v in manifest.items() if k != 'calibration'}
    return hashlib.sha256(json.dumps(core,ensure_ascii=False,sort_keys=True,separators=(',',':')).encode()).hexdigest()


def asset_path(root, relative):
    p = Path(relative)
    if p.is_absolute() or '..' in p.parts:
        raise ValueError('Deployment assets must stay inside the model directory')
    path = (Path(root)/p).resolve()
    if not path.is_relative_to(Path(root).resolve()):
        raise ValueError('Deployment asset escapes through a symlink')
    return path


def load_manifest(path, *, calibrated=True, verify_assets=False):
    path=Path(path);m=json.loads(path.read_text());root=path.parent
    if set(m) != {'schema','inference','model','example_bank','runtime','inference_source_sha256','calibration'} or m['schema']!=SCHEMA:
        raise ValueError('Unsupported final deployment manifest')
    settings=m['inference']
    keys={'controller','backend','max_tokens','context_tokens','thinking','seed','temperature',
          'repair','semantic_views_enabled','semantic_views_scope','sandbox_workers','tensor_parallel_size',
          'gpu_memory_utilization','dtype','enable_prefix_caching'}
    if (set(settings)!=keys or settings['controller'] not in (CONTROLLER, LINE_GRAIN_CONTROLLER) or settings['backend']!='vllm'
            or any(type(settings[k]) is not int for k in ('max_tokens','context_tokens','seed','sandbox_workers','tensor_parallel_size'))
            or settings['max_tokens']!=640 or settings['context_tokens']!=32768
            or settings['thinking'] is not False or settings['seed']!=0 or type(settings['seed']) is not int
            or type(settings['temperature']) not in (int,float) or settings['temperature']!=0.
            or settings['repair'] is not True or settings['semantic_views_enabled'] is not False
            or settings['semantic_views_scope']!='order_lines' or settings['sandbox_workers']!=4
            or settings['gpu_memory_utilization']!=.88 or settings['dtype']!='bfloat16'
            or settings['enable_prefix_caching'] is not True
            or type(settings['tensor_parallel_size']) is not int or settings['tensor_parallel_size'] not in (1,2)):
        raise ValueError('Final inference settings differ from the qualified controller')
    if m['inference_source_sha256']!=inference_source_fingerprint():
        raise ValueError('Final deployment source differs')
    model=m['model']
    if (set(model)!={'path','id','revision','parameters','files'} or model['id']!='Qwen/Qwen3-14B'
            or model['revision']!='40c069824f4251a91eefaf281ebe4c544efd3e18'
            or type(model['parameters']) is not int or model['parameters']!=14768307200
            or not model['files']):
        raise ValueError('Final model/revision/parameter count differs')
    required={f'model-{i:05d}-of-00008.safetensors' for i in range(1,9)}
    required|={'config.json','tokenizer_config.json','tokenizer.json','vocab.json','merges.txt',
               'generation_config.json','model.safetensors.index.json'}
    if (not isinstance(model['files'],dict) or not required<=set(model['files'])
            or any(not isinstance(v,str) or len(v)!=64 or any(c not in '0123456789abcdef' for c in v)
                   for v in model['files'].values())):
        raise ValueError('Incomplete model asset inventory')
    runtime=m['runtime']
    if (set(runtime)!={'python','cuda','packages','env'} or runtime['python']!='3.13.11'
            or runtime['cuda']!=RUNTIME_CUDA or runtime['packages']!=RUNTIME_PACKAGES
            or any(runtime['env'].get(k)!=v for k,v in {
                'VLLM_BATCH_INVARIANT':'1','VLLM_USE_FLASHINFER_SAMPLER':'0','PYTHONHASHSEED':'0',
                'HF_HUB_OFFLINE':'1','TRANSFORMERS_OFFLINE':'1'}.items())):
        raise ValueError('Final runtime contract differs')
    model_root=asset_path(root,model['path'])
    if verify_assets:
        if {p.relative_to(model_root).as_posix() for p in model_root.rglob('*.safetensors')}!={
                n for n in model['files'] if n.endswith('.safetensors')}:
            raise ValueError('Unexpected or missing model weight shards')
        for name,digest in model['files'].items():
            if sha(asset_path(model_root,name))!=digest:
                raise ValueError('Final model asset changed: '+name)
    if m['example_bank'] is not None:
        raise ValueError('Baseline must not carry an active example bank')
    if calibrated:
        info=m['calibration']
        if not info or set(info)!={'path','sha256'}:
            raise ValueError('Fresh final single-path calibration is required')
        calibration_path=asset_path(root,info['path'])
        if sha(calibration_path)!=info['sha256']:
            raise ValueError('Final calibrator checksum differs')
        c=SinglePathCalibrator.load(calibration_path)
        if (c.provenance.get('source')!='fresh_final_single_path_reserved_calibration'
                or c.provenance.get('inference_manifest_sha256')!=inference_hash(m)
                or c.provenance.get('inference_source_sha256')!=m['inference_source_sha256']):
            raise ValueError('Calibrator belongs to a different final configuration')
    return m


def verify_runtime(manifest):
    runtime=manifest['runtime']
    if platform.python_version()!=runtime['python']:
        raise ValueError('Deployment Python differs from the frozen runtime')
    for name,version in runtime['packages'].items():
        if importlib.metadata.version(name).split('+')[0]!=version:
            raise ValueError('Deployment package differs: '+name)
    for name,value in runtime['env'].items():
        if os.environ.get(name)!=value:
            raise ValueError('Deployment environment differs: '+name)
    import torch
    if torch.version.cuda!=runtime['cuda']:
        raise ValueError('Deployment CUDA wheel differs')


class _FinalCalibration:
    def __init__(self,*args,decision_calibrator,**kwargs):
        self.decision_calibrator=decision_calibrator
        super().__init__(*args,**kwargs)

    def solve_business_questions(self,*args,**kwargs):
        traces=super().solve_business_questions(*args,**kwargs)
        for trace in traces:
            self.decision_calibrator.apply(trace)
        return traces


class CalibratedP3(_FinalCalibration,GuardedValuesTimeOfDayOrchestrator):
    pass


class CalibratedLineGrainP3(_FinalCalibration,LineGrainGuardOrchestrator):
    pass


def make_orchestrator(backend, manifest_path, *, collect_traces=False):
    m=load_manifest(manifest_path,calibrated=not collect_traces)
    cfg=m['inference'];root=Path(manifest_path).parent
    cls=GuardedValuesTimeOfDayOrchestrator if collect_traces else CalibratedP3
    extra={}
    if cfg['controller'] == LINE_GRAIN_CONTROLLER:
        cls=LineGrainGuardOrchestrator if collect_traces else CalibratedLineGrainP3
        extra['line_grain_policy']='abstain'
    if not collect_traces:
        extra['decision_calibrator']=SinglePathCalibrator.load(asset_path(root,m['calibration']['path']))
    return cls(backend,sandbox_workers=cfg['sandbox_workers'],max_gen_tokens=cfg['max_tokens'],
               enable_self_repair=cfg['repair'],**extra)

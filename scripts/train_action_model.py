"""Train a bounded real LoRA candidate, then evaluate base and adapter identically."""
from __future__ import annotations

import argparse
import gc
import hashlib
import io
import json
import math
from pathlib import Path
import random
import tarfile
import time

from scripts.research_benchmark import atomic_json,sha256,run as benchmark


def load_corpus(directory: Path):
    manifest=json.loads((directory/'manifest.json').read_text())
    if manifest.get('state')!='canonical_verified' or manifest.get('real_business_data_used') is not False:
        raise ValueError('Only admitted canonical supervision is accepted')
    splits={}
    for split in ['train','validation']:
        path=directory/(split+'.jsonl')
        if sha256(path)!=manifest['files'][path.name]['sha256']:raise ValueError('Training corpus checksum differs')
        rows=[json.loads(line) for line in path.read_text().splitlines() if line.strip()]
        if len(rows)!=manifest['files'][path.name]['samples'] or any(not row.get('teacher_execution_verified') or row['split']!=split for row in rows):
            raise ValueError('Unverified or mislabeled corpus split')
        splits[split]=rows
    if {r['world_id'] for r in splits['train']} & {r['world_id'] for r in splits['validation']}:
        raise ValueError('Canonical worlds leak across training and validation')
    return manifest,splits


def encode_completion(tokenizer,messages,max_tokens):
    if len(messages)!=3 or [m['role'] for m in messages]!=['system','user','assistant']:
        raise ValueError('Expected one complete supervised action turn')
    prompt=tokenizer.apply_chat_template(messages[:2],tokenize=False,add_generation_prompt=True,enable_thinking=False)
    prefix=tokenizer.encode(prompt,add_special_tokens=False)
    target=tokenizer.encode(messages[-1]['content']+tokenizer.eos_token,add_special_tokens=False)
    if not target:raise ValueError('Empty supervised completion')
    if len(prefix)+len(target)>max_tokens:return None
    return {'input_ids':prefix+target,'labels':[-100]*len(prefix)+target,'completion_tokens':len(target)}


def train(config,corpus: Path,output: Path):
    import importlib.metadata
    import torch
    from transformers import AutoModelForCausalLM,AutoTokenizer
    from peft import LoraConfig,get_peft_model
    from datamate.provenance import inference_source_fingerprint
    from datamate.calibration.abstention import adapter_fingerprint
    started=time.monotonic();output.mkdir(parents=True,exist_ok=False)
    manifest,rows=load_corpus(corpus);settings=config['training'];rng=random.Random(settings['seed'])
    random.seed(settings['seed']);torch.manual_seed(settings['seed'])
    tokenizer=AutoTokenizer.from_pretrained(config['model'],revision=config['revision'])
    encoded={split:[encode_completion(tokenizer,r['messages'],settings['max_sequence_tokens']) for r in data] for split,data in rows.items()}
    skipped={split:sum(row is None for row in data) for split,data in encoded.items()}
    encoded={split:[row for row in data if row is not None] for split,data in encoded.items()}
    if len(encoded['train'])<128 or len(encoded['validation'])<16:raise ValueError('Insufficient complete-context training examples')
    atomic_json(output/'data_admission.json',{'manifest_sha256':sha256(corpus/'manifest.json'),'accepted':{k:len(v) for k,v in encoded.items()},
        'skipped_without_truncation':skipped,'train_worlds':sorted({r['world_id'] for r in rows['train']}),
        'validation_worlds':sorted({r['world_id'] for r in rows['validation']})})
    torch.backends.cuda.matmul.allow_tf32=False
    model=AutoModelForCausalLM.from_pretrained(config['model'],revision=config['revision'],dtype=torch.bfloat16,
        device_map={'':'cuda:0'},attn_implementation='sdpa',low_cpu_mem_usage=True)
    base_parameters=sum(p.numel() for p in model.parameters())
    model.config.use_cache=False
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant':False})
    model.enable_input_require_grads()
    model=get_peft_model(model,LoraConfig(r=settings['lora_rank'],lora_alpha=settings['lora_alpha'],
        target_modules=['q_proj','k_proj','v_proj','o_proj','gate_proj','up_proj','down_proj'],
        lora_dropout=0.0,bias='none',task_type='CAUSAL_LM'))
    trainable=[p for p in model.parameters() if p.requires_grad]
    extra=sum(p.numel() for p in trainable)
    if base_parameters+extra>15_000_000_000:raise ValueError('Base plus unmerged adapter exceeds 15B')
    optimizer=torch.optim.AdamW(trainable,lr=settings['learning_rate'],weight_decay=0.0)
    torch.cuda.reset_peak_memory_stats();model.train()
    order=list(range(len(encoded['train'])));rng.shuffle(order);cursor=0;seen=0;tokens=0;updates=0
    def tensors(row):
        return {name:torch.tensor([row[name]],device='cuda:0',dtype=torch.long) for name in ['input_ids','labels']}
    initial_nonzero=sum(p.detach().float().abs().sum().item() for name,p in model.named_parameters() if 'lora_B' in name)
    if initial_nonzero!=0:raise ValueError('Expected a newly initialized zero-delta LoRA')
    print(json.dumps({'event':'training_started','base_parameters':base_parameters,'trainable_parameters':extra,
        'examples':len(order),'max_optimizer_steps':settings['max_optimizer_steps'],'max_train_seconds':settings['max_train_seconds']}),flush=True)
    metrics=output/'steps.jsonl'
    for step in range(settings['max_optimizer_steps']):
        if time.monotonic()-started>=settings['max_train_seconds']-60:break
        optimizer.zero_grad(set_to_none=True);loss_sum=0.0
        learning_rate=settings['learning_rate']*min(1.0,(step+1)/settings['warmup_steps'])*max(.2,1-step/settings['max_optimizer_steps'])
        for group in optimizer.param_groups:group['lr']=learning_rate
        for _ in range(settings['gradient_accumulation']):
            if cursor>=len(order):rng.shuffle(order);cursor=0
            row=encoded['train'][order[cursor]];cursor+=1
            with torch.autocast(device_type='cuda',dtype=torch.bfloat16):loss=model(**tensors(row)).loss
            if not torch.isfinite(loss):raise ValueError('Non-finite training loss')
            (loss/settings['gradient_accumulation']).backward()
            loss_sum+=loss.detach().float().item();seen+=1;tokens+=row['completion_tokens']
            del loss
        norm=torch.nn.utils.clip_grad_norm_(trainable,1.0)
        if not torch.isfinite(norm):raise ValueError('Non-finite adapter gradients')
        optimizer.step();updates+=1
        row={'optimizer_step':updates,'loss':loss_sum/settings['gradient_accumulation'],'gradient_norm':float(norm),
            'learning_rate':learning_rate,'examples_seen':seen,'supervised_tokens':tokens,
            'elapsed_seconds':round(time.monotonic()-started,2),'peak_allocated_gb':round(torch.cuda.max_memory_allocated()/1024**3,3)}
        with metrics.open('a') as stream:stream.write(json.dumps(row)+'\n');stream.flush()
        atomic_json(output/'progress.json',{'state':'training',**row});print(json.dumps({'event':'optimizer_step',**row}),flush=True)
        if updates%settings['checkpoint_every_steps']==0:model.save_pretrained(output/f'checkpoint_{updates:04d}',safe_serialization=True)
    if updates<1:raise ValueError('No optimizer update completed')
    delta=sum(p.detach().float().abs().sum().item() for name,p in model.named_parameters() if 'lora_B' in name)
    if not math.isfinite(delta) or delta<=0:raise ValueError('Adapter did not acquire a finite nonzero update')
    adapter=output/'adapter';model.save_pretrained(adapter,safe_serialization=True)
    model.eval();losses=[];weights=[]
    with torch.inference_mode():
        for row in encoded['validation'][:settings['validation_loss_examples']]:
            with torch.autocast(device_type='cuda',dtype=torch.bfloat16):loss=model(**tensors(row)).loss
            losses.append(float(loss)*row['completion_tokens']);weights.append(row['completion_tokens'])
    report={'state':'trained_checkpoint_saved','optimizer_updates':updates,'examples_seen':seen,
        'supervised_tokens':tokens,'nonzero_lora_B_l1':delta,'base_parameters':base_parameters,'adapter_parameters':extra,
        'adapter_sha256':adapter_fingerprint(adapter),'adapter_directory':str(adapter.resolve()),
        'validation_completion_loss':sum(losses)/sum(weights),'validation_loss_examples':len(weights),
        'training_config':settings,'corpus_manifest_sha256':sha256(corpus/'manifest.json'),
        'elapsed_seconds':time.monotonic()-started,'gpu':torch.cuda.get_device_name(0),
        'packages':{p:importlib.metadata.version(p) for p in ['torch','transformers','peft']},
        'inference_source_sha256':inference_source_fingerprint(),'claim':'Training completion only; real-business efficacy pending paired evaluation.'}
    atomic_json(output/'result.json',report);atomic_json(output/'progress.json',report)
    del optimizer,model,trainable;gc.collect();torch.cuda.empty_cache()
    print(json.dumps({'event':'training_checkpoint_saved',**report}),flush=True)
    return report


def package_model(adapter: Path,output: Path):
    output.mkdir(parents=True,exist_ok=False);buffer=io.BytesIO()
    files=[p for p in sorted(adapter.iterdir()) if p.is_file()]
    with tarfile.open(fileobj=buffer,mode='w') as archive:
        for p in files:archive.add(p,arcname=p.name,recursive=False)
    raw=buffer.getvalue();parts=[]
    for index,start in enumerate(range(0,len(raw),8*1024*1024)):
        path=output/f'adapter_{index:03d}.part';path.write_bytes(raw[start:start+8*1024*1024])
        parts.append({'path':str(path.resolve()),'bytes':path.stat().st_size,'sha256':sha256(path)})
    manifest={'state':'adapter_transport_ready','archive_bytes':len(raw),'archive_sha256':hashlib.sha256(raw).hexdigest(),
        'files':{p.name:{'bytes':p.stat().st_size,'sha256':sha256(p)} for p in files},'parts':parts}
    atomic_json(output/'manifest.json',manifest);return manifest


def run(config,split,corpus,root):
    if any(config['evaluation'][key]!=config[key] for key in ['model','revision']):
        raise ValueError('Training and paired evaluation must use the same pinned backbone')
    root.mkdir(parents=True,exist_ok=False);atomic_json(root/'training_config.json',config)
    training=train(config,corpus,root/'training')
    baseline={**config['evaluation'],'name':config['name']+'-base'}
    benchmark(baseline,split,root/'baseline',emit_artifacts=False)
    trained={**config['evaluation'],'name':config['name'],'lora_path':training['adapter_directory']}
    benchmark(trained,split,root/'trained',emit_artifacts=False)
    # The collector's root is the trained evaluation; the complete paired baseline
    # and training provenance remain in the same checksum-covered evidence archive.
    for name in ['config.json','runtime.json','summary.json','submission.jsonl','progress.json','traces']:
        (root/'trained'/name).replace(root/name)
    model=package_model(Path(training['adapter_directory']),root/'model_parts')
    names=[p for p in root.rglob('*') if p.is_file() and (
        p.parent==root or p.is_relative_to(root/'traces') or p.is_relative_to(root/'baseline') or
        (p.parent==root/'training' and p.suffix in {'.json','.jsonl'})) and p.name not in {'manifest.json','evidence.tar.gz'} and
        'databases' not in p.parts]
    names=[p for p in names if not p.name.startswith('evidence.')]
    manifest={'files':{p.relative_to(root).as_posix():{'bytes':p.stat().st_size,'sha256':sha256(p)} for p in names}}
    atomic_json(root/'manifest.json',manifest)
    with tarfile.open(root/'evidence.tar.gz','w:gz') as archive:
        for p in [*names,root/'manifest.json']:archive.add(p,arcname=p.relative_to(root).as_posix(),recursive=False)
    evidence={'path':str((root/'evidence.tar.gz').resolve()),'bytes':(root/'evidence.tar.gz').stat().st_size,'sha256':sha256(root/'evidence.tar.gz')}
    print('__MOLAB_ARTIFACT__ '+json.dumps({'name':'research_training','value':training}),flush=True)
    print('__MOLAB_ARTIFACT__ '+json.dumps({'name':'research_model','value':model}),flush=True)
    print('__MOLAB_ARTIFACT__ '+json.dumps({'name':'research_evidence','value':evidence}),flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    for key in ['config','split','corpus','output']:parser.add_argument('--'+key,type=Path,required=True)
    args=parser.parse_args();run(json.loads(args.config.read_text()),args.split,args.corpus,args.output)

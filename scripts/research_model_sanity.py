"""Small model/runtime diagnostics independent of competition labels and compiler."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import time


def run(config,output):
    import torch
    from datamate.agent.hf_backend import HFTransformersChatBackend
    from datamate.provenance import inference_source_fingerprint
    output.mkdir(parents=True,exist_ok=False)
    backend=HFTransformersChatBackend(config['model'],revision=config['revision'],batch_size=1,
                enable_thinking=False,max_context_tokens=32768,allow_tf32=True)
    cases=[
        ('multiply','What is 17 times 19? Reply only with the integer.','323'),
        ('date_en','Data covers 2025-05-01 through 2026-07-03 inclusive. Is 2025-10-02 inside this interval? Reply YES or NO.','YES'),
        ('date_vi','Dữ liệu từ 01/05/2025 đến 03/07/2026. Ngày 02/10/2025 có nằm trong khoảng này không? Chỉ trả lời CÓ hoặc KHÔNG.','CÓ'),
        ('grain','Order IDs on four product lines are A,A,B,B. How many distinct orders are there? Reply only with the integer.','2'),
        ('long_date',('Reference note: transaction data can contain multiple rows per event.\n'*700)+
          '\nData covers 2025-05-01 through 2026-07-03 inclusive. Is 2025-10-02 inside this interval? Reply YES or NO.','YES'),
    ]
    rows=[]
    for tf32 in [True,False]:
        torch.backends.cuda.matmul.allow_tf32=tf32
        torch.backends.cudnn.allow_tf32=tf32
        started=time.perf_counter()
        outputs=backend.generate_batch([[{'role':'user','content':question}] for _,question,_ in cases],max_tokens=128)
        for (name,question,expected),answer,metadata in zip(cases,outputs,backend.last_generation_metadata):
            rows.append({'case':name,'allow_tf32':tf32,'input':question,'expected':expected,'raw_output':answer,'generation':metadata})
        print(json.dumps({'event':'sanity_profile_finished','allow_tf32':tf32,'seconds':time.perf_counter()-started}),flush=True)
    import importlib.metadata
    packages={}
    for name in ['torch','transformers','flash-linear-attention','fla-core','triton']:
        try:packages[name]=importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:packages[name]=None
    result={'job':config['name'],'model':config['model'],'revision':config['revision'],
            'inference_source_sha256':inference_source_fingerprint(),'packages':packages,'cases':rows}
    (output/'diagnostic.json').write_text(json.dumps(result,ensure_ascii=False,indent=2))
    print('__MOLAB_ARTIFACT__ '+json.dumps({'name':'research_diagnostic','value':result},ensure_ascii=False),flush=True)
    backend.close()


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config',type=Path,required=True)
    parser.add_argument('--split',type=Path)
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args()
    run(json.loads(args.config.read_text()),args.output)

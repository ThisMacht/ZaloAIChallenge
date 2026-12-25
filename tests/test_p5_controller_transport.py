"""Verify transport and the pre-GPU gate without any real business data."""

import json
from pathlib import Path
import subprocess
import sys

import pytest

from scripts import stage_p5_controller as transport


def fixture(tmp_path, monkeypatch):
    repo=tmp_path/'repo'; repo.mkdir()
    stub='''import hashlib,json
from pathlib import Path
ENV={}; CACHE_KEYS=()
def validate_study(study,gpu=False):
    if gpu and not study['gpu_launch_approved']: raise ValueError('GPU launch blocked')
def verify_inputs(*args): pass
def sha(path): return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def seal_process(*args): raise AssertionError('No model worker may start in this fixture')
'''
    sources={'scripts/p5_controller_study.py':stub,'scripts/__init__.py':''}
    inputs={'rulebook.md':'synthetic rules','calendar.csv':'synthetic calendar'}
    for name,body in {**sources,**{'dataset/train/'+k:v for k,v in inputs.items()},
        'docs/research/screen_600.json':'{}','outputs/p5_sampling_handoff/handoff.json':'{}'}.items():
        p=repo/name;p.parent.mkdir(parents=True,exist_ok=True);p.write_text(body)
    study=dict(gpu_launch_approved=False,questions=[dict(id='q_fake')],source_sha256={k:'' for k in sources},
               input_sha256={k:'' for k in inputs})
    path=repo/'study.json';path.write_text(json.dumps(study))
    monkeypatch.setattr(transport,'validate_study',lambda *a:None)
    monkeypatch.setattr(transport,'verify_inputs',lambda *a:None)
    monkeypatch.setattr(transport,'configs',lambda *a:{})
    return repo,path


def test_launcher_verifies_bundle_without_importing_a_model_and_refuses_gpu(tmp_path,monkeypatch):
    repo,path=fixture(tmp_path,monkeypatch)
    handoff=transport.stage(path,tmp_path/'bundle',repo)
    assert handoff['gpu_launch_approved'] is False and not handoff['labels_included']
    launcher=handoff['launcher']
    check=subprocess.run([sys.executable,'-I',launcher,'--check-only'],capture_output=True,text=True)
    assert check.returncode==0,check.stderr
    assert 'GPU_APPROVED False' in check.stdout
    run=subprocess.run([sys.executable,'-I',launcher,'--destination',str(tmp_path/'gpu'),
                        '--result',str(tmp_path/'result.tar.gz')],capture_output=True,text=True)
    assert run.returncode!=0 and 'GPU launch blocked' in run.stderr
    assert not (tmp_path/'gpu').exists()
    bundle=Path(handoff['bundle']);bundle.write_bytes(bundle.read_bytes()+b'tamper')
    check=subprocess.run([sys.executable,'-I',launcher,'--check-only'],capture_output=True,text=True)
    assert check.returncode!=0 and 'checksum' in check.stderr


def test_transport_refuses_labels_and_overwriting_a_handoff(tmp_path,monkeypatch):
    repo,path=fixture(tmp_path,monkeypatch)
    transport.stage(path,tmp_path/'bundle',repo)
    with pytest.raises(FileExistsError):transport.stage(path,tmp_path/'bundle',repo)
    study=json.loads(path.read_text());study['input_sha256']['answers.jsonl']=''
    (repo/'dataset/train/answers.jsonl').write_text('synthetic label')
    path.write_text(json.dumps(study))
    with pytest.raises(ValueError,match='Labels/weights'):transport.stage(path,tmp_path/'unsafe',repo)

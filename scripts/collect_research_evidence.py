"""Validate an owned result archive and independently score development predictions."""

from __future__ import annotations

from dataclasses import asdict
import hashlib
import io
import json
from pathlib import Path, PurePosixPath
import tarfile


def rebuild_model_transport(chunks: list[bytes], info: dict, destination: Path) -> dict:
    if len(chunks)!=len(info['parts']) or not 0<info['archive_bytes']<=256*1024*1024:
        raise ValueError('Invalid adapter transport size')
    for raw,part in zip(chunks,info['parts']):
        if len(raw)!=part['bytes'] or hashlib.sha256(raw).hexdigest()!=part['sha256']:
            raise ValueError('Adapter transport part checksum mismatch')
    raw=b''.join(chunks)
    if len(raw)!=info['archive_bytes'] or hashlib.sha256(raw).hexdigest()!=info['archive_sha256']:
        raise ValueError('Adapter archive checksum mismatch')
    with tarfile.open(fileobj=io.BytesIO(raw),mode='r:') as archive:
        members=archive.getmembers()
        if len(members)>64 or {m.name for m in members}!=set(info['files']) or len({m.name for m in members})!=len(members):
            raise ValueError('Adapter inventory differs')
        payloads={}
        for member in members:
            if not member.isfile() or PurePosixPath(member.name).name!=member.name:
                raise ValueError('Unsafe adapter archive member')
            data=archive.extractfile(member).read();expected=info['files'][member.name]
            if len(data)!=expected['bytes'] or hashlib.sha256(data).hexdigest()!=expected['sha256']:
                raise ValueError('Adapter file checksum mismatch')
            payloads[member.name]=data
    if not {'adapter_config.json','adapter_model.safetensors'}<=payloads.keys():
        raise ValueError('Missing adapter weights or configuration')
    destination.mkdir(parents=True,exist_ok=False)
    for name,data in payloads.items():(destination/name).write_bytes(data)
    (destination/'transport_manifest.json').write_text(json.dumps(info,indent=2))
    return {'state':'adapter_downloaded_and_verified','directory':str(destination),
            'archive_sha256':info['archive_sha256'],'files':info['files']}


def verify_and_extract(raw: bytes, expected_sha: str, destination: Path, *,
                       max_uncompressed_bytes: int = 64 * 1024 * 1024) -> dict:
    if hashlib.sha256(raw).hexdigest()!=expected_sha:
        raise ValueError('Evidence archive checksum mismatch')
    with tarfile.open(fileobj=io.BytesIO(raw),mode='r:gz') as archive:
        members=archive.getmembers()
        if len(members)>4096 or len({m.name for m in members})!=len(members):
            raise ValueError('Invalid archive inventory')
        if sum(m.size for m in members)>max_uncompressed_bytes:
            raise ValueError('Evidence exceeds the uncompressed size limit')
        for member in members:
            path=PurePosixPath(member.name)
            if not member.isfile() or path.is_absolute() or '..' in path.parts:
                raise ValueError('Unsafe evidence member')
        manifest=json.loads(archive.extractfile('manifest.json').read())
        if {m.name for m in members}!=set(manifest['files'])|{'manifest.json'}:
            raise ValueError('Manifest does not cover the archive exactly')
        payloads={}
        for name,info in manifest['files'].items():
            data=archive.extractfile(name).read()
            if len(data)!=info['bytes'] or hashlib.sha256(data).hexdigest()!=info['sha256']:
                raise ValueError('Evidence member changed: '+name)
            payloads[name]=data
    destination.mkdir(parents=True,exist_ok=False)
    for name,data in payloads.items():
        path=destination/name;path.parent.mkdir(parents=True,exist_ok=True)
        path.write_bytes(data)
    (destination/'manifest.json').write_text(json.dumps(manifest,indent=2))
    return manifest


def score_collected(root: Path, *, repository: Path, expected_config: dict | None = None,
                    submission_order: str = 'split') -> dict:
    from datamate.eval_pa import evaluate_predictions
    from datamate.splits import get_experiment_split
    config=json.loads((root/'config.json').read_text())
    if expected_config is not None and config!=expected_config:
        raise ValueError('Downloaded experiment differs from the submitted configuration')
    ids=config['question_ids']
    if len(ids)!=len(set(ids)):
        raise ValueError('Duplicate requested question')
    questions={q['id']:q for q in map(json.loads,(repository/'dataset/train/questions.jsonl').read_text().splitlines())}
    allowed=set(get_experiment_split().development_businesses)
    if any(qid not in questions or questions[qid]['business_id'] not in allowed for qid in ids):
        raise ValueError('Scoring is restricted to development questions')
    records=[json.loads(line) for line in (root/'submission.jsonl').read_text().splitlines() if line.strip()]
    if len(records)!=len(ids) or len({r['id'] for r in records})!=len(ids) or {r['id'] for r in records}!=set(ids):
        raise ValueError('Prediction IDs are incomplete or duplicated')
    # run_split restores the original split order, independent of a selection manifest's ordering.
    if submission_order not in {'split','selection_manifest'}:
        raise ValueError('Unknown submission order convention')
    ordered=ids if submission_order=='selection_manifest' else [qid for qid in questions if qid in set(ids)]
    if [r['id'] for r in records]!=ordered:
        raise ValueError('Submission is not in the original question order')
    for record in records:
        trace=json.loads((root/'traces'/(record['id']+'.json')).read_text())
        if trace['question_id']!=record['id'] or trace['final_record']!=record:
            raise ValueError('Trace and submitted answer differ')
    gold={row['id']:row for row in map(json.loads,(repository/'dataset/train/answers.jsonl').read_text().splitlines()) if row['id'] in set(ids)}
    report=asdict(evaluate_predictions({r['id']:r for r in records},[gold[qid] for qid in ids]))
    result={'state':'independently_scored','job':config['name'],'score':report,
            'trace_count':len(records),'submission_order':submission_order,
            'config_sha256':hashlib.sha256((root/'config.json').read_bytes()).hexdigest()}
    (root/'independent_score.json').write_text(json.dumps(result,ensure_ascii=False,indent=2))
    return result

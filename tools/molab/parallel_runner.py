"""Run up to two notebook queues through one authenticated browser owner.

Each slot reuses its notebook for subsequent jobs, so queued jobs never create
a third GPU session. Child runners borrow a page and cannot close the owner's
browser or release its profile lock.
"""

from __future__ import annotations

import argparse
import asyncio
import base64
from contextlib import suppress
import json
from pathlib import Path
import sys
from typing import Any

from tools.molab.molab_runner import (
    MolabConfig, MolabRunner, async_playwright, compact_stream_event,
    prepare_dataset_files, load_reconnect_target,
)


class BorrowedPageContext:
    def __init__(self, page: Any, release=None) -> None:
        self.pages = [page]
        self.release = release

    async def close(self) -> None:
        # The owner keeps both pages alive until both queues have finished.
        if self.release:
            self.release()
        return None


class SharedPageRunner(MolabRunner):
    def __init__(self, config: MolabConfig, *, page: Any, event_callback=None, setup_lock=None) -> None:
        super().__init__(config, event_callback=event_callback)
        self._setup_lock = setup_lock
        self._owns_setup_lock = False
        self._borrowed_context = BorrowedPageContext(page,self._release_setup_lock)

    def _release_setup_lock(self):
        if self._owns_setup_lock:
            self._owns_setup_lock=False
            self._setup_lock.release()

    async def _launch_browser(self, playwright):
        if self._setup_lock is not None:
            await self._setup_lock.acquire()
            self._owns_setup_lock=True
        await self._borrowed_context.pages[0].bring_to_front()
        return self._borrowed_context

    async def _wait_for_execution(self,*args,**kwargs):
        # Pointer/keyboard setup is serial; the two cloud jobs execute concurrently.
        self._release_setup_lock()
        progress_path=self.config.metadata.get('training_progress_path')
        if not progress_path:
            return await super()._wait_for_execution(*args,**kwargs)
        expected=self.config.metadata['experiment_config']['name']
        if progress_path!=f'/marimo/datamate_training/{expected}/training/progress.json':
            raise ValueError('Unexpected owned training progress path')
        frame=args[0]
        async def watch_training():
            previous=None
            previous_evaluation=None
            while True:
                try:
                    value=await frame.evaluate('''async path => {
                        const r=await fetch('/api/files/download?path='+encodeURIComponent(path),{credentials:'same-origin'});
                        if(!r.ok)return null;const s=await r.text();if(s.length>65536)throw new Error('Progress too large');return JSON.parse(s);
                    }''',progress_path)
                    if value is not None:
                        progress={key:value[key] for key in ['state','optimizer_step','optimizer_updates','loss','gradient_norm',
                            'learning_rate','examples_seen','supervised_tokens','elapsed_seconds','peak_allocated_gb','adapter_sha256'] if key in value}
                        if progress!=previous:
                            target=Path(self.config.run_dir)/f'run_{self.run_id}.training_progress.json'
                            temporary=target.with_suffix('.tmp');temporary.write_text(json.dumps(progress,indent=2));temporary.replace(target)
                            await self._emit('training_progress',**progress);previous=progress
                    evaluation={}
                    for phase in ('baseline','trained'):
                        phase_path=f'/marimo/datamate_training/{expected}/{phase}/progress.json'
                        value=await frame.evaluate('''async path => {
                            const r=await fetch('/api/files/download?path='+encodeURIComponent(path),{credentials:'same-origin'});
                            if(!r.ok)return null;const s=await r.text();if(s.length>65536)throw new Error('Progress too large');return JSON.parse(s);
                        }''',phase_path)
                        if value is not None:
                            evaluation[phase]={key:value[key] for key in ['state','completed','questions','last_question_id','elapsed_seconds'] if key in value}
                    if evaluation and evaluation!=previous_evaluation:
                        target=Path(self.config.run_dir)/f'run_{self.run_id}.evaluation_progress.json'
                        temporary=target.with_suffix('.tmp');temporary.write_text(json.dumps(evaluation,indent=2));temporary.replace(target)
                        await self._emit('paired_evaluation_progress',phases=evaluation);previous_evaluation=evaluation
                except asyncio.CancelledError:raise
                except Exception as exc:
                    await self._emit('training_progress_unavailable',error_type=type(exc).__name__)
                await asyncio.sleep(5)
        watcher=asyncio.create_task(watch_training())
        try:return await super()._wait_for_execution(*args,**kwargs)
        finally:
            watcher.cancel()
            with suppress(asyncio.CancelledError):await watcher

    async def _upload_datasets(self,frame,page):
        original=self.config.dataset_files
        if not original:
            return
        if not self.config.metadata.get('reuse_verified_transport_inputs'):
            return await super()._upload_datasets(frame,page)
        import re
        if any(not re.fullmatch(r'molab_delta_[a-f0-9]{12}_[0-9]{3}\.txt',item.name) for item in original):
            raise ValueError('Explicit reuse is restricted to checksum-verified immutable transport parts')
        listing=await frame.evaluate('''async () => {
            const r=await fetch('/api/files/list_files',{method:'POST',credentials:'same-origin',headers:{'Content-Type':'application/json'},body:JSON.stringify({})});
            return r.ok ? {status:r.status,data:await r.json()} : {status:r.status};
        }''')
        if listing['status']!=200:
            raise ValueError('Native Files listing unavailable for explicit input reuse')
        data=listing['data'];existing={row['path']:row for row in data['files']}
        missing=[]
        for item in original:
            present=existing.get(data['root'].rstrip('/')+'/'+item.name)
            if present is None:
                missing.append(item)
            elif present.get('size')!=item.size_bytes:
                raise ValueError('Existing transport size differs; refuse overwrite')
        self.config.dataset_files=missing
        try:
            await super()._upload_datasets(frame,page)
        finally:
            self.config.dataset_files=original

    def _release_profile_lock(self) -> None:
        # This runner never acquired the owner's lock.
        self._release_setup_lock()
        return None

    async def _extract_results(self, frame, page, *args, **kwargs):
        result = await super()._extract_results(frame,page,*args,**kwargs)
        evidence = next((a for a in result.artifacts if a.get('name')=='research_evidence'),None)
        if not (result.success and result.execution_verified and result.gpu_verified and evidence):
            return result
        from scripts.collect_research_evidence import verify_and_extract, score_collected, rebuild_model_transport
        info=evidence['value']
        expected=self.config.metadata.get('experiment_config')
        if (not info['path'].endswith('/evidence.tar.gz') or info['bytes']>16*1024*1024
                or (expected and Path(info['path']).parent.name!=expected['name'])):
            raise ValueError('Unexpected owned research artifact')
        downloaded=await frame.evaluate('''async path => {
            const response=await fetch('/api/files/download?path='+encodeURIComponent(path),{credentials:'same-origin'});
            if(!response.ok) return {status:response.status};
            const bytes=new Uint8Array(await response.arrayBuffer());
            if(bytes.length>16777216) throw new Error('Evidence archive too large');
            let binary=''; for(let i=0;i<bytes.length;i+=8192) binary+=String.fromCharCode(...bytes.subarray(i,i+8192));
            return {status:200,b64:btoa(binary)};
        }''',info['path'])
        if downloaded['status']!=200:
            if not info.get('archive_gz_b64'):
                raise ValueError('Owned artifact download HTTP '+str(downloaded['status']))
            raw=base64.b64decode(info['archive_gz_b64'],validate=True)
        else:
            raw=base64.b64decode(downloaded['b64'],validate=True)
        if len(raw)!=info['bytes']:
            raise ValueError('Evidence byte count differs')
        destination=Path(self.config.run_dir)/'evidence'/self.run_id
        verify_and_extract(raw,info['sha256'],destination)
        repository=Path(__file__).resolve().parents[2]
        runtime=json.loads((destination/'runtime.json').read_text())
        expected_source=self.config.metadata.get('inference_source_sha256')
        if expected_source and runtime.get('inference_source_sha256')!=expected_source:
            raise ValueError('Collected inference source differs from the submitted experiment')
        source_root=str(repository/'src')
        if source_root not in sys.path:
            sys.path.insert(0,source_root)
        score=score_collected(destination,repository=repository,expected_config=expected,
                              submission_order=self.config.metadata.get('submission_order','split'))
        self.metadata['evidence']={'directory':str(destination),'archive_sha256':info['sha256'],**score}
        print(json.dumps({'event':'research_evidence_collected','run_id':self.run_id,**score}),flush=True)
        baseline=self.config.metadata.get('baseline_config')
        if baseline:
            paired=score_collected(destination/'baseline',repository=repository,expected_config=baseline)
            self.metadata['paired_baseline']={'directory':str(destination/'baseline'),**paired}
            comparison={'baseline':paired['score'],'trained':score['score'],
                        'trained_minus_base_pa':score['score']['pa_score']-paired['score']['pa_score']}
            (destination/'training_comparison.json').write_text(json.dumps(comparison,indent=2))
            print(json.dumps({'event':'training_comparison','run_id':self.run_id,**comparison}),flush=True)
        model=next((a for a in result.artifacts if a.get('name')=='research_model'),None)
        if model:
            transport=model['value'];parts=transport['parts']
            if not 0<len(parts)<=64 or transport['archive_bytes']>256*1024*1024:
                raise ValueError('Invalid owned adapter artifact')
            chunks=[]
            for index,part in enumerate(parts):
                remote=Path(part['path'])
                if (remote.parent.name!='model_parts' or remote.parent.parent.name!=expected['name'] or
                    remote.name!=f'adapter_{index:03d}.part' or not 0<part['bytes']<=8*1024*1024):
                    raise ValueError('Unexpected adapter transport path')
                data=await frame.evaluate('''async path => {
                    const r=await fetch('/api/files/download?path='+encodeURIComponent(path),{credentials:'same-origin'});
                    if(!r.ok) return {status:r.status};
                    const bytes=new Uint8Array(await r.arrayBuffer());
                    if(bytes.length>8388608) throw new Error('Adapter part too large');
                    let s='';for(let i=0;i<bytes.length;i+=8192)s+=String.fromCharCode(...bytes.subarray(i,i+8192));
                    return {status:200,b64:btoa(s)};
                }''',part['path'])
                if data['status']!=200:raise ValueError('Adapter part download HTTP '+str(data['status']))
                chunks.append(base64.b64decode(data['b64'],validate=True))
            self.metadata['model_artifact']=rebuild_model_transport(chunks,transport,Path(self.config.run_dir)/'models'/self.run_id)
            training=next((a for a in result.artifacts if a.get('name')=='research_training'),None)
            if not training:raise ValueError('Adapter has no training provenance artifact')
            from datamate.calibration.abstention import adapter_fingerprint
            local_fingerprint=adapter_fingerprint(self.metadata['model_artifact']['directory'])
            if local_fingerprint!=training['value']['adapter_sha256'] or local_fingerprint!=runtime.get('adapter_sha256'):
                raise ValueError('Downloaded adapter differs from the trained/evaluated weights')
            self.metadata['model_artifact']['adapter_sha256']=local_fingerprint
            print(json.dumps({'event':'trained_model_collected','run_id':self.run_id,**self.metadata['model_artifact']}),flush=True)
        return result


def validate_slots(slots: list[dict]) -> None:
    if not 1 <= len(slots) <= 2:
        raise ValueError('One or two GPU notebook slots are supported')
    names = [slot['name'] for slot in slots]
    if len(set(names)) != len(names):
        raise ValueError('Slot names must be unique')
    urls = [slot['session_url'] for slot in slots if slot.get('session_url')]
    if len(set(urls)) != len(urls):
        raise ValueError('Concurrent slots must own different notebooks')
    jobs = [job for slot in slots for job in slot['jobs']]
    if not jobs or len({job['name'] for job in jobs}) != len(jobs):
        raise ValueError('Jobs must have unique names')
    for job in jobs:
        if not Path(job['source']).is_file():
            raise ValueError('Missing source for '+job['name'])


async def run_queues(slots: list[dict], run_dir: Path, *, runner_class=SharedPageRunner,
                     queue_path: Path | None = None) -> list[dict]:
    validate_slots(slots)
    # Adapter collection imports the calibration fingerprint helper, which needs
    # NumPy. Fail before acquiring notebooks instead of after GPU work completes.
    if any(job.get('metadata',{}).get('baseline_config') for slot in slots for job in slot['jobs']):
        try:
            __import__('numpy')
        except ImportError as exc:
            raise RuntimeError('Training artifact collection requires NumPy in the local observer environment') from exc
    run_dir.mkdir(parents=True, exist_ok=True)
    state = {'state': 'starting', 'max_gpu_sessions': 2, 'slots': {}}
    state_path = run_dir / 'parallel_queue.json'

    def save():
        tmp = state_path.with_suffix('.tmp')
        tmp.write_text(json.dumps(state, ensure_ascii=False, indent=2))
        tmp.replace(state_path)

    owner = MolabRunner(MolabConfig(capture_screenshot=False))
    context = None
    save()
    try:
        async with async_playwright() as playwright:
            context = await owner._launch_browser(playwright)
            setup_lock=asyncio.Lock()

            async def slot_worker(slot):
                page = await context.new_page()
                url = slot.get('session_url')
                rows = []
                index = 0
                submitted = []
                while True:
                    live = json.loads(queue_path.read_text()) if queue_path else {'slots':slots,'closed':True}
                    validate_slots(live['slots'])
                    if [s['name'] for s in live['slots']] != [s['name'] for s in slots]:
                        raise ValueError('Live queue cannot change GPU slots')
                    current = next(s for s in live['slots'] if s['name']==slot['name'])
                    if current['jobs'][:index] != submitted:
                        raise ValueError('Submitted jobs are immutable; only append new jobs')
                    if index >= len(current['jobs']):
                        if live.get('closed',True):
                            break
                        await asyncio.sleep(2)
                        continue
                    job = current['jobs'][index]
                    submitted.append(job)
                    index += 1
                    entry = {'job': job['name'], 'state': 'starting', 'session_url': url}
                    state['slots'][slot['name']] = entry
                    save()

                    def event(data):
                        nonlocal url
                        if data.get('run_id'):
                            entry['run_id'] = data['run_id']
                        if data.get('event') in {'session_ready', 'session_identified'}:
                            url = data['url']
                            entry['session_url'] = url
                        if data.get('event') == 'execution_triggered':
                            entry['state'] = 'running'
                        if data.get('event') not in {'progress', 'log'}:
                            save()
                        print(json.dumps({'slot':slot['name'], 'job':job['name'],
                                          **compact_stream_event(data)}), flush=True)

                    config = MolabConfig(
                        gpu='blackwell', verify_gpu=True,
                        preserve_existing_session=bool(url) and not job.get('attach_existing_compute',False),
                        append_code_cell=bool(url),
                        capture_screenshot=False, timeout=job.get('timeout', 21600),
                        iframe_timeout_ms=180000, run_dir=str(run_dir.resolve()),
                        run_name=job['name'], store_source_snapshot=True,
                        dataset_files=prepare_dataset_files(job.get('datasets', [])),
                        metadata={'slot':slot['name'], 'job':job['name'],
                                  'reuse_verified_transport_inputs':True, **job.get('metadata', {})},
                    )
                    code=Path(job['source']).read_text()
                    if job.get('reconnect_run'):
                        target=load_reconnect_target(job['reconnect_run'],job.get('reconnect_run_dir',str(run_dir.resolve())))
                        url=target.session_url
                        code=''
                        config.verify_gpu=False
                        config.store_source_snapshot=False
                        config.reconnects_run_id=job['reconnect_run']
                        config.reconnect_marker=target.execution_marker
                        config.expected_execution_source_sha256=target.execution_source_sha256
                        config.preserve_existing_session=True
                        config.dataset_files=[]
                    runner = runner_class(config, page=page, event_callback=event, setup_lock=setup_lock)
                    try:
                        result = await runner.run(code=code, session_url=url)
                        url = result.session_url or url
                        entry.update(state='complete' if result.success else 'failed',
                                     success=result.success, status=result.status, session_url=url)
                        rows.append({'job':job['name'], 'run_id':result.run_id,
                                     'success':result.success, 'session_url':url})
                        save()
                        if not result.success:
                            break
                    except Exception as exc:
                        entry.update(state='failed', error_type=type(exc).__name__)
                        rows.append({'job':job['name'], 'run_id':runner.run_id, 'success':False})
                        save()
                        break
                return rows

            groups = await asyncio.gather(*(slot_worker(slot) for slot in slots))
            state['state'] = 'complete' if all(row['success'] for group in groups for row in group) else 'failed'
            save()
            await context.close()
            context = None
            return [row for group in groups for row in group]
    finally:
        if context is not None:
            with suppress(Exception):
                await context.close()
        owner._release_profile_lock()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--jobs', type=Path, required=True)
    parser.add_argument('--run-dir', type=Path, required=True)
    args = parser.parse_args()
    slots = json.loads(args.jobs.read_text())['slots']
    rows = asyncio.run(run_queues(slots, args.run_dir, queue_path=args.jobs))
    print(json.dumps({'event':'queues_finished','jobs':rows}), flush=True)
    raise SystemExit(0 if all(row['success'] for row in rows) else 1)


if __name__ == '__main__':
    main()

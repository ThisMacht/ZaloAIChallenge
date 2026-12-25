import asyncio
import importlib.util
import json
from pathlib import Path
import pytest


def _module():
    path = Path(__file__).resolve().parents[1] / 'tools/molab/parallel_runner.py'
    # The runner's Playwright dependencies live in its own cached environment.
    import sys, types
    fake = types.ModuleType('tools.molab.molab_runner')
    fake.MolabRunner = type('Runner', (), {})
    for name in ['MolabConfig','async_playwright','compact_stream_event','prepare_dataset_files','load_reconnect_target']:
        setattr(fake, name, None)
    previous = sys.modules.get(fake.__name__)
    sys.modules[fake.__name__] = fake
    try:
        spec = importlib.util.spec_from_file_location('parallel_runner_test', path)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        return module
    finally:
        if previous is None:
            sys.modules.pop(fake.__name__, None)
        else:
            sys.modules[fake.__name__] = previous


def test_slot_limits_and_notebook_ownership(tmp_path):
    module = _module()
    source = tmp_path/'job.py'; source.write_text('print(1)')
    def slot(name, url):
        return {'name':name,'session_url':url,'jobs':[{'name':name,'source':str(source)}]}
    module.validate_slots([slot('a','notebook-a'),slot('b','notebook-b')])
    with pytest.raises(ValueError, match='different notebooks'):
        module.validate_slots([slot('a','same'),slot('b','same')])
    with pytest.raises(ValueError, match='One or two'):
        module.validate_slots([slot('a','a'),slot('b','b'),slot('c','c')])


def test_child_cleanup_does_not_close_owner_page():
    module = _module()
    page = object()
    borrowed = module.BorrowedPageContext(page)
    asyncio.run(borrowed.close())
    assert borrowed.pages == [page]


def test_paired_status_does_not_report_baseline_as_adapter_completion(tmp_path):
    from scripts.research_status import status

    (tmp_path/'parallel_queue.json').write_text(json.dumps({'slots':{'b':{
        'job':'pilot','run_id':'test','state':'running'}}}))
    (tmp_path/'run_test.jsonl').write_text(json.dumps({'event':'log',
        'text':'{"completed": 80, "total": 80}'})+'\n')
    phases={'baseline':{'state':'complete','completed':80,'questions':80},
            'trained':{'state':'running','completed':5,'questions':80}}
    (tmp_path/'run_test.evaluation_progress.json').write_text(json.dumps(phases))
    report=status(tmp_path)['slots']['b']
    assert report['paired_evaluation']==phases
    assert 'questions_completed' not in report


def test_missing_collection_dependency_fails_before_opening_notebooks(tmp_path, monkeypatch):
    import builtins

    module = _module()
    source=tmp_path/'job.py';source.write_text('print(1)')
    slots=[{'name':'b','jobs':[{'name':'pilot','source':str(source),
                              'metadata':{'baseline_config':{'name':'base'}}}]}]
    original_import=builtins.__import__
    def without_numpy(name,*args,**kwargs):
        if name=='numpy':raise ModuleNotFoundError("No module named 'numpy'")
        return original_import(name,*args,**kwargs)
    monkeypatch.setattr(builtins,'__import__',without_numpy)
    with pytest.raises(RuntimeError,match='local observer environment'):
        asyncio.run(module.run_queues(slots,tmp_path/'runs'))
    assert not (tmp_path/'runs').exists()


def test_progress_reads_full_log_snapshots_after_reconnect(tmp_path):
    from scripts.research_status import current_progress

    path=tmp_path/'run.jsonl'
    path.write_text(json.dumps({'event':'log','full_text':
        '{"completed": 280, "total": 320}\n{"completed": 300, "total": 320}'})+'\n')
    assert current_progress(path)['questions_completed']==300

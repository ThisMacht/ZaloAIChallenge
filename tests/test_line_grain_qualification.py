import hashlib
import io
import json
import tarfile
from types import SimpleNamespace

import pytest

from scripts.qualify_line_grain import load_traces, qualify


def test_trace_admission_checks_hash_and_question_binding(tmp_path):
    question = dict(id='q_fixture', business_id='fixture', question='Count?', as_of_date='2026-01-01')
    trace = dict(question_id=question['id'], **{k: v for k, v in question.items() if k != 'id'})
    raw = json.dumps(trace).encode()
    name = 'traces/q_fixture.json'
    def archive(digest):
        path = tmp_path / 'evidence.tar.gz'
        with tarfile.open(path, 'w:gz') as tar:
            for entry, data in [(name, raw), ('manifest.json', json.dumps(dict(
                    files={name: {'sha256': digest}})).encode())]:
                info = tarfile.TarInfo(entry)
                info.size = len(data)
                tar.addfile(info, io.BytesIO(data))
        return path
    path = archive(hashlib.sha256(raw).hexdigest())
    assert load_traces(path, [question]) == {'q_fixture': trace}
    with pytest.raises(ValueError, match='Trace/question'):
        load_traces(path, [{**question, 'business_id': 'other'}])
    path = archive('bad')
    with pytest.raises(ValueError, match='checksum'):
        load_traces(path, [question])


def test_protected_cohort_refused_before_any_trace_or_label_access(tmp_path, monkeypatch):
    from scripts import qualify_line_grain as q
    study = tmp_path / 'study.json'
    study.write_text(json.dumps(dict(questions=[dict(id='q_fixture', business_id='reserved')],
                                    configs={'control': {'question_ids': ['q_fixture']}})))
    monkeypatch.setattr(q, 'get_experiment_split', lambda: SimpleNamespace(development_businesses=['dev']))
    # Paths deliberately absent: admission must fail before opening them.
    args = SimpleNamespace(study=study, archive=tmp_path/'absent', split=tmp_path/'absent',
                           databases=tmp_path/'absent', output=tmp_path/'result')
    with pytest.raises(ValueError, match='development-only'):
        qualify(args)
    assert not args.output.exists()


def test_unknown_audit_mode_refused_before_input_access():
    with pytest.raises(ValueError, match='Unsupported qualification audit'):
        qualify(SimpleNamespace(audit='typo'))

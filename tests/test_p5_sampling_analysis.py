import copy
import hashlib
import io
import tarfile

import pytest

from scripts import analyze_p5_sampling as analysis


def controls():
    traces, rows = {}, []
    for i in range(610):
        qid = f'q_{i:x}'
        attempt = dict(raw_output='raw', code='code', error=None, record={'type': 'number', 'answer': 1},
                       generation=dict(prompt_tokens=10, tokens_generated=5))
        traces[qid] = dict(sql_attempts=[copy.deepcopy(attempt) for _ in range(2 if i < 321 else 1)],
                           final_record=dict(id=qid, type='number', answer=1), retrieval_evidence=[])
        rows.append(dict(id=qid, score=1 if i < 259 else -1 if i < 484 else 0))
    return traces, rows


def test_checkpoint_requires_program_identity_as_well_as_counts_and_scores():
    historical, rows = controls()
    current = copy.deepcopy(historical)
    assert analysis.checkpoint(current, historical, rows, rows)['passed']
    current['q_0']['sql_attempts'][0]['code'] = 'different computation'
    result = analysis.checkpoint(current, historical, rows, rows)
    assert not result['passed']
    assert result['generated_sequences'] == 931
    assert result['changed_ids']['initial_code'] == ['q_0']


def test_checkpoint_detects_extra_repair_and_keeps_row_permutations_separate():
    historical, rows = controls()
    current = copy.deepcopy(historical)
    table = dict(id='q_0', type='table', answer=dict(columns=['item'], rows=[['A'], ['B']]))
    historical['q_0']['final_record'] = table
    current['q_0']['final_record'] = {**table, 'answer': dict(columns=['item'], rows=[['B'], ['A']])}
    assert analysis.checkpoint(current, historical, rows, rows)['passed']
    current['q_0']['sql_attempts'].append(copy.deepcopy(current['q_0']['sql_attempts'][0]))
    result = analysis.checkpoint(current, historical, rows, rows)
    assert not result['passed'] and result['generated_sequences'] == 932
    assert result['changed_ids']['generation_count'] == ['q_0']
    assert result['final_record_difference_counts']['table_row_permutation'] == 1
    current_rows = copy.deepcopy(rows); current_rows[0]['score'] = 0
    assert not analysis.checkpoint(historical, historical, current_rows, rows)['passed']


@pytest.mark.parametrize('bad', ['checksum', 'inventory', 'link'])
def test_outer_rejects_tampering_before_references_or_receipt_access(tmp_path, monkeypatch, bad):
    raw = io.BytesIO()
    with tarfile.open(fileobj=raw, mode='w:gz') as archive:
        for name in analysis.OUTER if bad == 'link' else ['../escape']:
            member = tarfile.TarInfo(name)
            if bad == 'link':
                member.type = tarfile.SYMTYPE; member.linkname = '/tmp/external'
                archive.addfile(member)
            else:
                member.size = 1; archive.addfile(member, io.BytesIO(b'x'))
    path = tmp_path / 'bad.tar.gz'; path.write_bytes(raw.getvalue())
    digest = hashlib.sha256(raw.getvalue()).hexdigest() if bad != 'checksum' else '0' * 64
    path.with_name(path.name + '.sha256').write_text(digest + '  ' + path.name + '\n')
    monkeypatch.setattr(analysis, 'selected_gold', lambda *a: pytest.fail('No reference access permitted'))
    monkeypatch.setattr(analysis, 'ROOT', tmp_path / 'nonexistent')
    with pytest.raises(ValueError, match='checksum|inventory'):
        analysis.analyze(path)


@pytest.mark.parametrize('delta,legacy,slowdown,informative,expected', [
    (0.02295, 'keep', 0, True, 'INCONCLUSIVE'),
    (0.023, 'keep', 0, True, 'INCONCLUSIVE'),
    (-0.023, 'reject', 0, True, 'INCONCLUSIVE'),
    (-0.03, 'reject', 0, True, 'REJECT'),
    (0.03, 'reject', 0, True, 'REJECT'),
    (0.03, 'keep', 0, True, 'KEEP_CANDIDATE'),
    (0.03, 'keep', 0.21, True, 'INCONCLUSIVE_RUNTIME_REVIEW'),
    (0.03, 'keep', 0, False, 'INCONCLUSIVE'),
])
def test_null_band_does_not_become_a_false_keep(delta, legacy, slowdown, informative, expected):
    assert analysis.noise_aware_verdict(delta, legacy, slowdown=slowdown, informative=informative) == expected


def test_paired_report_includes_all_nine_transitions_and_score_change_scope():
    left = [dict(id='a', score=1, category='quantity'), dict(id='b', score=0, category='quantity')]
    right = [dict(id='a', score=-1, category='quantity'), dict(id='b', score=0, category='quantity')]
    report = analysis.paired_report(left, right, {'a':'one', 'b':'two'})
    assert len(report['transitions']) == 9 and sum(report['transitions'].values()) == 2
    assert report['transitions']['1->-1'] == 1 and report['transitions']['-1->1'] == 0
    assert report['score_changed_questions'] == report['score_changed_businesses'] == 1


def test_diversity_separates_raw_changes_from_table_permutations():
    traces, _ = controls()
    old = {'q_0': traces['q_0']}; old['q_0']['business_id'] = 'business'
    old['q_0']['final_record'] = dict(type='table', answer=dict(columns=['item'], rows=[['A'], ['B']]))
    new = copy.deepcopy(old)
    new['q_0']['final_record']['answer']['rows'].reverse()
    report = analysis.diversity(old, new)
    assert report['final_record_changes'] == 1 and report['initial_raw_changes'] == 0
    assert report['final_record_difference_counts'] == {'table_row_permutation':1}


def test_amendment_snapshot_precedes_any_treatment_reference_comparison(tmp_path, monkeypatch):
    class ScoringReached(Exception):
        pass
    monkeypatch.setattr(analysis.subprocess, 'check_output', lambda *a, **kw: 'commit' if kw.get('text') else b'# approved protocol')
    def scorer(*args):
        assert (tmp_path / 'protocol_before_treatment.md').read_bytes() == b'# approved protocol'
        raise ScoringReached()
    monkeypatch.setattr(analysis, 'score_run', scorer)
    with pytest.raises(ScoringReached):
        analysis.evaluate_approved_pair({}, {'treatment':{}}, {'treatment':{}}, {}, {}, [], [], {}, tmp_path)


def test_scoring_amendment_cannot_authorize_another_archive(tmp_path, monkeypatch):
    monkeypatch.setattr(analysis, 'read_outer', lambda path: ('f' * 64, {}))
    monkeypatch.setattr(analysis, 'selected_gold', lambda *a: pytest.fail('No reference access permitted'))
    with pytest.raises(ValueError, match='reviewed archive'):
        analysis.analyze(tmp_path / 'unapproved', score_approved_pair=True)

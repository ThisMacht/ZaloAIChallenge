import hashlib
import pytest

from datamate.compiler import compile_business
from scripts.audit_p5_prompts import TOKENIZER_FILES, admit_controller_source, render_business, verify_tokenizer


def tokenizer_files(tmp_path):
    metadata = tmp_path / '.cache/huggingface/download'
    metadata.mkdir(parents=True)
    for name in TOKENIZER_FILES:
        raw = b'synthetic tokenizer fixture'
        (tmp_path / name).write_bytes(raw)
        etag = hashlib.sha256(raw).hexdigest() if name == 'tokenizer.json' else hashlib.sha1(
            b'blob ' + str(len(raw)).encode() + b'\0' + raw).hexdigest()
        (metadata / (name + '.metadata')).write_text('revision\n' + etag + '\n')


@pytest.mark.parametrize('bad', ['revision', 'content', 'missing', 'empty_metadata'])
def test_tokenizer_rejects_wrong_revision_modified_content_or_missing_asset(tmp_path, bad):
    tokenizer_files(tmp_path)
    assert len(verify_tokenizer(tmp_path, 'revision')) == 5
    if bad == 'revision':
        (tmp_path / '.cache/huggingface/download/config.json.metadata').write_text('other\nwrong\n')
    elif bad == 'content':
        (tmp_path / 'tokenizer.json').write_bytes(b'changed')
    elif bad == 'missing':
        (tmp_path / 'vocab.json').unlink()
    else:
        (tmp_path / '.cache/huggingface/download/config.json.metadata').write_text('')
    with pytest.raises(ValueError, match='revision differs|content differs|Missing tokenizer'):
        verify_tokenizer(tmp_path, 'revision')


def test_render_audit_uses_actual_hooks_and_reports_mismatches_without_model_calls(tmp_path):
    shop = tmp_path / 'shop'; shop.mkdir()
    (shop / 'sales.csv').write_text('Tên sản phẩm,Số lượng,Ngày\nCà phê,1,2026-01-01\n')
    compiled, _ = compile_business(shop, db_path=tmp_path / 'shop.duckdb')
    calls = []
    class Tokenizer:
        def apply_chat_template(self, messages, **kwargs):
            calls.append((messages, kwargs))
            return str(messages)
        def encode(self, text, **kwargs):
            return list(text)
    q = dict(id='q_test', business_id='shop', question='Số lượng cà phê?', as_of_date='2026-01-01')
    trace = dict(sql_attempts=[dict(generation=dict(prompt_sha256='0' * 64, prompt_tokens=0))], retrieval_evidence=None)
    row = list(render_business(compiled, [q], 'active rules', None, Tokenizer(), {'q_test':trace},
                               context_tokens=100000, max_tokens=640))[0]
    assert not row['hash_matches'] and not row['tokens_match'] and not row['retrieval_matches']
    assert row['tokens'] > 0 and 'active rules' in row['prompt']
    assert calls[0][1] == dict(tokenize=False, add_generation_prompt=True, enable_thinking=False)
    assert calls[0][0][1]['content'].find(q['question']) >= 0


def test_controller_admission_refuses_any_unrelated_source_change(tmp_path):
    frozen, current = tmp_path/'old', tmp_path/'new'
    for root in (frozen, current):
        (root/'agent').mkdir(parents=True)
        (root/'agent/prompts.py').write_text('frozen prompts')
        (root/'agent/vllm_backend.py').write_text('old backend' if root == frozen else 'new backend')
    for name in ('generation_evidence', 'self_consistency'):
        (current/f'agent/{name}.py').write_text('new opt-in code')
    assert len(admit_controller_source(frozen, current)) == 3
    (current/'agent/prompts.py').write_text('changed prompt')
    with pytest.raises(ValueError, match='Unexpected controller source delta'):
        admit_controller_source(frozen, current)

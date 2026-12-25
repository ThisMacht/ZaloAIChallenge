"""Reference payloads outside the frozen cohort must never be decoded."""


import pytest

from scripts.analyze_p4_screen610 import selected_gold


def test_reference_filter_skips_invalid_outside_payload(tmp_path):
    path = tmp_path / "answers.jsonl"
    path.write_bytes(
        b'{"id":"q_outside","answer": deliberately invalid JSON}\n'
        b'{"id":"q_selected","type":"number","answer":7}\n'
    )
    assert selected_gold(path, {"q_selected"}) == {
        "q_selected": {"id": "q_selected", "type": "number", "answer": 7}
    }


@pytest.mark.parametrize("content", [
    '{"id":"q_outside","type":"abstain"}\n',
    '{"id":"q_selected","type":"abstain"}\n' * 2,
])
def test_reference_filter_rejects_missing_or_duplicate_selected_rows(tmp_path, content):
    path = tmp_path / "answers.jsonl"
    path.write_text(content)
    with pytest.raises(ValueError):
        selected_gold(path, {"q_selected"})


def test_nested_id_cannot_select_an_outside_reference_payload(tmp_path):
    path = tmp_path / "answers.jsonl"
    path.write_bytes(b'{"payload":{"id":"q_selected"},"id":"q_outside","answer":INVALID_JSON}\n')
    with pytest.raises(ValueError, match='leading root id'):
        selected_gold(path, {"q_selected"})

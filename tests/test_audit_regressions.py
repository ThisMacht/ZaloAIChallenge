"""Regression cases from the plan/code audit, including real spawned processes."""

from __future__ import annotations

from contextlib import nullcontext
import json
import multiprocessing as mp
from pathlib import Path
import sys
import time
from types import SimpleNamespace

import duckdb
import pytest

from datamate.agent.context import prepare_chat_prompts
from datamate.agent.executor import PersistentSandboxPool, extract_python_code
from datamate.cli import _append_submission_record, _order_completed_submission, _run_gpu_shards
from datamate.compiler import compile_business
from datamate.eval_pa import match_number, score_single_prediction


class _CharacterTokenizer:
    eos_token_id = 0
    pad_token_id = 0

    def apply_chat_template(self, messages, **kwargs):
        return "\n".join(message["content"] for message in messages)

    def encode(self, text, **kwargs):
        return [ord(char) for char in text]

    def decode(self, ids, **kwargs):
        return "".join(chr(token) for token in ids if token)

    def __call__(self, texts, **kwargs):
        assert kwargs["truncation"] is False
        assert kwargs["add_special_tokens"] is False
        rows = [self.encode(text) for text in texts]
        width = max(map(len, rows))
        rows = [[0] * (width - len(row)) + row for row in rows]

        class Encoding(dict):
            def to(self, device):
                return self

        return Encoding(input_ids=SimpleNamespace(shape=(len(rows), width), rows=rows))


def test_complete_long_context_is_preserved_and_oversize_fails_closed():
    tokenizer = _CharacterTokenizer()
    messages = [{"role": "system", "content": "RULEBOOK " * 1100},
                {"role": "user", "content": "QUESTION AT THE END"}]
    accepted, _ = prepare_chat_prompts(tokenizer, [messages], input_budget=12000, enable_thinking=False)
    assert accepted[0][1].endswith("QUESTION AT THE END")
    assert accepted[0][1].startswith("RULEBOOK ")
    accepted, responses = prepare_chat_prompts(tokenizer, [messages], input_budget=8192, enable_thinking=False)
    assert accepted == []
    with pytest.raises(ValueError, match="Context budget exceeded"):
        exec(extract_python_code(responses[0]), {})


def test_hf_batch_keeps_question_order_and_reserves_generation(monkeypatch):
    from datamate.agent.hf_backend import HFTransformersChatBackend

    monkeypatch.setitem(sys.modules, "torch", SimpleNamespace(inference_mode=nullcontext))
    monkeypatch.setitem(sys.modules, "transformers", SimpleNamespace(StoppingCriteria=object, StoppingCriteriaList=list))
    backend = HFTransformersChatBackend.__new__(HFTransformersChatBackend)
    backend.tokenizer = _CharacterTokenizer()
    backend.max_input_tokens = 100
    backend.max_context_tokens = 100
    backend.enable_thinking = False
    backend.add_generation_prompt = True
    backend.prompt_suffix = ""
    backend.output_style = "python"
    backend.batch_size = 2
    backend.device = "cpu"
    generated = []

    def generate(**kwargs):
        generated.extend(kwargs["input_ids"].rows)
        return [row + [ord("!")] for row in kwargs["input_ids"].rows]

    backend.model = SimpleNamespace(generate=generate, config=SimpleNamespace(model_type="qwen3"))
    conversations = [[{"role": "user", "content": text}] for text in ("short", "x" * 95, "last")]
    responses = backend.generate_batch(conversations, max_tokens=10)
    assert responses[0] == responses[2] == "!"
    assert "Context budget exceeded" in responses[1]
    assert len(generated) == 2
    assert backend.last_generation_metadata[0]["tokens_generated"] == 1
    assert not backend.last_generation_metadata[0]["hit_token_limit"]
    assert backend.last_generation_metadata[1] == {"skipped": True, "reason": "context_budget"}

    # Distinguish actual budget exhaustion from EOS followed by batch padding.
    backend.model.generate = lambda **kwargs: [
        row + ([ord("!")] * 10 if index == 0 else [ord("!"), 0] + [0] * 8)
        for index, row in enumerate(kwargs["input_ids"].rows)
    ]
    backend.generate_batch([[{"role": "user", "content": text}] for text in ("a", "b")], max_tokens=10)
    limited, finished = backend.last_generation_metadata
    assert limited["hit_token_limit"] and not limited["ended_with_eos"]
    assert finished["ended_with_eos"] and not finished["hit_token_limit"]
    assert finished["tokens_generated"] == 2


def _make_db(path):
    con = duckdb.connect(str(path))
    con.execute("CREATE TABLE example (n INTEGER)")
    con.close()


def _probe_generated_exit(spec):
    pool = PersistentSandboxPool(max_workers=1)
    results = []
    try:
        for code in [
            "RESULT={'type':'number','answer':42}\nraise SystemExit(0)",
            "raise SystemExit(0)",
            "raise SystemExit(7)",
            "raise KeyboardInterrupt('generated script')",
            "RESULT={'type':'number','answer':43}",
        ]:
            try:
                out = pool.execute(code, spec["db"], "exit-probe", "2025-05-31")
                results.append({"ok": out.ok, "record": out.record, "error": out.error})
            except BaseException as exc:
                results.append({"escaped": type(exc).__name__})
    finally:
        pool.close()
    Path(spec["output"]).write_text(json.dumps(results))


def test_candidate_exit_cannot_terminate_the_controller_or_skip_later_questions(tmp_path):
    db = tmp_path / "exit.duckdb"
    _make_db(db)
    output = tmp_path / "outcomes.json"
    child = mp.get_context("spawn").Process(target=_probe_generated_exit,
                args=({"db": str(db), "output": str(output)},))
    child.start()
    child.join(timeout=15)
    if child.is_alive():
        child.kill()
        child.join()
    assert child.exitcode == 0 and output.is_file()
    outcomes = json.loads(output.read_text())
    assert all("escaped" not in item for item in outcomes)
    assert outcomes[0]["ok"] and outcomes[0]["record"]["answer"] == 42
    assert not outcomes[1]["ok"] and "without setting" in outcomes[1]["error"]
    assert not outcomes[2]["ok"] and "exited with code 7" in outcomes[2]["error"]
    assert not outcomes[3]["ok"] and "KeyboardInterrupt" in outcomes[3]["error"]
    assert outcomes[4]["ok"] and outcomes[4]["record"]["answer"] == 43


def _nested_sandbox_shard(spec):
    pool = PersistentSandboxPool(max_workers=1)
    try:
        outcome = pool.execute("RESULT={'type':'number','answer':42}", spec["db"], spec["id"], "2025-05-31")
        assert outcome.ok, outcome.error
        _append_submission_record(spec["output"], outcome.record)
        deadline = time.monotonic() + 15
        while not Path(spec["release"]).exists():
            if time.monotonic() >= deadline:
                raise RuntimeError("Test release timed out")
            time.sleep(0.02)
    finally:
        pool.close()


def _publish_then_fail(spec):
    _append_submission_record(spec["output"], {"id": "done", "type": "number", "answer": 42})
    raise RuntimeError("Simulated GPU worker failure")


def test_two_spawned_shards_can_spawn_sandboxes_and_publish_before_finishing(tmp_path):
    db = tmp_path / "example.duckdb"
    _make_db(db)
    output, release = tmp_path / "submission.jsonl", tmp_path / "release"
    output.touch()
    specs = [{"db": str(db), "id": str(i), "output": str(output), "release": str(release)} for i in range(2)]
    runner = mp.get_context("spawn").Process(target=_run_gpu_shards, args=(specs, _nested_sandbox_shard))
    runner.start()
    try:
        deadline = time.monotonic() + 15
        while len(output.read_text().splitlines()) < 2 and time.monotonic() < deadline:
            if runner.exitcode is not None:
                break
            time.sleep(0.02)
        assert runner.is_alive(), "Shard runner exited before the release signal"
        assert {json.loads(line)["id"] for line in output.read_text().splitlines()} == {"0", "1"}
    finally:
        release.touch()
        runner.join(timeout=10)
        if runner.is_alive():
            runner.kill()
            runner.join()
    assert runner.exitcode == 0


def test_worker_failure_preserves_scored_progress(tmp_path):
    output = tmp_path / "submission.jsonl"
    output.touch()
    with pytest.raises(RuntimeError, match="completed answers are preserved"):
        _run_gpu_shards([{"output": str(output)}], _publish_then_fail)
    _order_completed_submission(output, [{"id": "pending"}, {"id": "done"}])
    assert [json.loads(line) for line in output.read_text().splitlines()] == [
        {"id": "pending", "type": "abstain"}, {"id": "done", "type": "number", "answer": 42},
    ]


def test_sandbox_timeout_terminates_worker_and_recovers(tmp_path):
    db, marker = tmp_path / "data.duckdb", tmp_path / "late-write"
    _make_db(db)
    pool = PersistentSandboxPool(max_workers=1)
    try:
        assert pool.execute("RESULT={'type':'number','answer':1}", db, "warmup", "2025-05-31").ok
        workers = list(pool._pool._processes.values())
        code = f"import time\nfrom pathlib import Path\ntime.sleep(0.8)\nPath({str(marker)!r}).touch()"
        result = pool.execute(code, db, "timeout", "2025-05-31", timeout_s=0.1)
        assert not result.ok and "timed out" in result.error
        assert all(not worker.is_alive() for worker in workers)
        assert pool.execute("RESULT={'type':'number','answer':2}", db, "next", "2025-05-31").ok
        time.sleep(0.9)
        assert not marker.exists()
        assert not pool.execute("import os\nos._exit(1)", db, "crash", "2025-05-31").ok
        assert pool.execute("RESULT={'type':'number','answer':3}", db, "after_crash", "2025-05-31").ok
    finally:
        pool.close()


def test_blank_order_continuations_fill_metadata_without_losing_raw_cells(tmp_path):
    business = tmp_path / "shop"
    business.mkdir()
    (business / "so_ban_hang.csv").write_text(
        "Mã đơn,Ngày đặt,Tên hàng,Thành tiền,Trạng thái\n"
        "ORD001,2025-05-01,Cà phê,10000,Hoàn thành\n"
        ",,Trà sữa,20000,\n"
        ",,Trà sữa,20000,\n"
        "ORD002,2025-05-02,Cà phê,5000,Hoàn thành\n"
        ",,Trà sữa,20000,\n", encoding="utf-8",
    )
    _, con = compile_business(business, keep_connection=True)
    try:
        rows = con.execute('SELECT "Mã đơn", "Mã đơn__ffill", "Ngày đặt__date", "__order_status" FROM so_ban_hang').fetchall()
        assert len(rows) == 4
        assert rows[1][0] is None and rows[1][1] == "ORD001"
        assert rows[3][0] is None and rows[3][1] == "ORD002"
        assert all(row[2] is not None and row[3] == "completed" for row in rows)
        assert con.execute('SELECT SUM("Thành tiền__vnd") FROM so_ban_hang').fetchone()[0] == 55000
    finally:
        con.close()


@pytest.mark.parametrize("status_header", ["Trạng thái đơn hàng", "Trang thai don hang", "Order Status", "order_status"])
def test_full_order_status_header_builds_the_promised_canonical_column(tmp_path, status_header):
    business = tmp_path / "shop"
    business.mkdir()
    (business / "don_hang_chi_tiet.csv").write_text(
        f"Mã đơn hàng,Ngày đặt hàng,Tên sản phẩm,Tổng tiền,{status_header}\n"
        "ORD001,2025-05-01,Cà phê,10000,Hoàn thành\n"
        "ORD002,2025-05-01,Cà phê,20000,Huỷ\n"
        "ORD003,2025-05-01,Cà phê,30000,Trả hàng\n"
        "ORD004,2025-05-01,Cà phê,40000,Đang giao\n", encoding="utf-8",
    )
    compiled, con = compile_business(business, keep_connection=True)
    try:
        assert con.execute('SELECT "__order_status" FROM don_hang_chi_tiet').fetchall() == [
            ("completed",), ("cancelled",), ("returned",), ("delivering",),
        ]
        assert con.execute('SELECT SUM("Tổng tiền__vnd") FROM don_hang_chi_tiet '
                           'WHERE "__order_status" IN (\'completed\', \'delivering\')').fetchone()[0] == 50000
        assert "__order_status" in compiled.dossier_markdown
    finally:
        con.close()


def test_catalogue_and_creation_dates_do_not_expand_operational_coverage(tmp_path):
    business = tmp_path / "shop"
    business.mkdir()
    (business / "san_pham.csv").write_text("Tên hàng,Thời gian tạo\nCà phê,2023-03-05\n", encoding="utf-8")
    (business / "don_hang.csv").write_text(
        "Mã đơn hàng,Ngày đặt hàng,Thời gian tạo,Tổng tiền\n"
        "ORD001,2025-02-01,2023-01-01,10000\n"
        "ORD002,2025-03-31,2026-01-01,20000\n", encoding="utf-8",
    )
    compiled, con = compile_business(business, keep_connection=True)
    try:
        assert (compiled.global_min_date, compiled.global_max_date) == ("2025-02-01", "2025-03-31")
        # Metadata remains available for questions about product creation itself.
        assert str(con.execute('SELECT "Thời gian tạo__date" FROM san_pham').fetchone()[0]) == "2023-03-05"
    finally:
        con.close()


def test_order_creation_is_coverage_when_no_separate_event_date_exists(tmp_path):
    business = tmp_path / "shop"
    business.mkdir()
    (business / "don_hang.csv").write_text(
        "Mã đơn hàng,Thời gian tạo,Tổng tiền\nORD001,2025-02-01,10000\n", encoding="utf-8",
    )
    compiled, _ = compile_business(business, keep_connection=False)
    assert (compiled.global_min_date, compiled.global_max_date) == ("2025-02-01", "2025-02-01")


def test_exact_numbers_in_scalars_lists_tables_and_large_integers():
    assert not match_number(1.234, 1.23)
    assert not match_number(1.0000001, 1)
    assert not match_number(2**53 + 1, 2**53)
    assert match_number(1.0, 1)
    for kind, predicted, expected in [
        ("list", [1.234], [1.23]),
        ("table", {"columns": ["x"], "rows": [[1.234]]}, {"columns": ["x"], "rows": [[1.23]]}),
    ]:
        assert score_single_prediction({"type": kind, "answer": predicted}, {"type": kind, "answer": expected}) == (-1, "wrong")


def test_question_filter_and_durable_trace_callback(tmp_path):
    from datamate.agent.orchestrator import DualPathOrchestrator

    class Backend:
        def generate_batch(self, conversations, **kwargs):
            return ["```python\nRESULT={'type':'number','answer':31}\n```"] * len(conversations)

    split = tmp_path / "split"
    business = split / "data" / "shop"
    business.mkdir(parents=True)
    (business / "sales.csv").write_text("Item,Amount\nCoffee,31\n")
    (split / "rulebook.md").write_text("Use the supplied data.")
    (split / "questions.jsonl").write_text("\n".join(json.dumps({
        "id": qid, "business_id": "shop", "question": "Total?", "as_of_date": "2025-05-31",
    }) for qid in ["skip", "keep"]) + "\n")
    progress = tmp_path / "submission.jsonl"
    progress.touch()
    orch = DualPathOrchestrator(Backend(), sandbox_workers=1)
    try:
        traces = orch.run_split(split, tmp_path / "shard.jsonl", cache_db_dir=tmp_path / "cache",
                                filter_question_ids={"keep"},
                                on_trace=lambda trace: _append_submission_record(progress, trace.final_record))
        assert [trace.question_id for trace in traces] == ["keep"]
        assert json.loads(progress.read_text()) == {"id": "keep", "type": "number", "answer": 31}
    finally:
        orch.close()


def test_semantic_views_require_explicit_unit_and_payment_policies():
    from datamate.compiler.semantic_views import _debt_names, unmapped_factor_is_one

    policy = "Đơn vị thiếu quy đổi là đơn vị gốc, hệ số 1."
    assert unmapped_factor_is_one(policy)
    assert not unmapped_factor_is_one(policy.replace("1.", "1.5."))
    assert not unmapped_factor_is_one(policy + "\nNgoại lệ cho hộp mẫu.")

    fields = "**A** là tiền trả lần này. **B** là tổng phải trả."
    ledger = "Ví dụ: mỗi lần trả tiền cho 1 đơn là 1 dòng. "
    assert _debt_names(ledger + fields) == ("A", "B")
    assert _debt_names(ledger.replace("1 dòng", "2 dòng") + fields) is None
    assert _debt_names(fields) is None


def test_periods_follow_active_rows_and_do_not_roll_into_previous_month():
    from datamate.agent.prompts import build_question_prompt

    question = dict(id='demo', as_of_date='2026-04-15', question='Total?')
    prior = """| Tuần | Bắt đầu Chủ nhật. Chốt đến hết hôm qua. Kỳ trước lấy cả tuần |
| Từ đầu năm, tháng này | chốt sổ đến hết hôm qua |
| N ngày gần nhất | kết thúc hôm qua |"""
    current = """| Tuần này | từ thứ Hai đến hết hôm nay |
| Tuần trước | cả tuần liền trước |
| Tháng này | đến hết hôm nay |
| N ngày gần nhất | kể cả hôm nay |"""
    def prompt(rules):
        return build_question_prompt(question, None, rulebook_text=rules).replace(chr(96), '')

    assert 'tuần này: 2026-04-12 .. 2026-04-14' in prompt(prior)
    assert 'tuần trước: 2026-04-05 .. 2026-04-11' in prompt(prior)
    assert 'tháng này: 2026-04-01 .. 2026-04-14' in prompt(prior)
    assert 'từ đầu năm: 2026-01-01 .. 2026-04-14' in prompt(prior)
    assert '7 ngày gần nhất: 2026-04-08 .. 2026-04-14' in prompt(prior)
    assert 'tuần này: 2026-04-13 .. 2026-04-15' in prompt(current)
    assert '7 ngày gần nhất: 2026-04-09 .. 2026-04-15' in prompt(current)
    assert 'tháng này:' not in prompt('No period rules')
    assert 'tháng này:' not in prompt(prior + '\n' + current)
    question['as_of_date'] = '2026-02-01'
    assert 'tháng này: empty' in prompt(prior)
    assert 'tuần này: empty' in prompt(prior)


def test_context_keeps_rulebook_and_followup_when_compacting_large_dossier():
    from datamate.agent.prompts import build_shared_prefix_content

    tokenizer = _CharacterTokenizer()
    schema = ('## Compiled DuckDB Schema & Shadow Columns\n'
              '### billing\n- **Raw Columns**: amount\n- **Sample Row 1**: ' + 'x' * 500 +
              '\n### stock\n- **Raw Columns**: quantity\n')
    system = build_shared_prefix_content('KEEP ALL RULES', schema)
    messages = [dict(role='system', content=system), dict(role='user', content='billing amount?'),
                dict(role='assistant', content='failed query'), dict(role='user', content='Please repair')]
    accepted, _ = prepare_chat_prompts(tokenizer, [messages], input_budget=len(system),
                                       enable_thinking=False, prompt_suffix='suffix')
    text = accepted[0][1]
    assert 'KEEP ALL RULES' in text and '### billing' in text and '### stock' in text
    assert text.endswith('billing amount?\nfailed query\nPlease repairsuffix')
    assert 'Sample Row' not in text and 'Sample Row' in messages[0]['content']
    # Ranking retains the matching table even when another table comes first.
    large = system.replace("### billing", "### other\n- **Raw Columns**: " + "z" * 2000 + "\n### billing")
    large = large.replace("### stock", "### another")
    trimmed, _ = prepare_chat_prompts(tokenizer, [[dict(role='system', content=large), *messages[1:]]],
                                      input_budget=len(system), enable_thinking=False)
    assert "### billing" in trimmed[0][1] and "### other" not in trimmed[0][1]
    accepted, skipped = prepare_chat_prompts(tokenizer, [messages], input_budget=10, enable_thinking=False)
    assert not accepted and 'Context budget exceeded' in skipped[0]


def test_nested_date_and_invalid_cells_do_not_interrupt_following_questions(tmp_path):
    from datamate.agent.single_path import SinglePathOrchestrator

    class Backend:
        def generate_batch(self, conversations, **kwargs):
            return ["```python\nRESULT={'type':'list','answer':" + value + "}\n```"
                    for value in ["[{'date': (AS_OF_DATE,)}]", "[[set()]]", "[[Decimal('2.5')]]"]]

    folder = tmp_path/'data/shop'
    folder.mkdir(parents=True)
    (folder/'sales.csv').write_text('Item,Amount\nExample,1\n')
    (tmp_path/'rulebook.md').write_text('Synthetic')
    (tmp_path/'questions.jsonl').write_text('\n'.join(json.dumps(dict(
        id=q, business_id='shop', question='Example?', as_of_date='2026-04-02')) for q in 'abc'))
    class WithInvalidMetadata(SinglePathOrchestrator):
        def solve_business_questions(self, *args, **kwargs):
            traces = super().solve_business_questions(*args, **kwargs)
            traces[0].retrieval_evidence = {"invalid": set()}
            return traces

    actor = WithInvalidMetadata(Backend(), sandbox_workers=1, enable_self_repair=False)
    try:
        actor.run_split(tmp_path, tmp_path/'submission.jsonl', logs_dir=tmp_path/'logs',
                        cache_db_dir=tmp_path/'db')
    finally:
        actor.close()
    records = list(map(json.loads, (tmp_path/'submission.jsonl').read_text().splitlines()))
    assert records == [dict(id='a', type='list', answer=[{'date':['2026-04-02']}]),
                       dict(id='b', type='abstain'), dict(id='c', type='list', answer=[[2.5]])]
    assert [json.loads((tmp_path/f'logs/{q}.json').read_text())['answer'] for q in 'abc'] == records
    fallback = json.loads((tmp_path/'logs/a.json').read_text())
    assert {'log_error', 'elapsed_ms', 'output', 'code', 'thinking'} <= fallback.keys()

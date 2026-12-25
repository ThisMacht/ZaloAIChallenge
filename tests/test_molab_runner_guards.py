"""Exercise editor ownership checks without browser dependencies or stored credentials."""

import ast
import asyncio
import re
from pathlib import Path
from types import SimpleNamespace

import pytest


def _runner_method(name, extra_globals=None):
    path = Path(__file__).resolve().parents[1] / "tools" / "molab" / "molab_runner.py"
    tree = ast.parse(path.read_text())
    runner = next(node for node in tree.body if isinstance(node, ast.ClassDef) and node.name == "MolabRunner")
    method = next(node for node in runner.body if isinstance(node, ast.AsyncFunctionDef) and node.name == name)
    module = ast.Module(body=[ast.ImportFrom(module="__future__", names=[ast.alias(name="annotations")], level=0), method], type_ignores=[])
    namespace = {"logger": SimpleNamespace(info=lambda *args: None)}
    namespace.update(extra_globals or {})
    exec(compile(ast.fix_missing_locations(module), str(path), "exec"), namespace)
    return namespace[name]


class _Editor:
    def __init__(self):
        self.focused = False
        self.keys = []

    async def wait_for(self, **kwargs):
        pass

    async def evaluate(self, script, source):
        return "view.dispatch({changes:" in script

    async def focus(self):
        self.focused = True

    async def press(self, key):
        self.keys.append(key)


def test_source_reacquired_after_new_trailing_editor_appears():
    trailing, owned = _Editor(), _Editor()

    class Frame:
        def locator(self, selector):
            if selector == ".cm-content":
                return SimpleNamespace(last=trailing)
            return self

        async def evaluate_all(self, script, source):
            return [{"index": 0, "chars": len(source), "match": True}, {"index": 1, "chars": 0, "match": False}]

    class Page:
        async def wait_for_timeout(self, duration):
            pass

    async def marker_editors(frame, marker):
        return [owned]

    runner = SimpleNamespace(_marker_editors=marker_editors)
    frame = Frame()
    asyncio.run(_runner_method("_insert_code")(runner, frame, Page(), "print(42)", last_cell=True))
    asyncio.run(_runner_method("_execute_cell")(runner, frame, last_cell=True, expected_marker="owned-marker"))
    assert owned.focused and owned.keys == ["Control+Enter"]
    assert not trailing.focused and trailing.keys == []


@pytest.mark.parametrize("count", [0, 2])
def test_unacknowledged_or_ambiguous_source_is_never_executed(count):
    trailing = _Editor()

    class Frame:
        def locator(self, selector):
            return SimpleNamespace(last=trailing) if selector == ".cm-content" else self

        async def evaluate_all(self, script, source):
            return [{"index": index, "chars": len(source), "match": True} for index in range(count)]

    class Page:
        async def wait_for_timeout(self, duration):
            pass

    with pytest.raises(RuntimeError, match="refuse to execute stale code"):
        asyncio.run(_runner_method("_insert_code")(None, Frame(), Page(), "print(42)", last_cell=True))
    assert trailing.keys == []


@pytest.mark.parametrize("fail_at", [None, 1])
def test_multiple_uploads_are_sequential_and_keep_the_full_manifest(fail_at):
    datasets = [SimpleNamespace(name=f"part{index}") for index in range(3)]
    config = SimpleNamespace(dataset_files=datasets)
    seen = []

    async def upload_one(frame, page):
        assert len(config.dataset_files) == 1
        seen.append(config.dataset_files[0].name)
        if len(seen) - 1 == fail_at:
            raise RuntimeError("upload interrupted")

    runner = SimpleNamespace(config=config, _upload_datasets=upload_one)
    operation = _runner_method("_upload_datasets")(runner, None, None)
    if fail_at is None:
        asyncio.run(operation)
        assert seen == ["part0", "part1", "part2"]
    else:
        with pytest.raises(RuntimeError, match="upload interrupted"):
            asyncio.run(operation)
        assert seen == ["part0", "part1"]
    assert config.dataset_files is datasets


def test_owned_reconnect_reports_existing_cuda_proof_without_submitting_a_probe():
    marker = "__MOLAB_EXECUTION_OK__:owned"
    snapshot = SimpleNamespace(console="__MOLAB_GPU_PREFLIGHT_OK__\n" + marker,
        output="", error="", running_count=0, stale_count=0, elapsed="12s")
    config = SimpleNamespace(expected_execution_source_sha256="saved-hash", reconnects_run_id="original",
        verify_gpu=False, capture_screenshot=False)

    async def get_snapshot(*args, **kwargs):
        return snapshot

    async def source_hash(*args):
        return "saved-hash"

    async def emit(*args, **kwargs):
        pass

    runner = SimpleNamespace(config=config, injected_source_sha256=None,
        _snapshot=get_snapshot, _read_owned_source_sha256=source_hash, _emit=emit)
    method = _runner_method("_extract_results", {
        "re": re, "GPU_PREFLIGHT_MARKER": "__MOLAB_GPU_PREFLIGHT_OK__",
        "EXECUTION_MARKER": "__MOLAB_EXECUTION_OK__", "ExecutionResult": lambda **kwargs: kwargs,
        "_extract_artifacts": lambda text: (text, [], []),
        "_has_exact_execution_marker": lambda text, expected: expected in text,
    })
    wait = SimpleNamespace(terminal_snapshot=None, timed_out=False, execution_started=False)
    result = asyncio.run(method(runner, None, None, "session", "GPU", wait, 60,
                                expect_execution_marker=True, expected_marker=marker))
    assert result["success"] and result["execution_verified"] and result["gpu_verified"]
    config.expected_execution_source_sha256 = "different-hash"
    with pytest.raises(RuntimeError, match="saved submission"):
        asyncio.run(method(runner, None, None, "session", "GPU", wait, 60,
                           expect_execution_marker=True, expected_marker=marker))

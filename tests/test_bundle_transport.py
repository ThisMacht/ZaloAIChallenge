"""Verify byte-exact reconstruction and refuse corrupt uploads or stale base archives."""

import hashlib
import ast
import io
import json
from pathlib import Path
import tarfile

import pytest

from scripts.stage_molab_delta import stage_bundle_transport


def _bundle(path, files):
    manifest = {name: {"bytes": len(raw), "sha256": hashlib.sha256(raw).hexdigest()}
                for name, raw in files.items()}
    with tarfile.open(path, "w") as archive:
        for name, raw in [*files.items(), ("BUNDLE_MANIFEST.json", json.dumps({"files": manifest}).encode())]:
            member = tarfile.TarInfo(name)
            member.size = len(raw)
            archive.addfile(member, io.BytesIO(raw))
    return {"bundle": {"sha256": hashlib.sha256(path.read_bytes()).hexdigest()},
            "manifest": {"files": manifest}}


@pytest.mark.parametrize("reuse_base", [False, True])
@pytest.mark.parametrize("benchmark_only", [False, True])
def test_transport_reconstructs_exact_current_bundle_and_runs_only_its_source(tmp_path, monkeypatch, reuse_base, benchmark_only):
    base = tmp_path / "molab_pack_v2.tar"
    inventory = _bundle(base, {"shared": b"same data", "removed": b"removed data"})
    inventory_path = tmp_path / "base.json"
    inventory_path.write_text(json.dumps(inventory))
    current = tmp_path / "current.tar"
    _bundle(current, {"shared": b"same data", "new": b"new data",
                      "scripts/molab_full_pipeline.py": b"from pathlib import Path\nPath('executed').write_text('current')\n"})
    stacks = ["qwen3_14b_nothink"] if benchmark_only else None
    meta = stage_bundle_transport(current, base_inventory=inventory_path if reuse_base else None,
                                  part_bytes=64, benchmark_only=benchmark_only, stacks=stacks)
    module = ast.parse(Path(meta["launcher"]).read_text())
    assert len(module.body) == 2
    assert isinstance(module.body[0], ast.FunctionDef) and module.body[0].name.startswith("_")
    assert isinstance(module.body[1], ast.Expr)
    assert meta["changed_files"] == (2 if reuse_base else 3)
    assert all(part["name"].endswith(".txt") and part["bytes"] <= 64 for part in meta["upload_parts"])
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("DATAMATE_UPLOAD_DIR", str(tmp_path / "remote"))
    monkeypatch.setenv("DATAMATE_BENCHMARK_ONLY", "before")
    monkeypatch.setenv("DATAMATE_BENCHMARK_STACKS", "before")
    exec(Path(meta["launcher"]).read_text(), {})
    import os
    assert Path(os.environ["DATAMATE_PACK_PATH"]).read_bytes() == current.read_bytes()
    assert (tmp_path / "executed").read_text() == "current"
    assert os.environ["DATAMATE_BENCHMARK_ONLY"] == ("1" if benchmark_only else "0")
    assert os.environ["DATAMATE_BENCHMARK_STACKS"] == ("qwen3_14b_nothink" if benchmark_only else "")

    # Even a cached output must not cause corrupt transport inputs to be accepted.
    first_part = Path(meta["upload_parts"][0]["path"])
    first_part.write_text("corrupt upload")
    with pytest.raises(ValueError, match="Transport part checksum"):
        exec(Path(meta["launcher"]).read_text(), {})


def test_delta_refuses_changed_base_before_executing(tmp_path, monkeypatch):
    base = tmp_path / "molab_pack_v2.tar"
    inventory = _bundle(base, {"shared": b"same data"})
    inventory_path = tmp_path / "base.json"
    inventory_path.write_text(json.dumps(inventory))
    current = tmp_path / "current.tar"
    _bundle(current, {"shared": b"same data", "scripts/molab_full_pipeline.py": b"raise AssertionError('must not execute')"})
    meta = stage_bundle_transport(current, base_inventory=inventory_path)
    base.write_bytes(b"different old bundle")
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("DATAMATE_UPLOAD_DIR", str(tmp_path / "remote"))
    with pytest.raises(ValueError, match="base archive changed"):
        exec(Path(meta["launcher"]).read_text(), {})


@pytest.mark.parametrize("runner_path", ["/shared/molab-runner/molab_runner.py", "/repo/tools/molab/molab_runner.py"])
def test_queue_recognizes_both_shared_and_project_runners(monkeypatch, runner_path):
    from types import SimpleNamespace
    import scripts.launch_when_profile_free as launcher

    monkeypatch.setattr(launcher.subprocess, "run", lambda *a, **k: SimpleNamespace(stdout=f"12345 python {runner_path} --stream"))
    assert launcher._other_molab_runner_active()

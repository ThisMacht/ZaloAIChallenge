"""A verified source archive must not reuse stale timestamp-based Python bytecode."""

import hashlib
import io
import json
import os
import py_compile
import subprocess
import sys
import tarfile

import pytest

from scripts.molab_full_pipeline import _stage_bundle_archive


def _bundle(path, files):
    entries = {name: {"bytes": len(raw), "sha256": hashlib.sha256(raw).hexdigest()}
               for name, raw in files.items()}
    with tarfile.open(path, "w") as archive:
        for name, raw in [*files.items(), ("BUNDLE_MANIFEST.json", json.dumps({"files": entries}).encode())]:
            member = tarfile.TarInfo(name)
            member.size = len(raw)
            archive.addfile(member, io.BytesIO(raw))
    return hashlib.sha256(path.read_bytes()).hexdigest()


def test_staging_replaces_same_size_bytecode_and_preserves_generated_artifacts(tmp_path):
    workspace = tmp_path / "workspace"
    source = workspace / "src" / "example.py"
    source.parent.mkdir(parents=True)
    source.write_text("VALUE=1\n")
    os.utime(source, (0, 0))
    py_compile.compile(str(source), doraise=True)
    (source.parent / "obsolete.py").write_text("OBSOLETE=True\n")
    artifact = workspace / "outputs" / "keep.json"
    artifact.parent.mkdir()
    artifact.write_text("verified generated data")
    pack = tmp_path / "current.tar"
    checksum = _bundle(pack, {"src/example.py": b"VALUE=2\n"})
    _stage_bundle_archive(pack, workspace, checksum)
    result = subprocess.run([sys.executable, "-c", "import example; print(example.VALUE)"],
                            env={**os.environ, "PYTHONPATH": str(source.parent)}, capture_output=True,
                            text=True, check=True)
    assert result.stdout.strip() == "2"
    assert not (source.parent / "obsolete.py").exists()
    assert artifact.read_text() == "verified generated data"


def test_bad_bundle_checksum_does_not_remove_the_previous_workspace(tmp_path):
    workspace = tmp_path / "workspace"
    source = workspace / "src" / "keep.py"
    source.parent.mkdir(parents=True)
    source.write_text("KEEP=True\n")
    pack = tmp_path / "current.tar"
    _bundle(pack, {"src/keep.py": b"KEEP=False\n"})
    with pytest.raises(ValueError, match="checksum differs"):
        _stage_bundle_archive(pack, workspace, "wrong checksum")
    assert source.read_text() == "KEEP=True\n"

"""Identify the inference code that produced a benchmark or calibration artifact."""

from __future__ import annotations

import hashlib
from pathlib import Path


def inference_source_fingerprint(package_dir: str | Path | None = None) -> str:
    root = Path(package_dir) if package_dir is not None else Path(__file__).resolve().parent
    files = sorted(path for path in root.rglob("*.py") if (
        path.relative_to(root).parts[0] in {"agent", "compiler", "rt", "calibration"}
        or path.relative_to(root).as_posix() in {"eval_pa.py", "splits.py", "provenance.py", "cli.py", "deployment.py"}
    ))
    if not files:
        raise ValueError(f"Inference source files are unavailable in {root}")
    digest = hashlib.sha256()
    for path in files:
        digest.update(path.relative_to(root).as_posix().encode() + b"\0")
        digest.update(hashlib.sha256(path.read_bytes()).digest())
    return digest.hexdigest()


def require_current_inference_source(provenance: dict) -> None:
    if provenance.get("inference_source_sha256") != inference_source_fingerprint():
        raise ValueError("Artifact uses different or unrecorded inference code; rerun with the current compiler and agent")

"""A failed or malformed remote result must never replace local deliverables."""

import base64
import gzip
import hashlib
import json

import pytest

from datamate.provenance import inference_source_fingerprint
from datamate.splits import get_experiment_split
from datamate.calibration.abstention import PAAbstentionCalibrator
import scripts.unpack_molab_pipeline_results as unpacker


def _manifest(tmp_path, record):
    raw = (json.dumps(record) + "\n").encode()
    value = {
        "evaluation_protocol": get_experiment_split().protocol,
        "inference_source_sha256": inference_source_fingerprint(),
        "primary_model": "primary", "secondary_model": None,
        "public_test_submission_gz_b64": base64.b64encode(gzip.compress(raw)).decode(),
        "public_test_submission_sha256": hashlib.sha256(raw).hexdigest(),
        "calibrator_dict": PAAbstentionCalibrator(provenance={"primary_model": "primary", "secondary_model": None,
            "adapter_sha256": "trained-adapter", "source": "fresh_final_adapter_reserved_calibration",
            "inference_source_sha256": inference_source_fingerprint()}).to_dict(),
    }
    manifest = {"success": True, "execution_verified": True, "gpu_verified": True,
                "artifacts": [{"name": "pipeline_results", "value": value}]}
    path = tmp_path / "run.json"
    path.write_text(json.dumps(manifest))
    return path


def _workspace(tmp_path, monkeypatch):
    monkeypatch.setattr(unpacker, "REPO_ROOT", tmp_path)
    questions = tmp_path / "dataset" / "public_test" / "questions.jsonl"
    questions.parent.mkdir(parents=True)
    questions.write_text('{"id":"q1"}\n')
    output = tmp_path / "outputs" / "public_test_submission.jsonl"
    output.parent.mkdir()
    output.write_text("previous validated result")
    return output


def test_verified_pipeline_artifact_import(tmp_path, monkeypatch):
    output = _workspace(tmp_path, monkeypatch)
    path = _manifest(tmp_path, {"id": "q1", "type": "number", "answer": 42})
    result = unpacker.unpack_and_verify(path)
    assert result["total_questions"] == 1
    assert json.loads(output.read_text())["answer"] == 42
    assert (output.parent / "calibrator.json").exists()
    assert (output.parent / "pipeline_results.json").exists()


@pytest.mark.parametrize("record", [
    {"id": "q1", "type": "number", "answer": True},
    {"id": "q1", "type": "date", "answer": "2026-13-01"},
    {"id": "q1", "type": "table", "answer": {"columns": ["a"], "rows": [[1, 2]]}},
    {"id": "q1", "type": "unknown", "answer": 42},
    {"id": "wrong-id", "type": "number", "answer": 42},
])
def test_invalid_artifact_preserves_existing_deliverable(tmp_path, monkeypatch, record):
    output = _workspace(tmp_path, monkeypatch)
    path = _manifest(tmp_path, record)
    with pytest.raises(ValueError):
        unpacker.unpack_and_verify(path)
    assert output.read_text() == "previous validated result"
    assert not (output.parent / "calibrator.json").exists()


@pytest.mark.parametrize("flag", ["success", "execution_verified", "gpu_verified"])
def test_unverified_run_is_rejected(tmp_path, monkeypatch, flag):
    output = _workspace(tmp_path, monkeypatch)
    path = _manifest(tmp_path, {"id": "q1", "type": "abstain"})
    data = json.loads(path.read_text())
    data[flag] = False
    path.write_text(json.dumps(data))
    with pytest.raises(ValueError, match="completion must be verified"):
        unpacker.unpack_and_verify(path)
    assert output.read_text() == "previous validated result"


@pytest.mark.parametrize("fault", ["checksum", "calibration"])
def test_corrupt_artifact_preserves_existing_deliverable(tmp_path, monkeypatch, fault):
    output = _workspace(tmp_path, monkeypatch)
    path = _manifest(tmp_path, {"id": "q1", "type": "abstain"})
    data = json.loads(path.read_text())
    value = data["artifacts"][0]["value"]
    if fault == "checksum":
        value["public_test_submission_sha256"] = "wrong checksum"
    else:
        value["calibrator_dict"]["weights"] = [0.0]
    path.write_text(json.dumps(data))
    with pytest.raises(ValueError):
        unpacker.unpack_and_verify(path)
    assert output.read_text() == "previous validated result"

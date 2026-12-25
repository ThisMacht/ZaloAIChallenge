"""Keep the deployment stack consistent with the adapter that produced calibration."""

import json
from pathlib import Path
import sys
import struct
from types import SimpleNamespace

import pytest

from datamate.provenance import inference_source_fingerprint
from datamate.calibration.abstention import PAAbstentionCalibrator, adapter_fingerprint
from datamate.cli import build_arg_parser
from scripts.stage_docker_models import stage_docker_models


def _weights(path, count):
    header = json.dumps({"weight": {"dtype": "F32", "shape": [count], "data_offsets": [0, count * 4]}}).encode()
    path.write_bytes(struct.pack("<Q", len(header)) + header + b"\0" * 16)


def _artifacts(tmp_path):
    adapter = tmp_path / "trained"
    adapter.mkdir()
    (adapter / "adapter_config.json").write_text(json.dumps({"base_model_name_or_path": "winning-primary"}))
    _weights(adapter / "adapter_model.safetensors", 4)
    calibrator = PAAbstentionCalibrator(provenance={
        "source": "fresh_final_adapter_reserved_calibration",
        "inference_source_sha256": inference_source_fingerprint(),
        "adapter_sha256": adapter_fingerprint(adapter),
        "primary_model": "winning-primary", "secondary_model": "winning-secondary",
    })
    calibrator.save_json(adapter / "calibrator.json")
    return adapter, calibrator


def test_staging_derives_both_models_and_offline_cli_defaults(tmp_path, monkeypatch):
    adapter, _ = _artifacts(tmp_path)
    downloads = []

    def download(repo_id, local_dir, **kwargs):
        downloads.append(repo_id)
        Path(local_dir).mkdir(parents=True)
        (Path(local_dir) / "config.json").write_text("{}")
        _weights(Path(local_dir) / "model.safetensors", 100)

    monkeypatch.setitem(sys.modules, "huggingface_hub", SimpleNamespace(snapshot_download=download))
    out = tmp_path / "docker_models"
    result = stage_docker_models(lora_repo_or_dir=str(adapter), calibrator_path=tmp_path / "not-local.json", out_dir=out)
    assert downloads == ["winning-primary", "winning-secondary"]
    assert result["calibrator_staged"]
    monkeypatch.setenv("DATAMATE_DEPLOYMENT_JSON", str(out / "deployment.json"))
    for name in ("PRIMARY_MODEL", "AUDITOR_MODEL", "LORA_DIR", "CALIBRATOR_JSON"):
        monkeypatch.delenv("DATAMATE_" + name, raising=False)
    args = build_arg_parser().parse_args(["predict"])
    assert args.primary_model == str(out / "primary")
    assert args.auditor_model == str(out / "auditor")
    assert args.lora_dir == str(out / "lora")
    assert args.disable_thinking and args.max_gen_tokens == 640
    assert args.no_data_parallel and args.max_model_len == 32768
    assert json.loads((out / "deployment.json").read_text())["inference_parameter_count"] == 204
    override = build_arg_parser().parse_args(["predict", "--data-parallel", "--enable-thinking", "--max-gen-tokens", "128"])
    assert not override.no_data_parallel and not override.disable_thinking
    assert override.max_gen_tokens == 128


@pytest.mark.parametrize("mismatch", ["primary", "secondary", "weights", "base-config", "missing-calibrator"])
def test_staging_refuses_mismatches_before_downloading_base_weights(tmp_path, monkeypatch, mismatch):
    adapter, _ = _artifacts(tmp_path)
    if mismatch == "weights":
        (adapter / "adapter_model.safetensors").write_bytes(b"different weights")
    if mismatch == "base-config":
        (adapter / "adapter_config.json").write_text('{"base_model_name_or_path":"different"}')
    if mismatch == "missing-calibrator":
        (adapter / "calibrator.json").unlink()
    downloads = []
    monkeypatch.setitem(sys.modules, "huggingface_hub", SimpleNamespace(snapshot_download=lambda **kwargs: downloads.append(kwargs)))
    out = tmp_path / "docker_models"
    out.mkdir()
    (out / "deployment.json").write_text("stale successful staging")
    with pytest.raises(ValueError):
        stage_docker_models(primary_model="different" if mismatch == "primary" else None,
                            auditor_model="different" if mismatch == "secondary" else None,
                            lora_repo_or_dir=str(adapter), calibrator_path=tmp_path / "absent.json", out_dir=out)
    assert downloads == []
    assert not (out / "deployment.json").exists()


def test_oversized_stack_never_gets_a_deployment_manifest(tmp_path, monkeypatch):
    adapter, _ = _artifacts(tmp_path)

    def download(repo_id, local_dir, **kwargs):
        destination = Path(local_dir)
        destination.mkdir(parents=True)
        (destination / "config.json").write_text("{}")
        _weights(destination / "model.safetensors", 8_000_000_000)

    monkeypatch.setitem(sys.modules, "huggingface_hub", SimpleNamespace(snapshot_download=download))
    out = tmp_path / "docker_models"
    with pytest.raises(ValueError, match="exceeds the 15B"):
        stage_docker_models(lora_repo_or_dir=str(adapter), calibrator_path=tmp_path / "absent.json", out_dir=out)
    assert not (out / "deployment.json").exists()

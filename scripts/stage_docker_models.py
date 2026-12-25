"""Stage a calibrated manifest, or the legacy adapter stack, into `./docker_models/`.

Prepares the exact directory tree baked into `/opt/models/` by `Dockerfile` for `--network none` offline execution.
"""

from __future__ import annotations

import argparse
import json
import math
import os
from pathlib import Path
import shutil
import struct

REPO_ROOT = Path(__file__).resolve().parents[1]


def _parameter_count(directory: Path) -> int:
    """Read tensor shapes without materializing model weights in RAM."""
    files = sorted(directory.glob("*.safetensors"))
    if not files or not (directory / "config.json").is_file() and not (directory / "adapter_config.json").is_file():
        raise ValueError(f"Model configuration or safetensors weights missing in {directory}")
    total = 0
    for path in files:
        with path.open("rb") as stream:
            prefix = stream.read(8)
            if len(prefix) != 8:
                raise ValueError(f"Invalid safetensors header in {path}")
            size = struct.unpack("<Q", prefix)[0]
            if size > 100_000_000:
                raise ValueError(f"Invalid safetensors header size in {path}")
            header = json.loads(stream.read(size))
        for name, tensor in header.items():
            if name != "__metadata__":
                shape = tensor["shape"]
                if not all(isinstance(dimension, int) and dimension >= 0 for dimension in shape):
                    raise ValueError(f"Invalid tensor shape in {path}: {name}")
                total += math.prod(shape)
    return total


def stage_docker_models(
    primary_model: str | None = None,
    lora_repo_or_dir: str | None = None,
    auditor_model: str | None = None,
    calibrator_path: str | Path = REPO_ROOT / "outputs" / "calibrator.json",
    out_dir: str | Path = REPO_ROOT / "docker_models",
    final_manifest_path: str | Path | None = None,
) -> dict[str, object]:
    if final_manifest_path is not None:
        return stage_final_manifest(Path(final_manifest_path),Path(out_dir))
    from huggingface_hub import snapshot_download
    from datamate.calibration.abstention import PAAbstentionCalibrator, adapter_fingerprint
    from datamate.provenance import require_current_inference_source

    target = Path(out_dir)
    target.mkdir(parents=True, exist_ok=True)
    (target / "deployment.json").unlink(missing_ok=True)
    tok = os.environ.get("HF_TOKEN") or None

    # Validate the small trained artifacts before downloading large base weights.
    lora_dst = target / "lora"
    if not lora_repo_or_dir:
        raise ValueError("A trained adapter is required for calibrated deployment")
    cand = Path(lora_repo_or_dir)
    if cand.exists():
        if cand.resolve() != lora_dst.resolve():
            if lora_dst.exists():
                shutil.rmtree(lora_dst)
            shutil.copytree(cand, lora_dst)
    else:
        snapshot_download(repo_id=lora_repo_or_dir, local_dir=str(lora_dst), token=tok)

    cal_src = Path(calibrator_path)
    if not cal_src.is_file():
        cal_src = lora_dst / "calibrator.json"
    if not cal_src.is_file():
        raise ValueError("Final-adapter calibration is required for deployment")
    calibrator = PAAbstentionCalibrator.load_json(cal_src)
    provenance = calibrator.provenance
    if provenance.get("source") != "fresh_final_adapter_reserved_calibration":
        raise ValueError("Calibration lacks final-adapter provenance")
    require_current_inference_source(provenance)
    if provenance.get("adapter_sha256") != adapter_fingerprint(lora_dst):
        raise ValueError("Calibration belongs to a different adapter")
    expected_primary = provenance.get("primary_model")
    if not expected_primary or (primary_model and primary_model != expected_primary):
        raise ValueError("Primary model differs from the calibrated stack")
    primary_model = expected_primary
    expected_auditor = provenance.get("secondary_model") or None
    if auditor_model and auditor_model != expected_auditor:
        raise ValueError("Secondary model differs from the calibrated stack")
    auditor_model = expected_auditor
    adapter_config = json.loads((lora_dst / "adapter_config.json").read_text())
    if adapter_config.get("base_model_name_or_path") != primary_model:
        raise ValueError("Adapter was trained against a different primary model")

    primary_dst = target / "primary"
    snapshot_download(repo_id=primary_model, local_dir=str(primary_dst), token=tok)
    auditor_dst = None
    if auditor_model:
        auditor_dst = target / "auditor"
        snapshot_download(repo_id=auditor_model, local_dir=str(auditor_dst), token=tok)
    parameters = sum(_parameter_count(directory) for directory in [primary_dst, lora_dst, *([auditor_dst] if auditor_dst else [])])
    if parameters > 15_000_000_000:
        raise ValueError(f"Selected stack exceeds the 15B inference parameter cap: {parameters}")
    if cal_src.resolve() != (target / "calibrator.json").resolve():
        shutil.copy2(cal_src, target / "calibrator.json")
    deployment = {
        "primary_model": "primary", "auditor_model": "auditor" if auditor_model else "",
        "lora_dir": "lora", "calibrator_json": "calibrator.json",
        "primary_model_id": primary_model, "secondary_model_id": auditor_model,
        "adapter_sha256": provenance["adapter_sha256"],
        "inference_parameter_count": parameters,
        "disable_thinking": True, "max_gen_tokens": 640, "max_model_len": 32768,
        # Replicating a BF16 14B stack leaves little KV-cache space on each 32 GiB GPU.
        "no_data_parallel": True,
    }
    manifest_path = target / "deployment.json"
    manifest_path.write_text(json.dumps(deployment, indent=2), encoding="utf-8")

    return {
        "docker_models_dir": str(target),
        "primary": str(primary_dst),
        "auditor": str(auditor_dst) if auditor_dst else None,
        "lora": str(lora_dst) if lora_repo_or_dir else None,
        "calibrator_staged": True,
        "deployment_manifest": str(manifest_path),
    }


def stage_final_manifest(path: Path,target: Path) -> dict:
    """Stage the reviewed base-model stack without requiring an unrelated adapter."""
    from datamate.deployment import asset_path,load_manifest,sha
    from datamate.calibration.single_path import SinglePathCalibrator
    manifest=load_manifest(path,verify_assets=True)
    source=path.parent
    model=asset_path(source,manifest['model']['path'])
    parameters=_parameter_count(model)
    calibrator=SinglePathCalibrator.load(asset_path(source,manifest['calibration']['path']))
    if parameters!=manifest['model']['parameters'] or parameters+len(calibrator.weights)>15_000_000_000:
        raise ValueError('Final stack parameter count differs or exceeds 15B')
    files={str(Path(manifest['model']['path'])/n):digest for n,digest in manifest['model']['files'].items()}
    for key in ['example_bank','calibration']:
        if manifest[key]:files[manifest[key]['path']]=manifest[key]['sha256']
    target.mkdir(parents=True,exist_ok=True)
    destination=target/'deployment.json'
    if destination.exists() and json.loads(destination.read_text())!=manifest:
        raise FileExistsError('Preserve the prior deployment; use a fresh staging directory')
    for name,digest in files.items():
        src=asset_path(source,name);dst=asset_path(target,name)
        if dst.exists():
            if sha(dst)!=digest:raise FileExistsError('Preserve the prior model asset: '+name)
            continue
        dst.parent.mkdir(parents=True,exist_ok=True)
        if src.suffix=='.safetensors':
            try:os.link(src,dst)
            except OSError:shutil.copy2(src,dst)
        else:
            shutil.copy2(src,dst)
    temporary=target/'deployment.partial';temporary.write_text(json.dumps(manifest,indent=2)+'\n');temporary.replace(destination)
    load_manifest(destination,verify_assets=True)
    return dict(docker_models_dir=str(target),deployment_manifest=str(destination),
                inference_parameter_count=parameters+len(calibrator.weights),calibrator_staged=True,
                adapter_required=False,network_downloads=0)


def main() -> None:
    p = argparse.ArgumentParser(description="Stage offline weights into ./docker_models/ for Dockerfile build")
    p.add_argument("--primary-model", default=None, help="Defaults to the calibrated winning stack")
    p.add_argument("--auditor-model", default=None)
    p.add_argument("--lora")
    p.add_argument("--calibrator", default=str(REPO_ROOT / "outputs" / "calibrator.json"))
    p.add_argument("--out-dir", default=str(REPO_ROOT / "docker_models"))
    p.add_argument('--manifest',type=Path,help='Frozen final single-path manifest with fresh calibration')
    args = p.parse_args()
    print(
        json.dumps(
            stage_docker_models(
                primary_model=args.primary_model,
                lora_repo_or_dir=args.lora,
                auditor_model=args.auditor_model,
                calibrator_path=args.calibrator,
                out_dir=args.out_dir,
                final_manifest_path=args.manifest,
            ),
            indent=2,
        )
    )


if __name__ == "__main__":
    main()

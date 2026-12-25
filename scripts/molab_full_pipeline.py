"""Unified End-to-End Molab Blackwell Pipeline (Phase 2.2 LOIO Benchmark -> Phase 3.2 SFT+GRPO -> Phase 4/5 Public Test)."""


def _stage_bundle_archive(pack_path, work_dir, expected_sha=None):
    import hashlib
    import json
    from pathlib import Path
    import shutil
    import tarfile

    pack_path, work_dir = Path(pack_path), Path(work_dir)
    pack_sha = hashlib.sha256(pack_path.read_bytes()).hexdigest()
    if expected_sha and pack_sha != expected_sha:
        raise ValueError("Uploaded bundle checksum differs from the requested source bundle")
    with tarfile.open(pack_path, "r:*") as archive:
        members = archive.getmembers()
        if any(not member.isfile() or Path(member.name).is_absolute()
               or ".." in Path(member.name).parts for member in members):
            raise ValueError("Bundle must contain only regular files within its workspace")
        manifest = json.loads(archive.extractfile("BUNDLE_MANIFEST.json").read())
        names = [member.name for member in members]
        if len(names) != len(set(names)) or set(names) != set(manifest["files"]) | {"BUNDLE_MANIFEST.json"}:
            raise ValueError("Bundle manifest does not cover exactly its members")
        managed = [work_dir / name for name in ("src", "scripts", "dataset", "rules")]
        if any(pack_path.resolve().is_relative_to(path.resolve()) for path in managed):
            raise ValueError("The uploaded bundle must live outside managed extraction directories")
        # Tar members have deterministic mtime=0. Removing old code also removes
        # timestamp-based .pyc caches that can otherwise execute stale same-size code.
        work_dir.mkdir(parents=True, exist_ok=True)
        for directory in managed:
            if directory.is_symlink():
                directory.unlink()
            elif directory.exists():
                shutil.rmtree(directory)
        extract_kwargs = {"filter": "data"} if hasattr(tarfile, "data_filter") else {}
        archive.extractall(work_dir, **extract_kwargs)
    for relative_path, expected in manifest["files"].items():
        raw = (work_dir / relative_path).read_bytes()
        if len(raw) != expected["bytes"] or hashlib.sha256(raw).hexdigest() != expected["sha256"]:
            raise ValueError(f"Bundle file changed after staging: {relative_path}")
    (work_dir / ".unpacked_sha256").write_text(pack_sha, encoding="utf-8")
    return pack_sha


def _run_datamate_end_to_end() -> None:
    import os
    import hashlib
    import json
    from pathlib import Path
    import shutil
    import subprocess
    import sys
    import tarfile

    import dotenv
    import torch

    dotenv.load_dotenv(".env", override=False)

    dev_name = torch.cuda.get_device_name(0)
    cc = list(torch.cuda.get_device_capability(0))
    vram_gb = round(torch.cuda.get_device_properties(0).total_memory / (1024**3), 2)
    free_gb = round(torch.cuda.mem_get_info(0)[0] / (1024**3), 2)
    print(
        f"[gpu] {dev_name} | capability={cc} | vram_gb={vram_gb} (free={free_gb}) | torch={torch.__version__} | hf_token={bool(os.environ.get('HF_TOKEN'))}",
        flush=True,
    )

    shutil.rmtree("/tmp/dm_site_packages", ignore_errors=True)
    site_dir = Path("/tmp/dm_pkgs_notorch")
    if not (site_dir / ".installed_v2_ok").exists():
        shutil.rmtree(site_dir, ignore_errors=True)
        site_dir.mkdir(parents=True, exist_ok=True)
        uv_bin = shutil.which("uv")
        base_pkgs = [
            "transformers>=4.51.3",
            "duckdb>=1.2.0",
            "python-calamine>=0.3.1",
            "openpyxl>=3.1.5",
            "psutil",
            "python-dotenv>=1.0.1",
        ]
        nodeps_pkgs = ["accelerate>=1.3.0", "peft>=0.14.0"]
        if uv_bin:
            subprocess.run([uv_bin, "pip", "install", "--python", sys.executable, "--target", str(site_dir), "-q", *base_pkgs], check=True)
            subprocess.run([uv_bin, "pip", "install", "--python", sys.executable, "--target", str(site_dir), "--no-deps", "-q", *nodeps_pkgs], check=True)
        else:
            subprocess.run([sys.executable, "-m", "pip", "install", "--target", str(site_dir), "-q", *base_pkgs], check=True)
            subprocess.run([sys.executable, "-m", "pip", "install", "--target", str(site_dir), "--no-deps", "-q", *nodeps_pkgs], check=True)
        assert not (site_dir / "torch").exists(), "torch must never be shadowed in /tmp/dm_pkgs_notorch"
        (site_dir / ".installed_ok").write_text("ok", encoding="utf-8")
        (site_dir / ".installed_v2_ok").write_text("ok", encoding="utf-8")

    work_dir = Path("/tmp/datamate_ws_v2")
    requested_pack = os.environ.get("DATAMATE_PACK_PATH")
    candidates = [Path(requested_pack)] if requested_pack else [Path("molab_pack_v2.tar"), *Path(".").glob("**/molab_pack_v2.tar")]
    pack_candidates = [p for p in candidates if p.is_file()]
    if not pack_candidates:
        raise FileNotFoundError("Upload the current molab_pack_v2.tar before launching the pipeline")
    pack_path = pack_candidates[0]
    expected_sha = os.environ.get("DATAMATE_PACK_SHA256")
    pack_sha = _stage_bundle_archive(pack_path, work_dir, expected_sha)
    os.environ["DATAMATE_PACK_PATH"] = str(pack_path.resolve())
    print(f"[preflight] Unpacked {pack_path} ({pack_path.stat().st_size:,} bytes)", flush=True)
    src_path = str((work_dir / "src").resolve())
    env = os.environ.copy()
    env["PYTHONPATH"] = f"{site_dir}:{src_path}:{env.get('PYTHONPATH', '')}".rstrip(":")
    env["TOKENIZERS_PARALLELISM"] = "false"
    env["DATAMATE_PROGRESS"] = "1"

    subprocess.run(
        [
            sys.executable,
            "-c",
            "import torch, torchvision, transformers, peft, accelerate, duckdb, python_calamine, openpyxl; "
            "from transformers import AutoModelForCausalLM, Qwen3ForCausalLM, Qwen2ForCausalLM; "
            "print('[preflight] imports_verified:', torch.__version__, transformers.__version__, peft.__version__)",
        ],
        env=env,
        check=True,
    )

    # Exercise the actual architecture, LoRA gradients, and BF16 CUDA attention
    # before downloading checkpoints or committing to a long training job.
    smoke = """
import gc, json, torch
from peft import LoraConfig, get_peft_model
from transformers import Qwen3Config, Qwen3ForCausalLM
torch.manual_seed(42)
config = Qwen3Config(vocab_size=128, hidden_size=64, intermediate_size=128,
                    num_hidden_layers=2, num_attention_heads=4, num_key_value_heads=2,
                    head_dim=16, max_position_embeddings=1024)
config._attn_implementation = 'sdpa'
model = Qwen3ForCausalLM(config).to(device='cuda', dtype=torch.bfloat16)
model = get_peft_model(model, LoraConfig(r=4, lora_alpha=8, task_type='CAUSAL_LM', target_modules=['q_proj','v_proj']))
tokens = torch.randint(0, 128, (1, 128), device='cuda')
labels = tokens.clone(); labels[:, :64] = -100
loss = model(input_ids=tokens, labels=labels).loss
loss.backward()
gradient_sum = sum(float(parameter.grad.abs().sum()) for parameter in model.parameters() if parameter.grad is not None)
assert torch.isfinite(loss) and gradient_sum > 0
torch.cuda.synchronize()
print('[preflight] Qwen3 BF16 SDPA LoRA forward/backward:', json.dumps({'loss':float(loss.detach()), 'gradient_sum':gradient_sum}), flush=True)
del model; gc.collect(); torch.cuda.empty_cache()
"""
    subprocess.run([sys.executable, "-c", smoke], env=env, check=True)

    Path("loio_benchmark_results.json").unlink(missing_ok=True)
    print("\n================ STAGE A: DEVELOPMENT-ONLY STACK BENCHMARK ================", flush=True)
    subprocess.run([sys.executable, str(work_dir / "scripts" / "molab_loio_benchmark.py")], env=env, check=True)

    if os.environ.get("DATAMATE_BENCHMARK_ONLY") == "1":
        print("[pipeline] Benchmark-only verification completed", flush=True)
        return

    print("\n================ STAGE B: PHASE 3.2 SFT + GRPO + FOLD 4 + PUBLIC TEST ================", flush=True)
    subprocess.run([sys.executable, str(work_dir / "scripts" / "molab_train_sft_grpo.py")], env=env, check=True)


if __name__ == "__main__":
    _run_datamate_end_to_end()

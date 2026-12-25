"""Wait politely for any active `molab_runner.py` process to finish, then launch DataMate's unified Molab pipeline."""

from __future__ import annotations

import argparse
import os
import hashlib
import json
from pathlib import Path
import shutil
import shlex
import subprocess
import sys
import time

REPO_ROOT = Path(__file__).resolve().parents[1]
RUNNER_BIN = str(REPO_ROOT / "tools" / "molab" / "molab_runner.py")
SESSION_URL = "https://molab.marimo.io/notebooks/nb_gYBRoRMhRWEiFmxnE7QRsv"


def prepare_launch_files(base_inventory: Path | None = None, *, benchmark_only: bool = False,
                         stacks: list[str] | None = None) -> tuple[Path, Path, dict]:
    """Stage a content-addressed upload without replacing an existing notebook input."""
    result = subprocess.run(
        [sys.executable, str(REPO_ROOT / "scripts" / "stage_molab_bundle.py")],
        capture_output=True, text=True, check=True,
    )
    metadata = json.loads(result.stdout)
    bundle = Path(metadata["bundle_path"])
    versioned = bundle.with_name(f"molab_pack_{metadata['bundle_sha256'][:12]}.tar")
    if not versioned.exists():
        shutil.copy2(bundle, versioned)
    elif hashlib.sha256(versioned.read_bytes()).hexdigest() != metadata["bundle_sha256"]:
        raise ValueError(f"Versioned bundle has unexpected contents: {versioned}")
    try:
        from scripts.stage_molab_delta import stage_bundle_transport
    except ModuleNotFoundError:
        from stage_molab_delta import stage_bundle_transport
    transport = stage_bundle_transport(versioned, base_inventory=base_inventory,
                                       benchmark_only=benchmark_only, stacks=stacks)
    metadata.update(transport)
    launcher = Path(transport["launcher"])
    return versioned, launcher, metadata


def _other_molab_runner_active() -> bool:
    my_pid = os.getpid()
    res = subprocess.run(["ps", "-eo", "pid,args"], capture_output=True, text=True, check=False)
    for line in res.stdout.splitlines():
        s = line.strip()
        if not s:
            continue
        parts = s.split(None, 1)
        if len(parts) < 2 or not parts[0].isdigit():
            continue
        pid = int(parts[0])
        cmd = parts[1]
        try:
            arguments = shlex.split(cmd)
        except ValueError:
            continue
        if pid != my_pid and any(Path(argument).name == "molab_runner.py" for argument in arguments):
            return True
    return False


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-inventory", type=Path,
                        help="Verified remote archive inventory; upload only changed members")
    parser.add_argument("--benchmark-only", action="store_true", help="Finish after development benchmarking")
    parser.add_argument("--stack", action="append", help="Run a specific benchmark stack; repeat to compare several")
    args = parser.parse_args()
    waited = 0
    while _other_molab_runner_active():
        if waited % 60 == 0:
            print(f"[queue] Waiting politely for active molab_runner to finish ({waited}s elapsed)...", flush=True)
        time.sleep(3.0)
        waited += 3

    time.sleep(1.5)
    # Include current code and invalidate compiled packs when compiler/input data change.
    versioned, launcher, metadata = prepare_launch_files(base_inventory=args.base_inventory,
        benchmark_only=args.benchmark_only, stacks=args.stack)
    print(f"[queue] Profile free after {waited}s — launching molab_full_pipeline.py on {SESSION_URL}!", flush=True)

    cmd = [
        RUNNER_BIN,
        "--session-url",
        SESSION_URL,
        *[argument for part in metadata["upload_parts"] for argument in ("--dataset", part["path"])],
        "--file",
        str(launcher),
        "--verify-gpu",
        "--timeout",
        "86400",
        "--stream",
        "--no-screenshot",
        "--run-dir",
        str(REPO_ROOT / "outputs" / "molab_runs"),
        "--run-name",
        "datamate-e2e-loio-sft-grpo-pubtest",
        "--metadata",
        json.dumps({"bundle_sha256": metadata["bundle_sha256"]}),
    ]
    proc = subprocess.run(cmd, check=False)
    return proc.returncode


if __name__ == "__main__":
    sys.exit(main())

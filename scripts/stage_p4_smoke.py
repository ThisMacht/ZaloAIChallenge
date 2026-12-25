"""Package approved raw-input P4 pairs; never launch GPU locally."""

from __future__ import annotations

import argparse
import gzip
import hashlib
import inspect
import io
import json
from pathlib import Path
import subprocess
import tarfile

from scripts.collect_research_evidence import verify_and_extract
from scripts.research_benchmark import validate_p4_pair
from datamate.provenance import inference_source_fingerprint
from datamate.splits import get_experiment_split


_LAUNCH = '''
import argparse, importlib.metadata, os, subprocess, sys, tempfile

def verify(destination, bundle):
    verify_and_extract(bundle.read_bytes(), EXPECTED_SHA, destination,
                       max_uncompressed_bytes=INPUT_MAX_BYTES)
    sys.path[:0] = [str(destination / "src"), str(destination)]
    from datamate.provenance import inference_source_fingerprint
    from scripts.research_benchmark import validate_p4_pair, validate_p5_pair, validate_config
    handoff = json.loads((destination / "handoff.json").read_text())
    if inference_source_fingerprint(destination / "src/datamate") != handoff["inference_source_sha256"]:
        raise ValueError("Inference source changed")
    a, b = [json.loads((destination / name).read_text()) for name in handoff["configs"]]
    os.environ["VLLM_BATCH_INVARIANT"] = "1"
    os.environ["VLLM_USE_FLASHINFER_SAMPLER"] = "0"
    validate_p4_pair(a, b)
    validate_p5_pair(a, b)
    for config in (a, b):
        validate_config(config, split=destination / "dataset/train")
    questions = [json.loads(line) for line in (destination / "dataset/train/questions.jsonl").read_text().splitlines()]
    if [q["id"] for q in questions] != a["question_ids"] or a["question_ids"] != handoff["question_ids"]:
        raise ValueError("Question membership/order differs from the approved pair")
    print(f"VERIFIED {handoff['cohort']}: {len(questions)} questions, {len(handoff['businesses'])} businesses, no answer file", flush=True)
    return handoff

def main():
    parser = argparse.ArgumentParser(description="Verify or run the frozen research pair")
    parser.add_argument("--bundle", type=Path, default=Path(__file__).with_name(BUNDLE_NAME))
    parser.add_argument("--destination", type=Path, default=Path.cwd() / (RUN_STEM + "_run_" + EXPECTED_SHA[:12]))
    parser.add_argument("--check-only", action="store_true")
    args = parser.parse_args()
    if args.check_only:
        with tempfile.TemporaryDirectory(prefix="p4_smoke8_check_") as temporary:
            verify(Path(temporary) / "payload", args.bundle)
        return
    root = args.destination.resolve()
    handoff = verify(root, args.bundle)
    packages = {}
    for name, expected in handoff["reference_runtime_packages"].items():
        actual = importlib.metadata.version(name)
        if actual.split("+")[0] != expected:
            raise RuntimeError(f"Use the recorded P3 environment: {name}={actual}, expected {expected}")
        packages[name] = actual
    packages.update({name: importlib.metadata.version(name)
                     for name in ("pandas", "pyarrow", "openpyxl", "python-calamine")})
    import torch
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU unavailable; no model loaded")
    probe = torch.ones((8, 8), device="cuda")
    assert torch.isfinite(probe @ probe).all().item()
    torch.cuda.synchronize()
    preflight = {"gpu": torch.cuda.get_device_name(0), "torch": torch.__version__, "packages": packages,
                 "cuda": torch.version.cuda, "free_total_bytes": list(torch.cuda.mem_get_info(0))}
    del probe
    torch.cuda.empty_cache()
    (root / "preflight.json").write_text(json.dumps(preflight, indent=2))
    print("GPU preflight:", preflight, flush=True)
    env = dict(os.environ, PYTHONPATH=str(root / "src") + os.pathsep + str(root))
    command = [sys.executable, "scripts/research_benchmark.py", "--config", handoff["configs"][0],
               "--split", "dataset/train", "--output", "outputs/control",
               "--pair-config", handoff["configs"][1], "--pair-output", "outputs/treatment"]
    log_name = "smoke.log" if handoff["cohort"] == "smoke8" else "pair.log"
    with (root / log_name).open("w") as log:
        process = subprocess.Popen(command, cwd=root, env=env, stdout=subprocess.PIPE,
                                   stderr=subprocess.STDOUT, text=True, errors="replace")
        for line in process.stdout:
            log.write(line); log.flush(); print(line, end="", flush=True)
        if process.wait():
            raise subprocess.CalledProcessError(process.returncode, command)
    result = root / (RUN_STEM + "_results.tar.gz")
    with tarfile.open(result, "w:gz") as archive:
        for name in ["handoff.json", "manifest.json", "preflight.json", log_name,
                     "outputs/control/evidence.tar.gz", "outputs/treatment/evidence.tar.gz"]:
            archive.add(root / name, arcname=name, recursive=False)
    print("RESULT_FILE", result, flush=True)
    print("RESULT_SHA256", hashlib.sha256(result.read_bytes()).hexdigest(), flush=True)

if __name__ == "__main__":
    main()
'''


def stage(repo: Path, output: Path, *, cohort: str = "smoke8") -> dict:
    if cohort not in ("smoke8", "screen610"):
        raise ValueError("Unsupported P4 cohort")
    full = cohort == "screen610"
    suffix = "screen600" if full else "smoke8"
    count, scope = (610, "development_screen610_paired_only") if full else (8, "infrastructure_smoke8_only")
    limit = (96 if full else 64) * 1024 * 1024
    stem = "p4_" + cohort
    configs = [f"docs/research/p4_order_lines_{suffix}_{arm}.json" for arm in ("control", "treatment")]
    if not (repo / configs[0]).is_file():
        raise FileNotFoundError("Historical P4 files were removed; see docs/research/P4.md and revision 3eefea0 for replay")
    arms = [json.loads((repo / name).read_text()) for name in configs]
    validate_p4_pair(*arms)
    if len(arms[0]["question_ids"]) != count or len(set(arms[0]["question_ids"])) != count or any(
        arm.get("p4_approval_scope") != scope or arm.get("semantic_views_scope") != "order_lines"
        for arm in arms
    ):
        raise ValueError("Only the approved order-lines cohort may be staged")
    ids = set(arms[0]["question_ids"])
    questions = [q for q in map(json.loads, (repo / "dataset/train/questions.jsonl").read_text().splitlines()) if q["id"] in ids]
    businesses = sorted({q["business_id"] for q in questions})
    allowed = set(get_experiment_split().development_businesses)
    if ([q["id"] for q in questions] != arms[0]["question_ids"] or not set(businesses) <= allowed
            or (set(businesses) != allowed if full else len(businesses) != 4)):
        raise ValueError("Cohort membership/order must match the approved development businesses")
    report_path = (repo / arms[0]["qualification_report"]).with_suffix(".json")
    report = json.loads(report_path.read_text())
    if report.get("screen_approval" if full else "smoke_approval", {}).get("scope") != scope:
        raise ValueError("Cohort-specific independent review approval is missing")
    if hashlib.sha256((repo / "dataset/train/questions.jsonl").read_bytes()).hexdigest() != report["input_sha256"]["dataset/train/questions.jsonl"]:
        raise ValueError("Question source differs from CPU qualification")
    source_hash = inference_source_fingerprint(repo / "src/datamate")
    if source_hash != report["provenance"]["source_sha256"]:
        raise ValueError("Inference source differs from CPU qualification")
    files = {name: (repo / name).read_bytes() for name in [*configs, "scripts/research_benchmark.py"]}
    for name in [*configs, "scripts/research_benchmark.py"]:
        expected = report["config_sha256" if name in configs else "source_files_sha256"][name]
        if hashlib.sha256(files[name]).hexdigest() != expected:
            raise ValueError(f"Unrecorded source/config change: {name}")
    if full:
        name = "docs/research/screen_600.json"
        raw = (repo / name).read_bytes()
        membership = json.loads(raw)
        if ({q['id'] for q in membership['questions']} != ids or len(membership['questions']) != count
                or hashlib.sha256(raw).hexdigest() != report['provenance']['manifest_sha256']):
            raise ValueError("Frozen exposed-screen membership changed")
        files[name] = raw
    for path in sorted((repo / "src/datamate").rglob("*.py")):
        if path.is_symlink():
            raise ValueError("Source symlinks are unsupported")
        files[path.relative_to(repo).as_posix()] = path.read_bytes()
    for business in businesses:
        base = repo / "dataset/train/data" / business
        if not base.is_dir() or base.is_symlink():
            raise ValueError("Missing business directory or unsupported symlink")
        for path in sorted(base.rglob("*")):
            if path.is_symlink():
                raise ValueError("Raw data symlinks are unsupported")
            if path.is_file():
                if path.suffix.lower() not in {".xlsx", ".csv", ".sqlite", ".sqlite3", ".db", ".md"}:
                    raise ValueError(f"Unexpected raw input: {path.name}")
                files[path.relative_to(repo).as_posix()] = path.read_bytes()
    for name in ("rulebook.md", "calendar.csv"):
        files["dataset/train/" + name] = (repo / "dataset/train" / name).read_bytes()
    for name, raw in files.items():
        if name.startswith("dataset/") and hashlib.sha256(raw).hexdigest() != report["input_sha256"].get(name):
            raise ValueError(f"Input differs from CPU qualification: {name}")
    files["dataset/train/questions.jsonl"] = ("\n".join(json.dumps(q, ensure_ascii=False) for q in questions) + "\n").encode()
    handoff = {"purpose": scope, "cohort": cohort, "businesses": businesses, "configs": configs,
        "question_ids": arms[0]["question_ids"], "inference_source_sha256": source_hash,
        "qualification_report_sha256": hashlib.sha256(report_path.read_bytes()).hexdigest(),
        "reference_runtime_packages": {"torch": "2.11.0", "transformers": "5.14.1", "vllm": "0.26.0", "duckdb": "1.5.4"},
        "source_commit": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=repo, text=True).strip()}
    files["handoff.json"] = json.dumps(handoff, ensure_ascii=False, indent=2).encode()
    files["manifest.json"] = json.dumps({"files": {name: {"bytes": len(raw), "sha256": hashlib.sha256(raw).hexdigest()}
                                                  for name, raw in sorted(files.items())}}, indent=2).encode()
    if sum(map(len, files.values())) > limit:
        raise ValueError("P4 payload exceeds the cohort's verified-extraction limit")
    buffer = io.BytesIO()
    with tarfile.open(fileobj=buffer, mode="w") as archive:
        for name, raw in sorted(files.items()):
            info = tarfile.TarInfo(name); info.size = len(raw)
            archive.addfile(info, io.BytesIO(raw))
    raw = gzip.compress(buffer.getvalue(), mtime=0)
    digest = hashlib.sha256(raw).hexdigest()
    output.mkdir(parents=True, exist_ok=True)
    bundle = output / f"{stem}_{digest[:12]}.tar.gz"
    launcher = bundle.with_name(f"{stem}_{digest[:12]}_launch.py")
    if bundle.exists() or launcher.exists():
        raise FileExistsError("Immutable handoff already exists; reuse it")
    bundle.write_bytes(raw)
    launcher.write_text("from pathlib import Path, PurePosixPath\nimport hashlib, io, json, tarfile\n" +
        f"EXPECTED_SHA = {digest!r}\nBUNDLE_NAME = {bundle.name!r}\nINPUT_MAX_BYTES = {limit}\nRUN_STEM = {stem!r}\n" + inspect.getsource(verify_and_extract) + _LAUNCH)
    result = {"bundle": str(bundle), "bytes": len(raw), "sha256": digest, "launcher": str(launcher),
        "launcher_sha256": hashlib.sha256(launcher.read_bytes()).hexdigest(), **handoff}
    (output / f"{stem}_{digest[:12]}_handoff.json").write_text(json.dumps(result, indent=2) + "\n")
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("outputs/p4_smoke8_handoff"))
    parser.add_argument("--cohort", choices=("smoke8", "screen610"), default="smoke8")
    args = parser.parse_args()
    print(json.dumps(stage(Path(__file__).resolve().parents[1], args.out, cohort=args.cohort), indent=2))

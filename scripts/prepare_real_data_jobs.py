"""Freeze real-data experiments without answers, calibration or test inputs.

Reuses the already staged E0 transport and the two existing notebook sessions.
Run the generated queue only after the previous local observer has detached.
"""

from __future__ import annotations

from datetime import datetime, timezone
import hashlib
import io
import json
from pathlib import Path
import tarfile

from datamate.compiler.bundle_cache import export_split_to_parquet_pack
from datamate.provenance import inference_source_fingerprint
from datamate.splits import get_experiment_split
from scripts.stage_molab_delta import stage_bundle_transport


def prepare(root: Path) -> dict:
    root = root.resolve()
    pack = root / "development_pack_v9"
    policy = get_experiment_split()
    stats = export_split_to_parquet_pack("dataset/train", pack,
                business_ids=set(policy.development_businesses), include_answers=False)
    assert stats["businesses"] == 16 and not (pack / "answers.jsonl").exists()
    reference = json.loads((root / "qwen3-dual-screen320-v7.json").read_text())
    screen = json.loads(Path("docs/research/screen_320.json").read_text())
    counts, small_ids = {}, []
    for row in screen["questions"]:
        business = row["business_id"]
        counts[business] = counts.get(business, 0) + 1
        if counts[business] <= 5:
            small_ids.append(row["id"])
    configs = [
        {**reference, "name": "qwen3-real-dual320-v9",
         "purpose": "Same 320 real questions and generation budget; README-grounded compiler fix"},
        {"name": "qwen3-real-action-thinking80-v9", "model": reference["model"],
         "revision": reference["revision"], "question_ids": small_ids,
         "mode": "action", "max_tokens": 4096, "batch_size": 4, "repair": True,
         "thinking": True, "context_tokens": 32768,
         "selection": "label_free_5_per_development_business",
         "max_generation_calls_per_question_including_repairs": 3,
         "purpose": "Real-data reasoning screen; no adapter or synthetic training"},
    ]
    files = {}
    for p in sorted(pack.rglob("*")):
        if p.is_file():
            files["dataset/train/" + p.relative_to(pack).as_posix()] = p.read_bytes()
    for directory in ("src/datamate", "scripts", "rules"):
        for p in sorted(Path(directory).rglob("*")):
            if p.is_file() and "__pycache__" not in p.parts and p.suffix != ".pyc":
                files[p.as_posix()] = p.read_bytes()
    for config in configs:
        raw = json.dumps(config, ensure_ascii=False, indent=2).encode()
        files["experiments/" + config["name"] + ".json"] = raw
        (root / (config["name"] + ".json")).write_bytes(raw)
    assert all("answers.jsonl" not in key and "public_test" not in key and "curriculum/" not in key for key in files)
    manifest = {"files": {key: {"bytes": len(raw), "sha256": hashlib.sha256(raw).hexdigest()} for key, raw in files.items()}}
    target = root / "real_data_v9.tar"
    with tarfile.open(target, "w") as archive:
        for key, raw in [*files.items(), ("BUNDLE_MANIFEST.json", json.dumps(manifest, ensure_ascii=False, indent=2).encode())]:
            member = tarfile.TarInfo(key)
            member.size = len(raw)
            archive.addfile(member, io.BytesIO(raw))
    old = json.loads((root / "e0_transport.json").read_text())
    base_name = "molab_pack_" + old["bundle_sha256"][:12] + ".tar"
    transport = stage_bundle_transport(target, base_inventory=root / "e0_inventory.json",
                                      base_name=base_name, benchmark_only=True)
    (root / "v9_transport.json").write_text(json.dumps(transport, indent=2))
    template = (root / "qwen3-dual-screen320-v7_launch.py").read_text()
    lines = template.splitlines()
    calls = [i for i, line in enumerate(lines) if line.strip().startswith("_target,_pack_sha=_rebuild_bundle(")]
    assert len(calls) == 2
    parts = [(p["name"], p["bytes"], p["sha256"]) for p in transport["upload_parts"]]
    lines[calls[1]] = "    " + f"_target,_pack_sha=_rebuild_bundle({parts!r},{transport['delta_sha256']!r},{base_name!r},'/tmp/datamate_uploads')"
    config_lines = [i for i, line in enumerate(lines) if line.strip().startswith("(_work/'experiments'/") and ".write_text(" in line]
    assert len(config_lines) == 1
    source_sha = inference_source_fingerprint()
    jobs = []
    for config in configs:
        source_lines = list(lines)
        source_lines[config_lines[0]] = f"    (_work/'experiments'/{(config['name']+'.json')!r}).write_text({json.dumps(config,ensure_ascii=False,indent=2)!r})"
        source = ("\n".join(source_lines) + "\n").replace("qwen3-dual-screen320-v7", config["name"])
        compile(source, config["name"], "exec")
        path = root / (config["name"] + "_launch.py")
        path.write_text(source)
        jobs.append({"name": config["name"], "source": str(path),
                     "datasets": [p["path"] for p in transport["upload_parts"]], "timeout": 21600,
                     "metadata": {"experiment_config": config, "inference_source_sha256": source_sha}})
    previous = json.loads((root / "training_jobs_v8.json").read_text())
    active = json.loads((root / "training_runs_v8/parallel_queue.json").read_text())["slots"]["b"]
    reconnect = dict(previous["slots"][1]["jobs"][0])
    # Preserve the original observer's deadline when reconnecting the same compute.
    events = (root / "training_runs_v8" / ("run_" + active["run_id"] + ".jsonl")).read_text().splitlines()
    started = next(datetime.fromisoformat(e["timestamp"]) for e in map(json.loads, events) if e.get("event") == "run_started")
    remaining = int(14400 - (datetime.now(timezone.utc) - started).total_seconds())
    assert remaining > 0
    reconnect.update(datasets=[], reconnect_run=active["run_id"],
                     reconnect_run_dir=str(root / "training_runs_v8"), timeout=remaining)
    queue = {"closed": True, "slots": [
        {"name": "a", "session_url": previous["slots"][0]["session_url"], "jobs": [jobs[0]]},
        {"name": "b", "session_url": previous["slots"][1]["session_url"], "jobs": [reconnect, jobs[1]]},
    ]}
    (root / "real_data_jobs_v9.json").write_text(json.dumps(queue, ensure_ascii=False, indent=2))
    report = {"source_sha256": source_sha, "bundle_sha256": transport["bundle_sha256"],
              "upload_parts": len(parts), "delta_bytes": transport["delta_bytes"],
              "businesses": stats["businesses"], "answers_in_pack": False,
              "public_test_in_pack": False, "synthetic_corpus_in_pack": False,
              "jobs": [config["name"] for config in configs]}
    (root / "real_data_v9_provenance.json").write_text(json.dumps(report, indent=2))
    return report


if __name__ == "__main__":
    print(json.dumps(prepare(Path("outputs/research_execution")), indent=2))
